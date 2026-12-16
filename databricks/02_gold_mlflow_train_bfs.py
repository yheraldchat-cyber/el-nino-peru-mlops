# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Capa Gold, Entrenamiento MLflow y Propagación BFS
# MAGIC Lee `silver_el_nino_peru` desde Delta Lake, aplica mejoras A+B+C+D, registra modelos y métricas en **MLflow**,
# MAGIC ejecuta propagación territorial **BFS** y guarda `gold_alertas_bfs` en Delta Lake.

# COMMAND ----------

dbutils.widgets.text("catalog_name", "workspace", "Catálogo Unity Catalog")
dbutils.widgets.text("schema_name", "el_nino_peru", "Esquema Delta Lake")
dbutils.widgets.text("region_objetivo", "costa_norte", "Región objetivo")
dbutils.widgets.text("experiment_name", "/Shared/el_nino_peru_mlops", "Experimento MLflow")

CATALOG = dbutils.widgets.get("catalog_name")
SCHEMA = dbutils.widgets.get("schema_name")
REGION = dbutils.widgets.get("region_objetivo")
EXPERIMENT = dbutils.widgets.get("experiment_name")

# COMMAND ----------

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from collections import deque
from math import sqrt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

mlflow.set_experiment(EXPERIMENT)
silver_df = spark.table(f"{CATALOG}.{SCHEMA}.silver_el_nino_peru").toPandas()
silver_df["fecha"] = pd.to_datetime(silver_df["fecha"])

# COMMAND ----------

# Preparación Gold (A+B+C) sin fuga temporal
df = silver_df[silver_df["region"] == REGION].sort_values(["celda", "fecha"]).reset_index(drop=True)
df["fecha_objetivo"] = df["fecha"] + pd.DateOffset(months=1)
df["mes_obj"] = df["fecha_objetivo"].dt.month
df["anio_obj"] = df["fecha_objetivo"].dt.year
df["anomalia_objetivo_mm"] = df.groupby("celda")["anomalia_precipitacion_mm"].shift(-1)

anios = np.sort(df.loc[df["anomalia_objetivo_mm"].notna(), "anio_obj"].unique())
k1, k2 = int(round(len(anios) * 0.6)), int(round(len(anios) * 0.8))
tr, va, te = anios[:k1], anios[k1:k2], anios[k2:]
df["particion"] = np.select(
    [df["anio_obj"].isin(tr), df["anio_obj"].isin(va), df["anio_obj"].isin(te)],
    ["train", "validacion", "test"],
    default="sin_objetivo",
)

tr_stats = (
    df[df["particion"] == "train"]
    .groupby(["celda", "mes_obj"])["anomalia_objetivo_mm"]
    .agg(mu_cm="mean", sd_cm="std")
    .reset_index()
)
tr_stats["sd_cm"] = tr_stats["sd_cm"].clip(lower=1.0)
df = df.merge(tr_stats, on=["celda", "mes_obj"], how="left")
df["z_objetivo"] = (df["anomalia_objetivo_mm"] - df["mu_cm"]) / df["sd_cm"]

lluvia_mask = df["mes_obj"].isin([12, 1, 2, 3, 4])
p90_z = df[(df["particion"] == "train") & lluvia_mask].groupby("celda")["z_objetivo"].quantile(0.90).rename("umbral_z")
df = df.merge(p90_z, on="celda", how="left")
df["y"] = (df["z_objetivo"] >= df["umbral_z"]).astype(int)

in_stats = (
    df[df["fecha"].dt.year <= tr.max()]
    .groupby(["celda", "mes"])["anomalia_precipitacion_mm"]
    .agg(mu_in="mean", sd_in="std")
    .reset_index()
)
in_stats["sd_in"] = in_stats["sd_in"].clip(lower=1.0)
df = df.merge(in_stats, on=["celda", "mes"], how="left")
df["z_anomalia_in"] = (df["anomalia_precipitacion_mm"] - df["mu_in"]) / df["sd_in"]

FEATURES = ["nino12", "gradiente_costero", "z_anomalia_in", "mes_sin", "mes_cos", "latitud", "longitud"]
scaler = StandardScaler().fit(df.loc[df["fecha"].dt.year <= tr.max(), FEATURES])
dfs = df.copy()
dfs[FEATURES] = scaler.transform(dfs[FEATURES]).astype(np.float32)

def extraer_ventanas(part):
    X, y, z, meta = [], [], [], []
    for c, g in dfs.groupby("celda"):
        v = g[FEATURES].to_numpy(np.float32)
        pa, yy, zz, mo = g["particion"].to_numpy(), g["y"].to_numpy(), g["z_objetivo"].to_numpy(), g["mes_obj"].to_numpy()
        fe = g["fecha"].to_numpy()
        for i in range(0, len(g) - 11):
            j = i + 11
            if pa[j] == part and mo[j] in (12, 1, 2, 3, 4):
                X.append(v[i : j + 1]); y.append(int(yy[j])); z.append(float(zz[j])); meta.append((int(c), fe[j]))
    return np.stack(X), np.array(y), np.array(z), pd.DataFrame(meta, columns=["celda", "fecha"])

def resumen(X):
    t = np.arange(X.shape[1], dtype=np.float32); t = t - t.mean()
    pend = np.einsum("ntd,t->nd", X, t) / float(t @ t)
    return np.concatenate([X.mean(1), X.std(1), pend, X[:, -1, :]], axis=1)

Xtr, ytr, ztr, _ = extraer_ventanas("train")
Xva, yva, zva, _ = extraer_ventanas("validacion")
Xte, yte, zte, mte = extraer_ventanas("test")
Atr, Ava, Ate = resumen(Xtr), resumen(Xva), resumen(Xte)

# COMMAND ----------

# Tracking en MLflow
with mlflow.start_run(run_name=f"el_nino_{REGION}_svm_ridge"):
    clf = make_pipeline(StandardScaler(), SVC(probability=True, C=0.5, random_state=42)).fit(Atr, ytr)
    reg = make_pipeline(StandardScaler(), Ridge(alpha=50.0)).fit(Atr, ztr)

    pte = clf.predict_proba(Ate)[:, 1]
    umbral = 0.05
    pred_bin = (pte >= umbral).astype(int)
    pz = reg.predict(Ate)
    rmse_clim = float(np.sqrt(np.mean(zte ** 2)))
    rmse_reg = float(np.sqrt(mean_squared_error(zte, pz)))

    mlflow.log_params({"region": REGION, "window_size": 12, "umbral": umbral, "features": ",".join(FEATURES)})
    mlflow.log_metrics({
        "ap_test": float(average_precision_score(yte, pte)),
        "roc_auc_test": float(roc_auc_score(yte, pte)),
        "f1_test": float(f1_score(yte, pred_bin)),
        "recall_test": float(recall_score(yte, pred_bin)),
        "precision_test": float(precision_score(yte, pred_bin)),
        "reg_skill_test": float(1.0 - rmse_reg / rmse_clim),
    })
    mlflow.sklearn.log_model(clf, artifact_path="clasificador_svm")
    mlflow.sklearn.log_model(reg, artifact_path="regresor_ridge")

# COMMAND ----------

# Propagación BFS para el último mes de temporada de lluvias en test y guardado en Delta Lake
ultima_fecha = mte["fecha"].max()
corte = mte.assign(prob=pte, alerta=pred_bin)
corte = corte[corte["fecha"] == ultima_fecha]

celdas_meta = silver_df[["celda", "latitud", "longitud", "region"]].drop_duplicates().set_index("celda")
focos = sorted(corte[corte["alerta"] == 1]["celda"].tolist()) or [int(corte.sort_values("prob", ascending=False).iloc[0]["celda"])]

all_ids = sorted(celdas_meta.index.tolist())
ady = {c: [] for c in all_ids}
for i, u in enumerate(all_ids):
    la1, lo1 = celdas_meta.loc[u, ["latitud", "longitud"]]
    for v in all_ids[i + 1 :]:
        la2, lo2 = celdas_meta.loc[v, ["latitud", "longitud"]]
        if sqrt((la1 - la2) ** 2 + (lo1 - lo2) ** 2) <= sqrt(2) + 0.05:
            ady[u].append(v); ady[v].append(u)

cola = deque([(f, 0, f) for f in focos])
visitados = set(focos)
filas_bfs = []
while cola:
    u, niv, raiz = cola.popleft()
    la, lo, reg = celdas_meta.loc[u, ["latitud", "longitud", "region"]]
    filas_bfs.append((str(pd.Timestamp(ultima_fecha).date()), int(u), float(la), float(lo), str(reg), int(niv), round(0.72 ** niv, 4), int(raiz)))
    if niv < 3:
        for v in sorted(ady[u]):
            if v not in visitados:
                visitados.add(v); cola.append((v, niv + 1, raiz))

bfs_pdf = pd.DataFrame(filas_bfs, columns=["fecha", "celda", "latitud", "longitud", "region", "nivel_bfs", "riesgo_propagado", "celda_foco"])
gold_bfs_table = f"{CATALOG}.{SCHEMA}.gold_alertas_bfs"
spark.createDataFrame(bfs_pdf).write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(gold_bfs_table)
print(f"Tabla Gold BFS guardada en {gold_bfs_table}: {len(bfs_pdf)} nodos")
