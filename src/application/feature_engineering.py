from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.domain.models import SplitYears

TEMPORADA_LLUVIAS: tuple[int, ...] = (12, 1, 2, 3, 4)

FEATURES_COSTA_NORTE: tuple[str, ...] = (
    "nino12",
    "gradiente_costero",
    "z_anomalia_in",
    "mes_sin",
    "mes_cos",
    "latitud",
    "longitud",
)

FEATURES_NACIONAL: tuple[str, ...] = (
    "nino12",
    "nino3",
    "nino4",
    "nino34",
    "gradiente_costero",
    "z_anomalia_in",
    "mes_sin",
    "mes_cos",
    "latitud",
    "longitud",
)


@dataclass(frozen=True)
class PreparedDataset:
    """Contenedor inmutable de tensores y metadatos listos para entrenamiento."""

    region_objetivo: str
    features: tuple[str, ...]
    window_size: int
    horizonte: int
    splits: SplitYears
    scaler: StandardScaler
    in_stats: pd.DataFrame
    X_train: np.ndarray
    y_train: np.ndarray
    z_train: np.ndarray
    meta_train: pd.DataFrame
    X_val: np.ndarray
    y_val: np.ndarray
    z_val: np.ndarray
    meta_val: pd.DataFrame
    X_test: np.ndarray
    y_test: np.ndarray
    z_test: np.ndarray
    meta_test: pd.DataFrame
    raw_df: pd.DataFrame


def preparar_dataset_entrenamiento(
    df_base: pd.DataFrame,
    region_objetivo: str = "costa_norte",
    window_size: int = 12,
    stride: int = 1,
    horizonte: int = 1,
    percentil_extremo: float = 90.0,
    solo_temporada_lluvias: bool = True,
    proporciones: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> PreparedDataset:
    """
    Aplica las mejoras A, B y C del diagnóstico sobre la grilla Silver sin fuga temporal:
    - A: Enfoque regional (Costa Norte principal, o Nacional para comparación).
    - B: Estandarización Z-score por celda y mes calendario aprendida solo en train.
    - C: Filtrado de evaluación a temporada de lluvias (dic-abr).
    """
    if region_objetivo == "nacional":
        df = df_base.copy()
        features = FEATURES_NACIONAL
    else:
        df = df_base[df_base["region"] == region_objetivo].copy()
        features = FEATURES_COSTA_NORTE

    if df.empty:
        raise ValueError(f"No hay datos disponibles para la región '{region_objetivo}'.")

    df = df.sort_values(["celda", "fecha"]).reset_index(drop=True)
    df["fecha_objetivo"] = df["fecha"] + pd.DateOffset(months=horizonte)
    df["mes_obj"] = df["fecha_objetivo"].dt.month.astype("int8")
    df["anio_obj"] = df["fecha_objetivo"].dt.year.astype("int16")
    df["anomalia_objetivo_mm"] = df.groupby("celda")["anomalia_precipitacion_mm"].shift(-horizonte)

    anios = np.sort(df.loc[df["anomalia_objetivo_mm"].notna(), "anio_obj"].unique())
    k1 = int(round(len(anios) * proporciones[0]))
    k2 = int(round(len(anios) * (proporciones[0] + proporciones[1])))
    tr_years, va_years, te_years = anios[:k1], anios[k1:k2], anios[k2:]
    splits = SplitYears(
        train=tuple(int(x) for x in tr_years),
        validacion=tuple(int(x) for x in va_years),
        test=tuple(int(x) for x in te_years),
    )

    df["particion"] = np.select(
        [df["anio_obj"].isin(tr_years), df["anio_obj"].isin(va_years), df["anio_obj"].isin(te_years)],
        ["train", "validacion", "test"],
        default="sin_objetivo",
    )
    df.loc[df["anomalia_objetivo_mm"].isna(), "particion"] = "sin_objetivo"

    # Mejora B: Z-score del objetivo aprendido exclusivamente en train por celda y mes objetivo.
    tr_stats = (
        df[df["particion"] == "train"]
        .groupby(["celda", "mes_obj"])["anomalia_objetivo_mm"]
        .agg(mu_cm="mean", sd_cm="std")
        .reset_index()
    )
    tr_stats["sd_cm"] = tr_stats["sd_cm"].clip(lower=1.0)
    df = df.merge(tr_stats, on=["celda", "mes_obj"], how="left")
    df["z_objetivo"] = ((df["anomalia_objetivo_mm"] - df["mu_cm"]) / df["sd_cm"]).astype("float32")

    # Estandarización de entrada (anomalía observada en t) usando solo años <= fin de train.
    in_stats = (
        df[df["fecha"].dt.year <= int(max(tr_years))]
        .groupby(["celda", "mes"])["anomalia_precipitacion_mm"]
        .agg(mu_in="mean", sd_in="std")
        .reset_index()
    )
    in_stats["sd_in"] = in_stats["sd_in"].clip(lower=1.0)
    df = df.merge(in_stats, on=["celda", "mes"], how="left")
    df["z_anomalia_in"] = ((df["anomalia_precipitacion_mm"] - df["mu_in"]) / df["sd_in"]).astype("float32")

    # Mejora C: Umbral P90 sobre z_objetivo durante temporada de lluvias en train.
    lluvia_mask = df["mes_obj"].isin(TEMPORADA_LLUVIAS) if solo_temporada_lluvias else pd.Series(True, index=df.index)
    p90_z = (
        df[(df["particion"] == "train") & lluvia_mask]
        .groupby("celda")["z_objetivo"]
        .quantile(percentil_extremo / 100.0)
        .rename("umbral_z")
    )
    df = df.merge(p90_z, on="celda", how="left")
    df["y"] = (df["z_objetivo"] >= df["umbral_z"]).astype("int8")
    df.loc[df["particion"] == "sin_objetivo", "y"] = -1

    meses_train_entrada = df["fecha"].dt.year <= int(max(tr_years))
    scaler = StandardScaler().fit(df.loc[meses_train_entrada, list(features)])
    dfs = df.copy()
    dfs[list(features)] = scaler.transform(dfs[list(features)]).astype(np.float32)

    X_tr, y_tr, z_tr, m_tr = _extraer_ventanas(dfs, list(features), "train", window_size, stride, solo_temporada_lluvias)
    X_va, y_va, z_va, m_va = _extraer_ventanas(
        dfs, list(features), "validacion", window_size, stride, solo_temporada_lluvias
    )
    X_te, y_te, z_te, m_te = _extraer_ventanas(dfs, list(features), "test", window_size, stride, solo_temporada_lluvias)

    return PreparedDataset(
        region_objetivo=region_objetivo,
        features=features,
        window_size=window_size,
        horizonte=horizonte,
        splits=splits,
        scaler=scaler,
        in_stats=in_stats,
        X_train=X_tr,
        y_train=y_tr,
        z_train=z_tr,
        meta_train=m_tr,
        X_val=X_va,
        y_val=y_va,
        z_val=z_va,
        meta_val=m_va,
        X_test=X_te,
        y_test=y_te,
        z_test=z_te,
        meta_test=m_te,
        raw_df=df,
    )


def _extraer_ventanas(
    dfs: pd.DataFrame,
    features: list[str],
    particion: str,
    window_size: int,
    stride: int,
    solo_temporada_lluvias: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    X, y, z, meta = [], [], [], []
    for celda, g in dfs.groupby("celda"):
        v = g[features].to_numpy(dtype=np.float32)
        part = g["particion"].to_numpy()
        yy = g["y"].to_numpy()
        zz = g["z_objetivo"].to_numpy()
        mo = g["mes_obj"].to_numpy()
        fechas = g["fecha"].to_numpy()
        fechas_obj = g["fecha_objetivo"].to_numpy()
        lats = g["latitud"].to_numpy()
        lons = g["longitud"].to_numpy()
        regs = g["region"].to_numpy()
        a_obj = g["anomalia_objetivo_mm"].to_numpy()

        for i in range(0, len(g) - window_size + 1, stride):
            j = i + window_size - 1
            if part[j] != particion:
                continue
            if solo_temporada_lluvias and int(mo[j]) not in TEMPORADA_LLUVIAS:
                continue
            X.append(v[i : j + 1])
            y.append(int(yy[j]))
            z.append(float(zz[j]))
            meta.append(
                (
                    int(celda),
                    float(lats[j]),
                    float(lons[j]),
                    str(regs[j]),
                    fechas[j],
                    fechas_obj[j],
                    float(a_obj[j]),
                )
            )

    meta_df = pd.DataFrame(
        meta,
        columns=[
            "celda",
            "latitud",
            "longitud",
            "region",
            "fecha_final",
            "fecha_objetivo",
            "anomalia_objetivo_mm",
        ],
    )
    return np.stack(X), np.array(y, dtype=np.int64), np.array(z, dtype=np.float32), meta_df
