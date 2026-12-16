from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.application.feature_engineering import TEMPORADA_LLUVIAS, preparar_dataset_entrenamiento
from src.domain.decision_policy import evaluar_umbral_clasificacion, seleccionar_umbral_operativo
from src.domain.models import ModelContract, RunMetrics
from src.infrastructure.artifact_repository import ArtifactRepository
from src.infrastructure.data_loader import ClimateDataLoader
from src.infrastructure.model_wrapper import (
    ModelAdapter,
    SklearnClassifierAdapter,
    SklearnRegressorAdapter,
    TorchSequenceAdapter,
)

COSTO_FN = 5000
COSTO_FP = 250
SEED = 42


def ejecutar_pipeline_mlops(
    region_objetivo: str = "costa_norte",
    incluir_deep_learning: bool = True,
    epochs_dl: int = 20,
    data_loader: ClimateDataLoader | None = None,
    repository: ArtifactRepository | None = None,
) -> dict[str, Any]:
    """
    Ejecuta el ciclo completo MLOps:
    1. Carga Silver -> Construcción Gold (A+B+C sin fuga).
    2. Entrenamiento de modelos ML/DL (Clasificación + Regresión Z-score).
    3. Selección de campeón en validación con restricción anti-degeneración (D).
    4. Evaluación única en Test + medición de latencia p95.
    5. Verificación de contrato, cálculo de referencias PSI, empaquetado versionado y registro.
    """
    loader = data_loader or ClimateDataLoader()
    repo = repository or ArtifactRepository()

    df_base = loader.load_silver_grid()
    prep = preparar_dataset_entrenamiento(df_base=df_base, region_objetivo=region_objetivo)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = repo.create_run_dir(run_id)
    (run_dir / "modelos").mkdir(parents=True, exist_ok=True)
    (run_dir / "regresion").mkdir(parents=True, exist_ok=True)

    # 1) Entrenamiento y evaluación de Clasificadores
    clasificadores = _construir_catalogo_clasificacion(
        num_features=len(prep.features),
        window_size=prep.window_size,
        incluir_dl=incluir_deep_learning,
        epochs=epochs_dl,
    )

    resultados_clf: list[RunMetrics] = []
    adaptadores_clf: dict[str, ModelAdapter] = {}
    historiales_dl: dict[str, list[dict[str, float]]] = {}

    for nombre, adaptador in clasificadores.items():
        t0 = time.perf_counter()
        info = adaptador.fit(prep.X_train, prep.y_train, prep.X_val, prep.y_val)
        elapsed = time.perf_counter() - t0
        if "historial" in info:
            historiales_dl[nombre] = info["historial"]

        p_val = adaptador.predict_score(prep.X_val)
        opt = seleccionar_umbral_operativo(prep.y_val, p_val, costo_fn=COSTO_FN, costo_fp=COSTO_FP)

        adaptadores_clf[nombre] = adaptador
        resultados_clf.append(
            RunMetrics(
                modelo=nombre,
                ap_val=float(opt["AP"]),
                roc_auc_val=float(opt["ROC_AUC"]),
                f1_val=float(opt["F1"]),
                precision_val=float(opt["precision"]),
                recall_val=float(opt["recall"]),
                costo_j_val=int(opt["J"]),
                umbral=float(opt["umbral"]),
                tiempo_entrenamiento_s=round(elapsed, 3),
            )
        )

    # Selección de campeón en validación: menor costo operativo J (con recall >= 0.35), desempate por ROC-AUC y AP
    viables_campeon = [r for r in resultados_clf if r.recall_val >= 0.35]
    pool_campeon = viables_campeon if viables_campeon else resultados_clf
    campeon_val = min(pool_campeon, key=lambda r: (r.costo_j_val, -r.roc_auc_val, -r.ap_val))
    modelo_campeon = adaptadores_clf[campeon_val.modelo]
    umbral_alerta = campeon_val.umbral
    umbral_vigilancia = round(max(0.03, umbral_alerta * 0.65), 3)

    # Evaluación única en Test
    p_test = modelo_campeon.predict_score(prep.X_test)
    met_test = evaluar_umbral_clasificacion(prep.y_test, p_test, umbral_alerta, COSTO_FN, COSTO_FP)
    p95_ms = _medir_latencia_p95(modelo_campeon, prep.X_test[: min(50, len(prep.X_test))])

    # Evaluamos también todos en test solo para tabla comparativa de auditoría (sin cambiar selección!)
    tabla_comparativa: list[dict[str, Any]] = []
    for res in resultados_clf:
        pt = adaptadores_clf[res.modelo].predict_score(prep.X_test)
        mt = evaluar_umbral_clasificacion(prep.y_test, pt, res.umbral, COSTO_FN, COSTO_FP)
        row = asdict(res)
        row.update(
            {
                "ap_test": float(mt["AP"]),
                "roc_auc_test": float(mt["ROC_AUC"]),
                "f1_test": float(mt["F1"]),
                "precision_test": float(mt["precision"]),
                "recall_test": float(mt["recall"]),
                "costo_j_test": int(mt["J"]),
                "tasa_alertas_test": float(mt["tasa_alertas"]),
            }
        )
        tabla_comparativa.append(row)

    # 2) Entrenamiento y evaluación de Regresores (Z-score objetivo)
    mu_z = float(prep.z_train.mean())
    sd_z = float(max(prep.z_train.std(), 1e-6))
    regresores = _construir_catalogo_regresion(
        num_features=len(prep.features),
        window_size=prep.window_size,
        incluir_dl=incluir_deep_learning,
        epochs=epochs_dl,
    )

    tabla_reg: list[dict[str, Any]] = []
    adaptadores_reg: dict[str, ModelAdapter] = {}
    for nombre, adaptador in regresores.items():
        t0 = time.perf_counter()
        if isinstance(adaptador, TorchSequenceAdapter):
            adaptador.fit(prep.X_train, (prep.z_train - mu_z) / sd_z, prep.X_val, (prep.z_val - mu_z) / sd_z)
            pred_val = adaptador.predict_score(prep.X_val) * sd_z + mu_z
            pred_test = adaptador.predict_score(prep.X_test) * sd_z + mu_z
        else:
            adaptador.fit(prep.X_train, prep.z_train)
            pred_val = adaptador.predict_score(prep.X_val)
            pred_test = adaptador.predict_score(prep.X_test)
        elapsed = time.perf_counter() - t0
        adaptadores_reg[nombre] = adaptador

        met_r_val = _metricas_regresion(prep.z_val, pred_val)
        met_r_test = _metricas_regresion(prep.z_test, pred_test)
        tabla_reg.append(
            {
                "modelo": nombre,
                "rmse_val": met_r_val["RMSE"],
                "skill_val": met_r_val["skill_vs_clim"],
                "rmse_test": met_r_test["RMSE"],
                "mae_test": met_r_test["MAE"],
                "corr_test": met_r_test["corr"],
                "skill_test": met_r_test["skill_vs_clim"],
                "segundos": round(elapsed, 3),
            }
        )

    campeon_reg_row = min(tabla_reg, key=lambda r: r["rmse_val"])
    nombre_reg_campeon = campeon_reg_row["modelo"]
    modelo_reg_campeon = adaptadores_reg[nombre_reg_campeon]

    # 3) Checks automáticos de contrato e integridad
    checks = {
        "periodos_disjuntos": bool(
            prep.meta_train["fecha_objetivo"].max() < prep.meta_val["fecha_objetivo"].min()
            and prep.meta_val["fecha_objetivo"].max() < prep.meta_test["fecha_objetivo"].min()
        ),
        "dimensiones_correctas": prep.X_train.shape[1:] == (prep.window_size, len(prep.features)),
        "sin_nan_ni_inf": bool(np.isfinite(prep.X_train).all() and np.isfinite(prep.X_test).all()),
        "probabilidades_acotadas": bool(np.isfinite(p_test).all() and ((p_test >= 0.0) & (p_test <= 1.0)).all()),
        "repetibilidad_inferencia": bool(np.allclose(p_test, modelo_campeon.predict_score(prep.X_test), atol=1e-6)),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Fallaron las verificaciones de contrato: {checks}")

    # 4) Guardar artefactos versionados, referencias PSI y registrar en SQLite
    modelo_campeon.save(run_dir, "modelo_clasificacion")
    modelo_reg_campeon.save(run_dir / "regresion", "modelo_regresion")
    repo.save_scaler(run_dir, prep.scaler)
    prep.in_stats.to_parquet(run_dir / "in_stats.parquet", index=False)

    # Guardar todas las predicciones de test para trazabilidad y dashboard
    pred_reg_test = (
        modelo_reg_campeon.predict_score(prep.X_test) * sd_z + mu_z
        if isinstance(modelo_reg_campeon, TorchSequenceAdapter)
        else modelo_reg_campeon.predict_score(prep.X_test)
    )
    prep.meta_test.assign(
        y_real=prep.y_test,
        z_real=prep.z_test,
        probabilidad=p_test,
        alerta=(p_test >= umbral_alerta).astype(int),
        z_pred=pred_reg_test,
    ).to_csv(run_dir / "predicciones_test.csv", index=False)

    pd.DataFrame(tabla_comparativa).sort_values("ap_test", ascending=False).to_csv(
        run_dir / "comparacion_clasificacion.csv", index=False
    )
    pd.DataFrame(tabla_reg).sort_values("rmse_val").to_csv(
        run_dir / "comparacion_regresion.csv", index=False
    )
    for nombre_h, hist in historiales_dl.items():
        pd.DataFrame(hist).to_csv(run_dir / f"historial_{nombre_h}.csv", index=False)

    # Referencia PSI sobre variables crudas de train (sin leakage)
    ref_psi = _construir_referencia_psi(prep.raw_df, prep.splits.train, list(prep.features))
    (run_dir / "referencia_psi.json").write_text(json.dumps(ref_psi, indent=2), encoding="utf-8")

    contrato = ModelContract(
        version=2,
        run_id=run_id,
        region_objetivo=region_objetivo,
        modelo_clasificacion=campeon_val.modelo,
        formato_clasificacion=modelo_campeon.formato,
        modelo_regresion=nombre_reg_campeon,
        formato_regresion=modelo_reg_campeon.formato,
        variables=prep.features,
        ventana=prep.window_size,
        stride=1,
        horizonte_meses=prep.horizonte,
        umbral_alerta=umbral_alerta,
        umbral_vigilancia=umbral_vigilancia,
        temporada_lluvias_meses=TEMPORADA_LLUVIAS,
        costos={"FN": COSTO_FN, "FP": COSTO_FP},
        desestandarizar_regresion={"media": mu_z, "desviacion": sd_z}
        if isinstance(modelo_reg_campeon, TorchSequenceAdapter)
        else None,
    )
    repo.save_contract(run_dir, contrato)

    evidencia = {
        "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "region_objetivo": region_objetivo,
        "splits": asdict(prep.splits),
        "n_ventanas": {
            "train": int(len(prep.X_train)),
            "validacion": int(len(prep.X_val)),
            "test": int(len(prep.X_test)),
        },
        "campeon_clasificacion": campeon_val.modelo,
        "metricas_test_clasificacion": met_test,
        "p95_latencia_ms": p95_ms,
        "campeon_regresion": nombre_reg_campeon,
        "metricas_test_regresion": campeon_reg_row,
        "checks": checks,
        "mejoras_aplicadas": [
            "A: Enfoque regional (Costa Norte vs Nacional)",
            "B: Objetivo estandarizado Z-score por celda/mes aprendido solo en train",
            "C: Filtrado operativo a temporada de lluvias (dic-abr)",
            "D: Selección de umbral con restricción anti-degeneración y costo 20:1",
            "Feature física: gradiente_costero (Niño 1+2 - Niño 3.4)",
            "Fix bug: WINDOW_SIZE dinámico en arquitecturas PyTorch",
        ],
    }
    (run_dir / "evidencia.json").write_text(json.dumps(evidencia, indent=2, default=str), encoding="utf-8")

    manifest = repo.write_manifest_sha256(run_dir)
    repo.register_run_summary(
        {
            "run_id": run_id,
            "created_utc": evidencia["created_utc"],
            "region_objetivo": region_objetivo,
            "modelo_clasificacion": campeon_val.modelo,
            "ap_test": met_test["AP"],
            "roc_auc_test": met_test["ROC_AUC"],
            "f1_test": met_test["F1"],
            "modelo_regresion": nombre_reg_campeon,
            "skill_regresion": campeon_reg_row["skill_test"],
        }
    )
    repo.set_active_run(run_id)
    evidencia["archivos_verificados"] = len(manifest)
    return evidencia


def _construir_catalogo_clasificacion(
    num_features: int, window_size: int, incluir_dl: bool, epochs: int
) -> dict[str, ModelAdapter]:
    catalogo: dict[str, ModelAdapter] = {
        "LogisticRegression": SklearnClassifierAdapter(
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.1, random_state=SEED))
        ),
        "DecisionTree": SklearnClassifierAdapter(
            DecisionTreeClassifier(max_depth=4, min_samples_leaf=15, random_state=SEED)
        ),
        "RandomForest": SklearnClassifierAdapter(
            RandomForestClassifier(n_estimators=100, max_depth=6, class_weight="balanced", random_state=SEED, n_jobs=2)
        ),
        "SVM": SklearnClassifierAdapter(
            make_pipeline(StandardScaler(), SVC(probability=True, C=0.5, random_state=SEED)),
            max_samples=4000,
            seed=SEED,
        ),
        "HistGradientBoosting": SklearnClassifierAdapter(
            HistGradientBoostingClassifier(max_iter=60, max_depth=4, random_state=SEED)
        ),
    }
    if incluir_dl:
        for arch in ("MLP", "CNN1D", "LSTM", "GRU", "CNN_LSTM", "Transformer"):
            catalogo[arch] = TorchSequenceAdapter(
                arch_name=arch,
                num_features=num_features,
                window_size=window_size,
                task="classification",
                epochs=epochs,
                seed=SEED,
            )
    return catalogo


def _construir_catalogo_regresion(
    num_features: int, window_size: int, incluir_dl: bool, epochs: int
) -> dict[str, ModelAdapter]:
    catalogo: dict[str, ModelAdapter] = {
        "Ridge": SklearnRegressorAdapter(make_pipeline(StandardScaler(), Ridge(alpha=50.0))),
        "RandomForestRegressor": SklearnRegressorAdapter(
            RandomForestRegressor(n_estimators=80, max_depth=6, random_state=SEED, n_jobs=2)
        ),
        "HistGradientBoostingRegressor": SklearnRegressorAdapter(
            HistGradientBoostingRegressor(max_iter=60, max_depth=4, random_state=SEED)
        ),
    }
    if incluir_dl:
        for arch in ("CNN1D", "GRU"):
            catalogo[arch] = TorchSequenceAdapter(
                arch_name=arch,
                num_features=num_features,
                window_size=window_size,
                task="regression",
                epochs=epochs,
                seed=SEED,
            )
    return catalogo


def _metricas_regresion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    rmse_clim = float(np.sqrt(np.mean(y_true**2)))
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if np.std(y_pred) > 1e-8 else 0.0
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse,
        "R2": float(r2_score(y_true, y_pred)),
        "corr": corr,
        "skill_vs_clim": float(1.0 - rmse / max(rmse_clim, 1e-8)),
    }


def _medir_latencia_p95(modelo: ModelAdapter, muestras: np.ndarray) -> float:
    if len(muestras) == 0:
        return 0.0
    for _ in range(3):
        modelo.predict_score(muestras[:1])
    tiempos_ms = []
    for i in range(len(muestras)):
        t0 = time.perf_counter()
        modelo.predict_score(muestras[i : i + 1])
        tiempos_ms.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.percentile(tiempos_ms, 95)), 4)


def _construir_referencia_psi(
    raw_df: pd.DataFrame, train_years: tuple[int, ...], features: list[str]
) -> dict[str, dict[str, list[float]]]:
    ref_df = raw_df[raw_df["fecha"].dt.year.isin(train_years)][features]
    referencias: dict[str, dict[str, list[float]]] = {}
    for col in features:
        serie = ref_df[col].dropna().to_numpy(dtype=float)
        internos = np.unique(np.quantile(serie, np.linspace(0.0, 1.0, 11)))[1:-1]
        bordes = np.r_[-np.inf, internos, np.inf]
        frecuencias = np.histogram(serie, bordes)[0] / max(len(serie), 1)
        referencias[col] = {
            "bordes_internos": [float(x) for x in internos],
            "frecuencias": [float(x) for x in frecuencias],
        }
    return referencias
