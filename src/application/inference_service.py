from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.application.bfs_alert_propagation import propagar_alerta_bfs
from src.domain.decision_policy import clasificar_nivel_alerta
from src.domain.models import BfsPropagationResult, GeoCell, ModelContract, PredictionResult
from src.infrastructure.artifact_repository import ArtifactRepository
from src.infrastructure.data_loader import ClimateDataLoader
from src.infrastructure.model_wrapper import (
    ModelAdapter,
    SklearnClassifierAdapter,
    SklearnRegressorAdapter,
    TorchSequenceAdapter,
)


class InferenceService:
    """Servicio de inferencia en producción con validación de contrato, trazabilidad y caché."""

    def __init__(
        self,
        repository: ArtifactRepository | None = None,
        data_loader: ClimateDataLoader | None = None,
    ) -> None:
        self.repo = repository or ArtifactRepository()
        self.loader = data_loader or ClimateDataLoader()
        self._cached_run_id: str | None = None
        self._contract: ModelContract | None = None
        self._scaler: Any = None
        self._clf: ModelAdapter | None = None
        self._reg: ModelAdapter | None = None
        self._in_stats: pd.DataFrame | None = None
        self._grid_df: pd.DataFrame | None = None

    def invalidate_cache(self) -> None:
        self._cached_run_id = None

    def _ensure_loaded(self) -> tuple[ModelContract, Any, ModelAdapter, ModelAdapter]:
        active_run_id = self.repo.get_active_run_id()
        if self._cached_run_id == active_run_id and self._contract is not None:
            return self._contract, self._scaler, self._clf, self._reg  # type: ignore[return-value]

        if not self.repo.verify_manifest_sha256(active_run_id):
            raise RuntimeError(f"Integridad comprometida: falló manifest SHA-256 para run_id={active_run_id}")

        run_dir = self.repo.runs_dir / active_run_id
        contract = self.repo.load_contract(active_run_id)
        scaler = self.repo.load_scaler(active_run_id)

        if contract.formato_clasificacion == "torch_state_dict":
            clf: ModelAdapter = TorchSequenceAdapter.load(
                run_dir / "modelo_clasificacion.pt",
                arch_name=contract.modelo_clasificacion,
                num_features=len(contract.variables),
                window_size=contract.ventana,
                task="classification",
            )
        else:
            clf = SklearnClassifierAdapter.load(run_dir / "modelo_clasificacion.joblib")

        if contract.formato_regresion == "torch_state_dict":
            reg: ModelAdapter = TorchSequenceAdapter.load(
                run_dir / "regresion" / "modelo_regresion.pt",
                arch_name=contract.modelo_regresion,
                num_features=len(contract.variables),
                window_size=contract.ventana,
                task="regression",
            )
        else:
            reg = SklearnRegressorAdapter.load(run_dir / "regresion" / "modelo_regresion.joblib")

        self._in_stats = pd.read_parquet(run_dir / "in_stats.parquet")
        self._contract = contract
        self._scaler = scaler
        self._clf = clf
        self._reg = reg
        self._cached_run_id = active_run_id
        return contract, scaler, clf, reg

    def _get_grid(self) -> pd.DataFrame:
        if self._grid_df is None:
            self._grid_df = self.loader.load_silver_grid()
        return self._grid_df

    def get_active_metadata(self) -> dict[str, Any]:
        contract, _, _, _ = self._ensure_loaded()
        run_dir = self.repo.runs_dir / contract.run_id
        evidencia = json.loads((run_dir / "evidencia.json").read_text(encoding="utf-8"))
        comparacion = pd.read_csv(run_dir / "comparacion_clasificacion.csv").to_dict(orient="records")
        return {
            "contract": asdict(contract),
            "evidencia": evidencia,
            "comparacion_modelos": comparacion,
            "integridad_sha256_ok": self.repo.verify_manifest_sha256(contract.run_id),
        }

    def list_cells(self, region: str | None = None) -> list[GeoCell]:
        df = self._get_grid()
        if region:
            df = df[df["region"] == region]
        unicas = df[["celda", "latitud", "longitud", "region"]].drop_duplicates().sort_values("celda")
        return [
            GeoCell(
                celda=int(r.celda),
                latitud=float(r.latitud),
                longitud=float(r.longitud),
                region=str(r.region),
            )
            for r in unicas.itertuples(index=False)
        ]

    def list_available_dates(self) -> list[str]:
        df = self._get_grid()
        fechas = sorted(df["fecha"].dt.strftime("%Y-%m-%d").unique())
        # Devolvemos fechas que tienen al menos 12 meses de historia previa
        return fechas[11:]

    def predict_window(
        self,
        ventana_df: pd.DataFrame,
        celda: int,
        latitud: float,
        longitud: float,
        region: str,
        fecha_observada: str,
        fecha_objetivo: str,
    ) -> PredictionResult:
        """Ejecuta inferencia validada contra el contrato del modelo activo."""
        t0 = time.perf_counter()
        contract, scaler, clf, reg = self._ensure_loaded()

        expected_cols = list(contract.variables)
        if list(ventana_df.columns) != expected_cols:
            raise ValueError(f"Columnas incompatibles con contrato. Esperado: {expected_cols}")
        if ventana_df.shape != (contract.ventana, len(expected_cols)):
            raise ValueError(f"Dimensión incompatible. Esperado: ({contract.ventana}, {len(expected_cols)})")

        valores = ventana_df.to_numpy(dtype=np.float32)
        if not np.isfinite(valores).all():
            raise ValueError("La ventana contiene valores NaN o infinitos.")

        x_scaled = scaler.transform(ventana_df[expected_cols]).astype(np.float32)[None]
        prob = float(clf.predict_score(x_scaled)[0])
        z_raw = float(reg.predict_score(x_scaled)[0])

        if contract.desestandarizar_regresion is not None:
            mu = contract.desestandarizar_regresion["media"]
            sd = contract.desestandarizar_regresion["desviacion"]
            z_pred = z_raw * sd + mu
        else:
            z_pred = z_raw

        nivel = clasificar_nivel_alerta(prob, contract.umbral_alerta, contract.umbral_vigilancia)
        alerta_bin = int(prob >= contract.umbral_alerta)
        latencia_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        request_id = uuid.uuid4().hex[:12]

        self.repo.log_inference(
            request_id=request_id,
            run_id=contract.run_id,
            celda=celda,
            region=region,
            fecha_objetivo=fecha_objetivo,
            probabilidad=prob,
            nivel_alerta=nivel,
            z_anomalia=z_pred,
            latencia_ms=latencia_ms,
        )

        return PredictionResult(
            request_id=request_id,
            run_id=contract.run_id,
            celda=celda,
            latitud=latitud,
            longitud=longitud,
            region=region,
            fecha_observada=fecha_observada,
            fecha_objetivo=fecha_objetivo,
            probabilidad_extremo=round(prob, 4),
            nivel_alerta=nivel,
            alerta_binaria=alerta_bin,
            z_anomalia_predicho=round(z_pred, 4),
            latencia_ms=latencia_ms,
        )

    def predict_for_cell_and_date(self, celda: int, fecha_observada: str) -> PredictionResult:
        """Extrae la ventana histórica de 12 meses hasta `fecha_observada` y ejecuta inferencia."""
        contract, _, _, _ = self._ensure_loaded()
        df = self._get_grid()
        fecha_ts = pd.Timestamp(fecha_observada)

        sub = df[(df["celda"] == celda) & (df["fecha"] <= fecha_ts)].sort_values("fecha").tail(contract.ventana)
        if len(sub) < contract.ventana:
            raise ValueError(
                f"Historia insuficiente para celda={celda} en fecha={fecha_observada} "
                f"(se requieren {contract.ventana} meses, hay {len(sub)})."
            )

        assert self._in_stats is not None
        sub = sub.merge(self._in_stats, on=["celda", "mes"], how="left")
        # Fallback para celdas fuera de la región entrenada: media 0, std de anomalía o 50 mm
        sub["mu_in"] = sub["mu_in"].fillna(0.0)
        sub["sd_in"] = sub["sd_in"].fillna(50.0).clip(lower=1.0)
        sub["z_anomalia_in"] = (sub["anomalia_precipitacion_mm"] - sub["mu_in"]) / sub["sd_in"]

        ventana_df = sub[list(contract.variables)].reset_index(drop=True)
        ultima_fila = sub.iloc[-1]
        fecha_obj = (fecha_ts + pd.DateOffset(months=contract.horizonte_meses)).strftime("%Y-%m-%d")

        return self.predict_window(
            ventana_df=ventana_df,
            celda=int(ultima_fila["celda"]),
            latitud=float(ultima_fila["latitud"]),
            longitud=float(ultima_fila["longitud"]),
            region=str(ultima_fila["region"]),
            fecha_observada=fecha_ts.strftime("%Y-%m-%d"),
            fecha_objetivo=fecha_obj,
        )

    def evaluate_regional_snapshot_and_bfs(
        self,
        fecha_observada: str,
        region: str | None = None,
        profundidad_bfs: int = 3,
        factor_atenuacion: float = 0.72,
    ) -> dict[str, Any]:
        """
        Evalúa todas las celdas de una región (o el país) en una fecha dada y ejecuta BFS
        desde las celdas en ALERTA_ROJA (o la celda de mayor riesgo si no hay rojas).
        """
        contract, _, _, _ = self._ensure_loaded()
        target_region = region or contract.region_objetivo
        celdas = self.list_cells(region=None if target_region == "nacional" else target_region)
        if not celdas:
            raise ValueError(f"No existen celdas para la región {target_region}")

        predicciones = [self.predict_for_cell_and_date(c.celda, fecha_observada) for c in celdas]
        probs_map = {p.celda: p.probabilidad_extremo for p in predicciones}
        focos = [p.celda for p in predicciones if p.nivel_alerta == "ALERTA_ROJA"]
        modo_foco = "ALERTA_ROJA"
        if not focos:
            top_pred = max(predicciones, key=lambda p: p.probabilidad_extremo)
            focos = [top_pred.celda]
            modo_foco = "MAX_RIESGO_PREVENTIVO"

        todas_celdas = self.list_cells(region=None)
        bfs: BfsPropagationResult = propagar_alerta_bfs(
            celdas=todas_celdas,
            celdas_foco=focos,
            probabilidades_por_celda=probs_map,
            profundidad_maxima=profundidad_bfs,
            factor_atenuacion=factor_atenuacion,
        )
        return {
            "fecha_observada": fecha_observada,
            "region_evaluada": target_region,
            "modo_foco": modo_foco,
            "total_celdas_evaluadas": len(predicciones),
            "total_alertas_rojas": sum(1 for p in predicciones if p.nivel_alerta == "ALERTA_ROJA"),
            "total_vigilancia": sum(1 for p in predicciones if p.nivel_alerta == "VIGILANCIA"),
            "predicciones": [asdict(p) for p in sorted(predicciones, key=lambda x: -x.probabilidad_extremo)],
            "propagacion_bfs": asdict(bfs),
        }
