from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from src.domain.models import DriftMetric, DriftReport
from src.infrastructure.artifact_repository import ArtifactRepository
from src.infrastructure.data_loader import ClimateDataLoader


def calcular_psi(bordes_internos: list[float], frecuencias_ref: list[float], actual: np.ndarray) -> float:
    """Calcula el Population Stability Index (PSI) respecto a cuantiles congelados de train."""
    if len(actual) == 0:
        return 0.0
    bordes = np.r_[-np.inf, np.array(bordes_internos, dtype=float), np.inf]
    p = np.maximum(np.array(frecuencias_ref, dtype=float), 1e-6)
    q = np.maximum(np.histogram(actual, bordes)[0] / len(actual), 1e-6)
    return float(np.sum((q - p) * np.log(q / p)))


def clasificar_estado_psi(psi: float) -> str:
    if psi >= 0.25:
        return "DERIVA_ALTA"
    if psi >= 0.10:
        return "DERIVA_MODERADA"
    return "ESTABLE"


class MonitoringService:
    """Servicio de observabilidad: deriva de datos (PSI), latencia y estado de salud."""

    def __init__(
        self,
        repository: ArtifactRepository | None = None,
        data_loader: ClimateDataLoader | None = None,
    ) -> None:
        self.repo = repository or ArtifactRepository()
        self.loader = data_loader or ClimateDataLoader()

    def evaluar_deriva_periodo(
        self,
        anio_inicio: int = 2017,
        anio_fin: int = 2025,
        desplazamiento_simulado_std: float = 0.0,
    ) -> DriftReport:
        """Evalúa deriva PSI de un periodo productivo (ej. 2017-2025) contra train."""
        run_id = self.repo.get_active_run_id()
        run_dir = self.repo.runs_dir / run_id
        contract = self.repo.load_contract(run_id)
        ref_psi = json.loads((run_dir / "referencia_psi.json").read_text(encoding="utf-8"))
        in_stats = pd.read_parquet(run_dir / "in_stats.parquet")

        df = self.loader.load_silver_grid()
        if contract.region_objetivo != "nacional":
            df = df[df["region"] == contract.region_objetivo].copy()

        df = df.merge(in_stats, on=["celda", "mes"], how="left")
        df["mu_in"] = df["mu_in"].fillna(0.0)
        df["sd_in"] = df["sd_in"].fillna(50.0).clip(lower=1.0)
        df["z_anomalia_in"] = (df["anomalia_precipitacion_mm"] - df["mu_in"]) / df["sd_in"]

        lote = df[(df["fecha"].dt.year >= anio_inicio) & (df["fecha"].dt.year <= anio_fin)].copy()
        if lote.empty:
            raise ValueError(f"Sin datos para el periodo {anio_inicio}-{anio_fin}")

        if desplazamiento_simulado_std != 0.0 and "nino12" in lote.columns:
            lote["nino12"] = lote["nino12"] + desplazamiento_simulado_std * float(lote["nino12"].std())

        metricas: list[DriftMetric] = []
        for var, spec in ref_psi.items():
            if var not in lote.columns:
                continue
            actual = lote[var].dropna().to_numpy(dtype=float)
            psi_val = calcular_psi(spec["bordes_internos"], spec["frecuencias"], actual)
            metricas.append(DriftMetric(variable=var, psi=round(psi_val, 4), estado=clasificar_estado_psi(psi_val)))

        psi_max = max((m.psi for m in metricas), default=0.0)
        estado_global = clasificar_estado_psi(psi_max)
        # Nota climática: en variables oceánicas (nino12), PSI alto indica un ciclo ENSO distinto (El Niño/La Niña)
        return DriftReport(
            run_id=run_id,
            periodo_evaluado=f"{anio_inicio}-{anio_fin}",
            total_muestras=int(len(lote)),
            psi_maximo=round(psi_max, 4),
            estado_global=estado_global,
            requiere_reentrenamiento=psi_max >= 0.50,
            variables=tuple(metricas),
        )

    def get_operational_summary(self) -> dict[str, Any]:
        return self.repo.get_inference_telemetry()
