from __future__ import annotations

import logging
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    PredictByCellRequest,
    PredictWindowRequest,
    RetrainRequest,
    SnapshotBfsRequest,
)
from src.application.inference_service import InferenceService
from src.application.monitoring_service import MonitoringService
from src.application.training_pipeline import ejecutar_pipeline_mlops
from src.infrastructure.artifact_repository import ArtifactRepository
from src.infrastructure.data_loader import ClimateDataLoader
from src.infrastructure.databricks_connector import DatabricksConnector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("elnino.api")

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    repository: ArtifactRepository | None = None,
    data_loader: ClimateDataLoader | None = None,
) -> FastAPI:
    """Fábrica de la aplicación FastAPI con inyección de dependencias."""
    repo = repository or ArtifactRepository()
    loader = data_loader or ClimateDataLoader()
    inference_svc = InferenceService(repository=repo, data_loader=loader)
    monitoring_svc = MonitoringService(repository=repo, data_loader=loader)
    databricks_conn = DatabricksConnector()

    app = FastAPI(
        title="Sistema Inteligente de Alerta Temprana El Niño – Perú",
        description="API MLOps de predicción de lluvias extremas, propagación espacial BFS y monitoreo de deriva PSI.",
        version="2.0.0",
    )

    @app.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        trace_id = uuid.uuid4().hex[:8]
        logger.warning("Validation error [%s] %s: %s", trace_id, request.url.path, exc)
        return JSONResponse(status_code=400, content={"error": "VALIDATION_ERROR", "detail": str(exc), "trace_id": trace_id})

    @app.exception_handler(FileNotFoundError)
    async def not_found_handler(request: Request, exc: FileNotFoundError) -> JSONResponse:
        trace_id = uuid.uuid4().hex[:8]
        logger.error("Resource missing [%s] %s: %s", trace_id, request.url.path, exc)
        return JSONResponse(status_code=404, content={"error": "ARTIFACT_NOT_FOUND", "detail": str(exc), "trace_id": trace_id})

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        trace_id = uuid.uuid4().hex[:8]
        logger.exception("Unhandled error [%s] %s", trace_id, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "INTERNAL_SERVER_ERROR", "detail": str(exc), "trace_id": trace_id},
        )

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_dashboard() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard no encontrado")
        return FileResponse(index_path)

    @app.get("/health")
    def health_check() -> dict[str, Any]:
        meta = inference_svc.get_active_metadata()
        telemetry = monitoring_svc.get_operational_summary()
        return {
            "status": "OK" if meta["integridad_sha256_ok"] else "DEGRADED",
            "active_run_id": meta["contract"]["run_id"],
            "modelo_clasificacion": meta["contract"]["modelo_clasificacion"],
            "modelo_regresion": meta["contract"]["modelo_regresion"],
            "region_objetivo": meta["contract"]["region_objetivo"],
            "integridad_sha256_ok": meta["integridad_sha256_ok"],
            "telemetria": telemetry,
            "databricks": databricks_conn.get_integration_status(),
        }

    @app.get("/api/v1/databricks/status")
    def databricks_status() -> dict[str, Any]:
        return databricks_conn.get_integration_status()

    @app.get("/api/v1/metadata")
    def get_metadata() -> dict[str, Any]:
        meta = inference_svc.get_active_metadata()
        celdas = [asdict(c) for c in inference_svc.list_cells()]
        fechas = inference_svc.list_available_dates()
        return {
            **meta,
            "celdas": celdas,
            "fechas_disponibles": fechas,
        }

    @app.get("/api/v1/runs")
    def list_mlops_runs() -> dict[str, Any]:
        return {
            "active_run_id": repo.get_active_run_id(),
            "runs": repo.list_runs(),
        }

    @app.post("/api/v1/predict")
    def predict_cell(payload: PredictByCellRequest) -> dict[str, Any]:
        result = inference_svc.predict_for_cell_and_date(
            celda=payload.celda,
            fecha_observada=payload.fecha_observada,
        )
        return asdict(result)

    @app.post("/api/v1/predict/window")
    def predict_raw_window(payload: PredictWindowRequest) -> dict[str, Any]:
        meta = inference_svc.get_active_metadata()
        variables = meta["contract"]["variables"]
        df_win = pd.DataFrame(payload.ventana, columns=variables)
        result = inference_svc.predict_window(
            ventana_df=df_win,
            celda=payload.celda,
            latitud=payload.latitud,
            longitud=payload.longitud,
            region=payload.region,
            fecha_observada=payload.fecha_observada,
            fecha_objetivo=payload.fecha_objetivo,
        )
        return asdict(result)

    @app.post("/api/v1/alerts/snapshot-bfs")
    def snapshot_and_bfs(payload: SnapshotBfsRequest) -> dict[str, Any]:
        return inference_svc.evaluate_regional_snapshot_and_bfs(
            fecha_observada=payload.fecha_observada,
            region=payload.region,
            profundidad_bfs=payload.profundidad_bfs,
            factor_atenuacion=payload.factor_atenuacion,
        )

    @app.get("/api/v1/monitoring/drift")
    def get_drift_report(
        anio_inicio: int = Query(default=2017, ge=1981, le=2025),
        anio_fin: int = Query(default=2025, ge=1981, le=2025),
        desplazamiento_simulado_std: float = Query(default=0.0, ge=0.0, le=5.0),
    ) -> dict[str, Any]:
        report = monitoring_svc.evaluar_deriva_periodo(
            anio_inicio=anio_inicio,
            anio_fin=anio_fin,
            desplazamiento_simulado_std=desplazamiento_simulado_std,
        )
        return {
            **asdict(report),
            "variables": [asdict(v) for v in report.variables],
            "telemetria": monitoring_svc.get_operational_summary(),
        }

    @app.post("/api/v1/mlops/retrain")
    def trigger_retrain(payload: RetrainRequest) -> dict[str, Any]:
        evidencia = ejecutar_pipeline_mlops(
            region_objetivo=payload.region_objetivo,
            incluir_deep_learning=payload.incluir_deep_learning,
            epochs_dl=payload.epochs_dl,
            data_loader=loader,
            repository=repo,
        )
        inference_svc.invalidate_cache()
        return {"status": "RETRAINED_AND_PROMOTED", "evidencia": evidencia}

    return app


app = create_app()
