from __future__ import annotations

from pydantic import BaseModel, Field


class PredictByCellRequest(BaseModel):
    celda: int = Field(..., ge=0, description="Identificador numérico de la celda de grilla")
    fecha_observada: str = Field(..., description="Último mes observado YYYY-MM-DD")


class PredictWindowRequest(BaseModel):
    celda: int = Field(default=0, ge=0)
    latitud: float = Field(default=-5.5)
    longitud: float = Field(default=-80.5)
    region: str = Field(default="costa_norte")
    fecha_observada: str = Field(default="2023-02-01")
    fecha_objetivo: str = Field(default="2023-03-01")
    ventana: list[list[float]] = Field(..., description="Matriz 12xD con el orden exacto de variables del contrato")


class SnapshotBfsRequest(BaseModel):
    fecha_observada: str = Field(..., description="Fecha de corte YYYY-MM-DD")
    region: str = Field(default="costa_norte", description="costa_norte | resto_costa | sierra | selva | nacional")
    profundidad_bfs: int = Field(default=3, ge=0, le=8)
    factor_atenuacion: float = Field(default=0.72, gt=0.0, le=1.0)


class RetrainRequest(BaseModel):
    region_objetivo: str = Field(default="costa_norte")
    incluir_deep_learning: bool = Field(default=False)
    epochs_dl: int = Field(default=15, ge=1, le=50)
