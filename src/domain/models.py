from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GeoCell:
    """Representa una celda espacial de la grilla climática de Perú."""

    celda: int
    latitud: float
    longitud: float
    region: str


@dataclass(frozen=True)
class SplitYears:
    """Años asignados a cada partición cronológica disjunta."""

    train: tuple[int, ...]
    validacion: tuple[int, ...]
    test: tuple[int, ...]


@dataclass(frozen=True)
class ModelContract:
    """Contrato inmutable de inferencia para garantizar reproducibilidad en producción."""

    version: int
    run_id: str
    region_objetivo: str
    modelo_clasificacion: str
    formato_clasificacion: str
    modelo_regresion: str
    formato_regresion: str
    variables: tuple[str, ...]
    ventana: int
    stride: int
    horizonte_meses: int
    umbral_alerta: float
    umbral_vigilancia: float
    temporada_lluvias_meses: tuple[int, ...]
    costos: dict[str, int]
    desestandarizar_regresion: dict[str, float] | None


@dataclass(frozen=True)
class RunMetrics:
    """Métricas de desempeño de un modelo entrenado."""

    modelo: str
    ap_val: float
    roc_auc_val: float
    f1_val: float
    precision_val: float
    recall_val: float
    costo_j_val: int
    umbral: float
    tiempo_entrenamiento_s: float
    ap_test: float | None = None
    roc_auc_test: float | None = None
    f1_test: float | None = None
    precision_test: float | None = None
    recall_test: float | None = None
    costo_j_test: int | None = None
    p95_latencia_ms: float | None = None


@dataclass(frozen=True)
class PredictionResult:
    """Resultado inmutable de una predicción individual en producción."""

    request_id: str
    run_id: str
    celda: int
    latitud: float
    longitud: float
    region: str
    fecha_observada: str
    fecha_objetivo: str
    probabilidad_extremo: float
    nivel_alerta: str
    alerta_binaria: int
    z_anomalia_predicho: float
    latencia_ms: float


@dataclass(frozen=True)
class BfsNodeResult:
    """Nodo visitado durante la propagación espacial BFS."""

    celda: int
    latitud: float
    longitud: float
    region: str
    nivel_bfs: int
    celda_padre: int | None
    riesgo_propagado: float
    ruta_desde_foco: tuple[int, ...]


@dataclass(frozen=True)
class BfsPropagationResult:
    """Resultado completo de la búsqueda en anchura (BFS) sobre el grafo espacial."""

    celdas_foco: tuple[int, ...]
    profundidad_maxima: int
    factor_atenuacion: float
    total_nodos_alcanzados: int
    nodos_por_nivel: dict[int, int]
    nodos: tuple[BfsNodeResult, ...]
    arbol_jerarquico: dict[str, Any]


@dataclass(frozen=True)
class DriftMetric:
    """Métrica PSI de deriva para una variable de entrada."""

    variable: str
    psi: float
    estado: str


@dataclass(frozen=True)
class DriftReport:
    """Reporte consolidado de monitoreo de deriva y salud del servicio."""

    run_id: str
    periodo_evaluado: str
    total_muestras: int
    psi_maximo: float
    estado_global: str
    requiere_reentrenamiento: bool
    variables: tuple[DriftMetric, ...]
