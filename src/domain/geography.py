from __future__ import annotations

from math import sqrt
from typing import Iterable

from src.domain.models import GeoCell

REGIONES_VALIDAS: tuple[str, ...] = (
    "costa_norte",
    "resto_costa",
    "sierra",
    "selva",
)

ETIQUETAS_REGION: dict[str, str] = {
    "costa_norte": "Costa Norte (Tumbes, Piura, Lambayeque, La Libertad)",
    "resto_costa": "Resto de Costa (Centro y Sur)",
    "sierra": "Sierra Andina",
    "selva": "Selva Amazónica",
}


def clasificar_region(latitud: float, longitud: float) -> str:
    """Clasifica una celda 1°x1° de Perú en una de las 4 macroregiones climáticas."""
    if latitud >= -8.5 and longitud <= -78.5:
        return "costa_norte"
    if (
        (latitud < -8.5 and longitud <= -76.5 and latitud >= -14.5)
        or (latitud < -14.5 and longitud <= -71.5 and (latitud + 0.8 * longitud) < -71.0)
    ):
        return "resto_costa"
    if longitud >= -75.5 and latitud >= -13.5:
        return "selva"
    return "sierra"


def construir_grafo_espacial(
    celdas: Iterable[GeoCell],
    paso_grados: float = 1.0,
    incluir_diagonales: bool = True,
) -> dict[int, tuple[int, ...]]:
    """Construye un grafo de adyacencia determinista entre celdas geográficas vecinas."""
    lista_celdas = sorted(celdas, key=lambda c: c.celda)
    umbral_distancia = (paso_grados * sqrt(2) + 0.05) if incluir_diagonales else (paso_grados + 0.05)

    adyacencia: dict[int, list[int]] = {c.celda: [] for c in lista_celdas}
    for i, origen in enumerate(lista_celdas):
        for destino in lista_celdas[i + 1 :]:
            d_lat = origen.latitud - destino.latitud
            d_lon = origen.longitud - destino.longitud
            dist = sqrt(d_lat * d_lat + d_lon * d_lon)
            if 0.0 < dist <= umbral_distancia:
                adyacencia[origen.celda].append(destino.celda)
                adyacencia[destino.celda].append(origen.celda)

    return {k: tuple(sorted(v)) for k, v in adyacencia.items()}
