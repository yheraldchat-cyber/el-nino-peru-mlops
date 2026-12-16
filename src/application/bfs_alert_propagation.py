from __future__ import annotations

from collections import deque
from typing import Any, Iterable

from src.domain.geography import ETIQUETAS_REGION, construir_grafo_espacial
from src.domain.models import BfsNodeResult, BfsPropagationResult, GeoCell


def propagar_alerta_bfs(
    celdas: Iterable[GeoCell],
    celdas_foco: list[int],
    probabilidades_por_celda: dict[int, float] | None = None,
    profundidad_maxima: int = 3,
    factor_atenuacion: float = 0.72,
    incluir_diagonales: bool = True,
) -> BfsPropagationResult:
    """
    Ejecuta Búsqueda en Anchura (BFS) sobre el grafo espacial de celdas de Perú.

    Propósito operativo:
    Dada una o más celdas foco donde el modelo de IA detectó ALERTA_ROJA,
    el algoritmo BFS explora por niveles de distancia topológica (saltos de vecindad)
    las celdas colindantes para construir un árbol de expansión territorial y priorizar
    planes de contingencia regional (COEN / gestión de cuencas).

    Complejidad: O(V + E) donde V es el número de celdas y E las adyacencias espaciales.
    """
    mapa_celdas: dict[int, GeoCell] = {c.celda: c for c in celdas}
    if not mapa_celdas:
        raise ValueError("El conjunto de celdas no puede estar vacío.")
    if not celdas_foco:
        raise ValueError("Debe especificar al menos una celda foco para iniciar BFS.")

    focos_validos = sorted({int(c) for c in celdas_foco if int(c) in mapa_celdas})
    if not focos_validos:
        raise ValueError("Ninguna de las celdas foco existe en la grilla geográfica.")
    if profundidad_maxima < 0:
        raise ValueError("profundidad_maxima debe ser >= 0.")

    grafo = construir_grafo_espacial(mapa_celdas.values(), incluir_diagonales=incluir_diagonales)
    probs = probabilidades_por_celda or {}

    cola: deque[tuple[int, int, int | None, tuple[int, ...], float]] = deque()
    visitados: set[int] = set()
    resultados: list[BfsNodeResult] = []
    hijos_por_nodo: dict[int, list[int]] = {}

    for foco in focos_validos:
        visitados.add(foco)
        riesgo_base = float(probs.get(foco, 1.0))
        cola.append((foco, 0, None, (foco,), riesgo_base))
        hijos_por_nodo[foco] = []

    while cola:
        actual, nivel, padre, ruta, riesgo_raiz = cola.popleft()
        geo = mapa_celdas[actual]
        riesgo_local = float(probs.get(actual, 0.0))
        riesgo_atenuado = max(riesgo_local, riesgo_raiz * (factor_atenuacion**nivel))

        resultados.append(
            BfsNodeResult(
                celda=actual,
                latitud=geo.latitud,
                longitud=geo.longitud,
                region=geo.region,
                nivel_bfs=nivel,
                celda_padre=padre,
                riesgo_propagado=round(min(1.0, riesgo_atenuado), 4),
                ruta_desde_foco=ruta,
            )
        )

        if nivel >= profundidad_maxima:
            continue

        for vecino in grafo.get(actual, ()):
            if vecino in visitados:
                continue
            visitados.add(vecino)
            hijos_por_nodo.setdefault(actual, []).append(vecino)
            hijos_por_nodo.setdefault(vecino, [])
            cola.append((vecino, nivel + 1, actual, ruta + (vecino,), riesgo_raiz))

    nodos_por_nivel: dict[int, int] = {}
    for nodo in resultados:
        nodos_por_nivel[nodo.nivel_bfs] = nodos_por_nivel.get(nodo.nivel_bfs, 0) + 1

    arbol_jerarquico = _construir_arbol_jerarquico(
        focos=focos_validos,
        resultados=resultados,
        hijos_por_nodo=hijos_por_nodo,
    )

    return BfsPropagationResult(
        celdas_foco=tuple(focos_validos),
        profundidad_maxima=profundidad_maxima,
        factor_atenuacion=factor_atenuacion,
        total_nodos_alcanzados=len(resultados),
        nodos_por_nivel=dict(sorted(nodos_por_nivel.items())),
        nodos=tuple(resultados),
        arbol_jerarquico=arbol_jerarquico,
    )


def _construir_arbol_jerarquico(
    focos: list[int],
    resultados: list[BfsNodeResult],
    hijos_por_nodo: dict[int, list[int]],
) -> dict[str, Any]:
    """Estructura un árbol jerárquico Nacional -> Macroregión -> Árbol de expansión BFS."""
    por_id = {r.celda: r for r in resultados}

    def serializar_subarbol(celda_id: int) -> dict[str, Any]:
        info = por_id[celda_id]
        return {
            "celda": info.celda,
            "latitud": info.latitud,
            "longitud": info.longitud,
            "region": info.region,
            "nivel_bfs": info.nivel_bfs,
            "riesgo_propagado": info.riesgo_propagado,
            "hijos": [serializar_subarbol(h) for h in hijos_por_nodo.get(celda_id, [])],
        }

    regiones_afectadas: dict[str, list[int]] = {}
    for foco in focos:
        reg = por_id[foco].region
        regiones_afectadas.setdefault(reg, []).append(foco)

    return {
        "nombre": "PERÚ - Sistema Nacional de Alerta Temprana El Niño",
        "tipo": "raiz_nacional",
        "total_celdas_alcanzadas": len(resultados),
        "macroregiones": [
            {
                "region": reg,
                "etiqueta": ETIQUETAS_REGION.get(reg, reg),
                "tipo": "macroregion",
                "focos": [serializar_subarbol(f) for f in lista_focos],
            }
            for reg, lista_focos in sorted(regiones_afectadas.items())
        ],
    }
