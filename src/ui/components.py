from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.ui.theme import ALERT_STYLE_MAP, TOKENS


def render_empty_state(message: str) -> None:
    st.info(message)


def render_error_state(message: str) -> None:
    st.error(message)


def render_kpi_row(meta: dict[str, Any], snapshot: dict[str, Any] | None) -> None:
    ev = meta["evidencia"]
    test_m = ev["metricas_test_clasificacion"]
    reg_m = ev["metricas_test_regresion"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Campeón Clasificación",
        ev["campeon_clasificacion"],
        f"AP Test {test_m['AP']:.3f} | AUC {test_m['ROC_AUC']:.3f}",
    )
    c2.metric(
        "Campeón Regresión Z",
        ev["campeon_regresion"],
        f"Skill {reg_m['skill_test'] * 100:+.1f}% | r={reg_m['corr_test']:.3f}",
    )
    c3.metric(
        "Latencia Local p95",
        f"{ev['p95_latencia_ms']:.2f} ms",
        f"Umbral alerta {meta['contract']['umbral_alerta']}",
    )
    if snapshot:
        bfs = snapshot["propagacion_bfs"]
        c4.metric(
            "Alertas Rojas / BFS",
            f"{snapshot['total_alertas_rojas']} / {bfs['total_nodos_alcanzados']}",
            f"Corte {snapshot['fecha_observada']}",
        )
    else:
        c4.metric("Alertas Rojas / BFS", "--", "Sin escenario evaluado")


def render_spatial_map(all_cells: list[dict[str, Any]], snapshot: dict[str, Any] | None) -> None:
    if not all_cells:
        render_empty_state("No hay celdas geográficas disponibles para graficar.")
        return

    pred_map = {p["celda"]: p for p in (snapshot or {}).get("predicciones", [])}
    bfs_map = {n["celda"]: n for n in ((snapshot or {}).get("propagacion_bfs") or {}).get("nodos", [])}

    fig, ax = plt.subplots(figsize=(TOKENS.map_fig_width, TOKENS.map_fig_height))
    lons_bg, lats_bg, colors_bg = [], [], []
    lons_bfs, lats_bfs = [], []

    for cell in all_cells:
        cid = cell["celda"]
        pred = pred_map.get(cid)
        color = TOKENS.color_neutral
        if pred:
            color = ALERT_STYLE_MAP.get(pred["nivel_alerta"], (TOKENS.color_neutral, ""))[0]
        lons_bg.append(cell["longitud"])
        lats_bg.append(cell["latitud"])
        colors_bg.append(color)
        if cid in bfs_map:
            lons_bfs.append(cell["longitud"])
            lats_bfs.append(cell["latitud"])

    ax.scatter(lons_bg, lats_bg, c=colors_bg, s=90, marker="s", edgecolors="#0F172A", linewidths=0.5)
    if lons_bfs:
        ax.scatter(
            lons_bfs,
            lats_bfs,
            facecolors="none",
            edgecolors=TOKENS.color_primary,
            s=115,
            marker="s",
            linewidths=1.8,
            label="Alcanzado por BFS",
        )
        ax.legend(loc="lower left", fontsize=8)

    ax.set_title("Mapa de Alerta (1°×1°) y Propagación BFS")
    ax.set_xlabel("Longitud")
    ax.set_ylabel("Latitud")
    ax.grid(alpha=0.2, linestyle="--")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_bfs_node_recursive(node: dict[str, Any], indent: int = 0) -> str:
    """Genera líneas Markdown recursivas para visualizar el árbol de expansión BFS."""
    prefix = "&nbsp;" * (indent * 4) + ("└─ " if indent > 0 else "")
    riesgo_pct = node["riesgo_propagado"] * 100.0
    line = (
        f"{prefix}**Nivel {node['nivel_bfs']} · Celda #{node['celda']}** "
        f"`({node['latitud']}, {node['longitud']})` [{node['region']}] — "
        f"Riesgo propagado: **{riesgo_pct:.1f}%**"
    )
    lines = [line]
    for child in node.get("hijos", []):
        lines.append(render_bfs_node_recursive(child, indent + 1))
    return "\n\n".join(lines)


def render_bfs_tree(snapshot: dict[str, Any] | None) -> None:
    if not snapshot or not snapshot.get("propagacion_bfs"):
        render_empty_state("Ejecuta la evaluación regional para generar el árbol BFS.")
        return

    bfs = snapshot["propagacion_bfs"]
    st.caption(
        f"Focos: {len(bfs['celdas_foco'])} | Nodos alcanzados: {bfs['total_nodos_alcanzados']} | "
        f"Nodos por nivel: {bfs['nodos_por_nivel']}"
    )

    macroregiones = bfs["arbol_jerarquico"].get("macroregiones", [])
    if not macroregiones:
        render_empty_state("El árbol BFS no produjo macroregiones afectadas.")
        return

    with st.container(height=TOKENS.table_max_height_px):
        for macro in macroregiones:
            with st.expander(f"Macroregión: {macro['etiqueta']} ({len(macro['focos'])} focos)", expanded=True):
                for foco in macro["focos"]:
                    st.markdown(render_bfs_node_recursive(foco), unsafe_allow_html=True)


def render_overflow_dataframe(rows: list[dict[str, Any]], empty_msg: str) -> None:
    if not rows:
        render_empty_state(empty_msg)
        return
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, height=TOKENS.table_max_height_px)
