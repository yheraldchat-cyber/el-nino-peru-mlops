from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

import httpx
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.ui.api_client import ApiClientError, ElNinoApiClient
from src.ui.components import (
    render_bfs_tree,
    render_empty_state,
    render_error_state,
    render_kpi_row,
    render_overflow_dataframe,
    render_spatial_map,
)

DEFAULT_API_PORT = int(os.environ.get("ELNINO_INTERNAL_API_PORT", "8000"))
API_BASE_URL = os.environ.get("ELNINO_API_URL", f"http://127.0.0.1:{DEFAULT_API_PORT}")

st.set_page_config(
    page_title="El Niño – Perú | Alerta Temprana MLOps + BFS",
    page_icon="🌧️",
    layout="wide",
)


@st.cache_resource
def ensure_fastapi_backend(base_url: str, port: int) -> bool:
    """Si el backend FastAPI no está levantado (p.ej. Streamlit Cloud / Databricks Apps), lo inicia en segundo plano."""
    try:
        if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
            return True
    except Exception:
        pass

    if not base_url.startswith(("http://127.0.0.1", "http://localhost")):
        return False

    import uvicorn

    config = uvicorn.Config("src.api.app:app", host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(30):
        try:
            if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> None:
    # En Databricks Apps el puerto principal 8000 pertenece a Streamlit; usar puerto interno para FastAPI si hace falta
    api_url = API_BASE_URL
    api_port = DEFAULT_API_PORT
    if os.environ.get("DATABRICKS_APP_PORT") and "ELNINO_API_URL" not in os.environ:
        api_port = 8001
        api_url = f"http://127.0.0.1:{api_port}"

    ensure_fastapi_backend(api_url, api_port)
    client = ElNinoApiClient(base_url=api_url)

    st.title("Sistema Inteligente de Alerta Temprana El Niño – Perú")
    st.caption(
        "Frontend Streamlit desacoplado · Consume API REST FastAPI · "
        "Mejoras A+B+C+D + Propagación Espacial BFS + Monitoreo PSI"
    )

    try:
        with st.spinner("Conectando con backend FastAPI y verificando artefactos SHA-256..."):
            health = client.get_health()
            meta = client.get_metadata()
    except ApiClientError as exc:
        render_error_state(
            f"{exc}\n\nSi ejecutas por separado, inicia el backend FastAPI primero: `python run_server.py`"
        )
        return

    with st.sidebar:
        st.header("Estado del Servicio FastAPI")
        if health["status"] == "OK" and health["integridad_sha256_ok"]:
            st.success(f"Backend OK · Run {health['active_run_id']}")
        else:
            st.error(f"Estado degradado: {health}")
        st.text(f"API URL: {api_url}")
        st.text(f"Modelo Clf: {health['modelo_clasificacion']}")
        st.text(f"Modelo Reg: {health['modelo_regresion']}")
        st.text(f"Región: {health['region_objetivo']}")
        dbx_info = health.get("databricks", {})
        if dbx_info:
            st.caption(f"Databricks: {dbx_info.get('mode', 'LOCAL')}")

    tab_sim, tab_cell, tab_mlops, tab_drift = st.tabs(
        [
            "1. Alerta Regional & BFS",
            "2. Predicción por Celda",
            "3. Benchmark & Registro MLOps",
            "4. Monitoreo Deriva PSI",
        ]
    )

    with tab_sim:
        fechas = list(reversed(meta.get("fechas_disponibles", [])))
        default_idx = fechas.index("2023-02-01") if "2023-02-01" in fechas else 0

        c_f, c_r, c_d, c_b = st.columns([2, 2, 1, 1])
        fecha_sel = c_f.selectbox("Mes observado (corte)", fechas, index=default_idx)
        region_sel = c_r.selectbox(
            "Región objetivo",
            ["costa_norte", "nacional", "resto_costa", "sierra", "selva"],
            index=0,
        )
        depth_sel = int(c_d.number_input("Profundidad BFS", min_value=1, max_value=6, value=3))
        run_eval = c_b.button("Evaluar + BFS", type="primary", use_container_width=True)

        if "snapshot" not in st.session_state or run_eval:
            try:
                with st.spinner(f"Consultando FastAPI para {fecha_sel} ({region_sel})..."):
                    st.session_state["snapshot"] = client.evaluate_snapshot_bfs(
                        fecha_observada=fecha_sel,
                        region=region_sel,
                        profundidad_bfs=depth_sel,
                    )
            except ApiClientError as exc:
                render_error_state(str(exc))

        snapshot = st.session_state.get("snapshot")
        render_kpi_row(meta, snapshot)

        col_map, col_tree = st.columns([1, 1.2])
        with col_map:
            render_spatial_map(meta.get("celdas", []), snapshot)
        with col_tree:
            st.subheader("Árbol de Propagación Territorial (BFS)")
            render_bfs_tree(snapshot)

        if snapshot:
            st.subheader("Detalle de Predicciones por Celda")
            render_overflow_dataframe(snapshot.get("predicciones", []), "Sin predicciones en el escenario.")

    with tab_cell:
        celdas = meta.get("celdas", [])
        if not celdas:
            render_empty_state("No hay celdas registradas.")
        else:
            opciones = {
                f"Celda #{c['celda']} ({c['latitud']}, {c['longitud']}) - {c['region']}": c["celda"]
                for c in celdas
            }
            col_c1, col_c2, col_c3 = st.columns([2.5, 1.5, 1])
            etiqueta_celda = col_c1.selectbox("Celda geográfica", list(opciones.keys()))
            fecha_celda = col_c2.selectbox("Fecha observada", fechas, index=default_idx, key="cell_date")
            if col_c3.button("Predecir Celda", use_container_width=True):
                try:
                    with st.spinner("Ejecutando inferencia en FastAPI..."):
                        res = client.predict_cell(opciones[etiqueta_celda], fecha_celda)
                    st.session_state["cell_pred"] = res
                except ApiClientError as exc:
                    render_error_state(str(exc))

            if "cell_pred" in st.session_state:
                st.json(st.session_state["cell_pred"])

    with tab_mlops:
        st.subheader("Benchmark Validación vs Test (Run Activo)")
        render_overflow_dataframe(meta.get("comparacion_modelos", []), "Sin tabla comparativa.")

        st.subheader("Historial de Versiones Registradas (`mlops_registry`)")
        try:
            runs_data = client.get_runs()
            render_overflow_dataframe(runs_data.get("runs", []), "Sin runs registrados.")
        except ApiClientError as exc:
            render_error_state(str(exc))

        with st.expander("Automatización: Disparar Reentrenamiento MLOps"):
            reg_retrain = st.selectbox(
                "Región a reentrenar",
                ["costa_norte", "nacional", "resto_costa", "sierra", "selva"],
                key="retrain_region",
            )
            inc_dl = st.checkbox("Incluir redes PyTorch (tarda ~35s)", value=False)
            if st.button("Ejecutar Pipeline MLOps"):
                try:
                    with st.spinner("Ejecutando pipeline de entrenamiento, SHA-256 y promoción..."):
                        out = client.trigger_retrain(reg_retrain, inc_dl)
                    st.success("Nuevo modelo entrenado, verificado y promovido a producción.")
                    st.json(out)
                except ApiClientError as exc:
                    render_error_state(str(exc))

    with tab_drift:
        st.subheader("Auditoría de Deriva Poblacional (PSI) vs Entrenamiento (1981–2007)")
        c_y1, c_y2, c_sim, c_btn = st.columns([1, 1, 1.5, 1])
        y1 = int(c_y1.number_input("Año inicio", min_value=1981, max_value=2025, value=2017))
        y2 = int(c_y2.number_input("Año fin", min_value=1981, max_value=2025, value=2025))
        sim_std = float(c_sim.slider("Desplazamiento simulado Niño 1+2 (std)", 0.0, 3.0, 0.0, 0.25))

        if c_btn.button("Auditar PSI", use_container_width=True) or "drift_report" not in st.session_state:
            try:
                with st.spinner("Calculando PSI en FastAPI..."):
                    st.session_state["drift_report"] = client.get_drift(y1, y2, sim_std)
            except ApiClientError as exc:
                render_error_state(str(exc))

        drift = st.session_state.get("drift_report")
        if drift:
            m1, m2, m3 = st.columns(3)
            m1.metric("Estado Global", drift["estado_global"])
            m2.metric("PSI Máximo", f"{drift['psi_maximo']:.4f}")
            m3.metric("Latencia HTTP p95", f"{drift['telemetria']['p95_ms']:.2f} ms")
            render_overflow_dataframe(drift.get("variables", []), "Sin variables PSI.")


if __name__ == "__main__":
    main()
