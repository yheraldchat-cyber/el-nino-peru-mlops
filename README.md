# Sistema Inteligente de Alerta Temprana El Niño – Perú (FastAPI + Streamlit + Databricks + BFS)

Solución integral de ingeniería de software e inteligencia artificial para predecir anomalías extremas de precipitación asociadas al fenómeno El Niño en Perú, propagar alertas territoriales mediante Búsqueda en Anchura (BFS) y gestionar el ciclo de vida MLOps en **FastAPI**, **Streamlit** y **Databricks Lakehouse (Delta + MLflow + Asset Bundles)**.

## Estructura del Proyecto

- `src/domain/`: Entidades inmutables (`models.py`), segmentación regional y grafo espacial (`geography.py`), y regla de decisión operativa anti-degeneración (`decision_policy.py`).
- `src/infrastructure/`: Wrappers agnósticos de datos (`data_loader.py`), adaptadores ML/DL (`model_wrapper.py`, `torch_architectures.py`), repositorio versionado con SHA-256 y SQLite (`artifact_repository.py`), y conector Databricks (`databricks_connector.py`).
- `src/application/`: Ingeniería de características sin fuga temporal (`feature_engineering.py`), algoritmo BFS (`bfs_alert_propagation.py`), pipeline MLOps (`training_pipeline.py`), inferencia (`inference_service.py`) y monitoreo PSI (`monitoring_service.py`).
- `src/api/`: Backend REST **FastAPI** (`app.py`, `schemas.py`) + documentación OpenAPI (`/docs`).
- `src/ui/`: Frontend **Streamlit** desacoplado (`streamlit_app.py`, `components.py`, `theme.py`, `api_client.py`) que consume FastAPI vía HTTP.
- `databricks/`: Notebooks PySpark/Delta/MLflow (`01_bronze_silver_spark.py`, `02_gold_mlflow_train_bfs.py`), Asset Bundle (`databricks.yml`) y definición Databricks App (`app.yaml`).
- `tests/`: Suite automatizada `unittest` con integración FastAPI `TestClient`.
- `docs/`: Informe completo del Producto Académico Colaborativo (`INFORME_PAC_EL_NINO_PERU.md` y `PAC_Informe_Sistema_IA_El_Nino_Peru.docx`).

## Cómo Ejecutarlo en Local (FastAPI + Streamlit)

### Opción A: Lanzar toda la plataforma con un solo comando
```powershell
python run_platform.py
```
Esto inicia automáticamente:
- **Backend FastAPI (API REST + Swagger):** `http://127.0.0.1:8000/docs`
- **Frontend Streamlit (Dashboard interactivo):** `http://127.0.0.1:8501/`

### Opción B: Lanzar en terminales separadas
1. Terminal 1 (Backend FastAPI):
   ```powershell
   python run_server.py
   ```
2. Terminal 2 (Frontend Streamlit):
   ```powershell
   python run_streamlit.py
   ```

### Pipeline MLOps y Pruebas
- Entrenar/re-entrenar modelos y registrar artefactos SHA-256:
  ```powershell
  python run_pipeline.py --region costa_norte --epochs 20
  ```
- Ejecutar pruebas automatizadas:
  ```powershell
  python -m unittest discover -s tests -v
  ```

## Despliegue en Databricks

1. Importar la carpeta `databricks/` en tu Workspace de Databricks (o desplegar con Databricks CLI `databricks bundle deploy -t dev` usando `databricks/databricks.yml`).
2. Subir `dataset_el_nino_peru_mensual.csv` al Volume `/Volumes/workspace/el_nino_peru/raw/` y ejecutar el Job `el_nino_medallion_mlops_job` (`01_bronze_silver_spark.py` → `02_gold_mlflow_train_bfs.py`).
3. Para conectar la API local con un endpoint remoto de Databricks Model Serving, definir `DATABRICKS_HOST`, `DATABRICKS_TOKEN` y `DATABRICKS_SERVING_ENDPOINT`.
