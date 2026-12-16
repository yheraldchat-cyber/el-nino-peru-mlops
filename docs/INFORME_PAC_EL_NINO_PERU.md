# PRODUCTO ACADÉMICO COLABORATIVO (PAC)
## Diseño, Desarrollo e Implementación de un Sistema de Inteligencia Artificial en Producción: Alerta Temprana de Lluvias Extremas Asociadas al Fenómeno El Niño en el Perú

---

### CARÁTULA

- **Institución:** Universidad Continental – Escuela de Posgrado / Ingeniería de Sistemas
- **Asignatura:** Ingeniería de Sistemas Inteligentes / Ingeniería de Software para IA
- **Título del Proyecto:** Sistema Inteligente de Predicción de Anomalías de Precipitación y Propagación Territorial de Alertas (El Niño – Perú) con **FastAPI, Streamlit, Databricks (Delta Lake + MLflow) y Algoritmo BFS**
- **Modalidad:** Producto Académico Colaborativo (Equipo de 3 a 4 integrantes)
- **Integrantes del Equipo (participación activa):**
  1. **[COMPLETAR: Apellidos y Nombres – Líder del Equipo / Responsable del envío PAC]** — Rol: Arquitectura de Software, Integración API y MLOps
  2. **[COMPLETAR: Apellidos y Nombres – Integrante 2]** — Rol: Ingeniería de Datos, Pipeline Bronze/Silver/Gold y Feature Engineering
  3. **[COMPLETAR: Apellidos y Nombres – Integrante 3]** — Rol: Modelado ML/DL, Calibración Regional y Evaluación de Métricas
  4. **[COMPLETAR: Apellidos y Nombres – Integrante 4]** *(opcional si son 3)* — Rol: Algoritmo BFS, Pruebas Automatizadas, Dashboard y Monitoreo PSI
- **Docente:** [COMPLETAR: Nombre del Docente]
- **Fecha de Entrega:** Diciembre de 2026

### Organización Interna del Equipo y Cronograma de Coordinación

| Fase / Hito | Responsable(s) | Entregable Verificable |
|---|---|---|
| Reunión 1: Análisis del problema y diagnóstico inicial | Todo el equipo | `Diagnostico de resultados - Clase 3 El Nino Peru.docx` |
| Reunión 2: Diseño de arquitectura, requerimientos y mejoras A+B+C+D | Líder + Integrante 2 | `src/domain/`, `src/infrastructure/` |
| Reunión 3: Implementación MLOps, BFS, API REST y Dashboard | Integrante 3 + Integrante 4 | `src/application/`, `src/api/`, `mlops_registry/` |
| Reunión 4: Pruebas automatizadas, auditoría de resultados y entrega PAC | Líder (envío único) | `tests/test_system.py`, `docs/PAC_Informe_Sistema_IA_El_Nino_Peru.docx` |

---

## 1. Análisis del Problema Real en Entorno de Producción

El fenómeno El Niño —y particularmente su manifestación local **El Niño Costero** (eventos extremos de 1983, 1998, 2017 y 2023)— genera lluvias torrenciales, desbordes de ríos, interrupción de vías y pérdidas agrícolas y de infraestructura crítica, principalmente en la costa norte del Perú (Tumbes, Piura, Lambayeque y La Libertad).

El proyecto parte de un pipeline experimental previo (`Dataset_El_Nino_Peru_Colab_Final.ipynb` y `Clase3_El_Nino_Peru_Result.ipynb`) que integra dos fuentes reales:
1. **PISCOp v3.0 mensual** (SENAMHI / Figshare DOI `10.6084/m9.figshare.32411886`): grilla de precipitación mensual sobre Perú (1981–2025, 19,121 subceldas originales agregadas a 204 celdas válidas de 1°×1°, 110,160 registros).
2. **NOAA CPC ERSST v5**: índices oceánicos mensuales de anomalía de temperatura superficial del mar (`nino12`, `nino3`, `nino4`, `nino34`).

### Diagnóstico del Problema Técnico Inicial

Según el documento de diagnóstico (`Diagnostico de resultados - Clase 3 El Nino Peru.docx`), el prototipo inicial de notebook presentaba cuatro fallas estructurales que impedían su paso a producción:
1. **Dilución espacial de la señal:** Al mezclar las 204 celdas de todo el Perú (costa, sierra y selva) en un único modelo, la fuerte señal oceánica de la costa norte quedaba opacada por ~180 celdas andinas y amazónicas donde ENSO explica muy poca varianza mensual. En consecuencia, ningún modelo de regresión superaba a la climatología (`CNN1D` RMSE = 62.35 mm vs Climatología 62.09 mm) y el mejor clasificador (`CNN_LSTM`) obtenía un `AP = 0.157` frente a un azar de `0.108`.
2. **Objetivo en milímetros sin estandarización:** Las celdas de selva y sierra dominan la varianza absoluta en mm, haciendo que las anomalías extremas de la costa norte árida sean incomparables entre estaciones y meses.
3. **Inclusión de meses secos:** Evaluar eventos extremos en temporada seca (mayo–noviembre) en la costa carece de sentido físico.
4. **Regla de decisión degenerada y defecto de exportación:** Con costo `5000·FN + 250·FP` (razón 20:1) y sin restricción de precisión mínima, el ganador (`DecisionTree`, umbral 0.02) predecía `alerta = 1.0` en el 100% de los meses de prueba (18,233 falsas alarmas en validación). Además, el script exportado `arquitectura.py` contenía un defecto oculto (`WINDOW_SIZE = 20` fijo frente a ventanas de 12 meses).

Para resolver esto en un sistema productivo real, implementamos íntegramente las mejoras **A + B + C + D**, añadimos la variable física **`gradiente_costero = nino12 - nino34`** (indicador clave de El Niño Costero frente al Niño Canónico de 2015–2016) y construimos una plataforma de software modular con API REST, MLOps, monitoreo PSI y propagación espacial BFS.

---

## 2. Requerimientos del Sistema y Pertinencia del Uso de IA

### 2.1 Requerimientos Funcionales (RF)
- **RF-01 Ingesta y Agregación Silver:** Leer y agregar las grillas mensuales PISCOp + NOAA en bloques de 1°×1° con caché Parquet (`data/processed/piscop_1deg_base.parquet`), clasificando cada celda en macroregiones (`costa_norte`, `resto_costa`, `sierra`, `selva`).
- **RF-02 Construcción de Ventanas sin Fuga Temporal:** Generar secuencias de 12 meses consecutivos (`W=12`) con partición cronológica estricta (`train`: 1981–2007, `validacion`: 2008–2016, `test`: 2017–2025) y estandarización Z-score aprendida exclusivamente en entrenamiento.
- **RF-03 Inferencia Dual (Clasificación + Regresión):** Predecir mediante API REST (`POST /api/v1/predict`) la probabilidad de lluvia extrema en `t+1`, el nivel operativo (`NORMAL`, `VIGILANCIA`, `ALERTA_ROJA`) y la magnitud esperada en desviaciones estándar (`z_anomalia_predicho`).
- **RF-04 Propagación Territorial con BFS:** Ejecutar Búsqueda en Anchura (`POST /api/v1/alerts/snapshot-bfs`) a partir de celdas foco en alerta para determinar el impacto por niveles de vecindad y el árbol jerárquico territorial.
- **RF-05 Gestión MLOps y Monitoreo:** Versionar entrenamientos con `run_id`, verificar integridad mediante hashes SHA-256 (`manifest.json`), registrar telemetría en SQLite y calcular deriva de datos mediante PSI (`GET /api/v1/monitoring/drift`).

### 2.2 Requerimientos No Funcionales (RNF)
- **RNF-01 Rendimiento:** Latencia de inferencia local `p95 < 15 ms` por solicitud y carga cacheada en memoria del modelo activo.
- **RNF-02 Trazabilidad:** Cada predicción genera un `request_id` único persistido en `mlops_registry/telemetry.db` junto con `run_id`, latencia y salida.
- **RNF-03 Mantenibilidad:** Separación estricta de responsabilidades (`domain`, `application`, `infrastructure`, `api`) e interfaces agnósticas (`ModelAdapter`) para intercambiar scikit-learn y PyTorch sin modificar los casos de uso.
- **RNF-04 Seguridad e Integridad:** Validación estricta de contratos (`ModelContract`) antes de inferir y verificación criptográfica SHA-256 de los artefactos serializados antes de cargarlos.

### 2.3 Justificación de la Inteligencia Artificial
Una regla determinista simple (por ejemplo, "alertar si Niño 3.4 > +1.0 °C") falla en el Perú porque confunde **El Niño Canónico** (2015–2016, con Niño 3.4 récord pero lluvias normales en Piura) con **El Niño Costero** (2017 y 2023, con calentamiento focalizado en Niño 1+2). Los modelos de IA permiten aprender relaciones no lineales multivariadas sobre trayectorias temporales de 12 meses que combinan `nino12`, `gradiente_costero`, anomalía previa estandarizada (`z_anomalia_in`), estacionalidad cíclica (`mes_sin`, `mes_cos`) y ubicación geográfica (`latitud`, `longitud`).

---

## 3. Diseño de la Arquitectura de la Solución

### 3.1 Decisión Arquitectónica: Monolito Modular por Capas + Medallion + MLOps Registry
Se optó por una **Arquitectura Monolítica Modular (Clean Architecture)** integrada con un flujo de datos **Medallion (Bronze → Silver → Gold)** frente a una arquitectura de microservicios distribuidos por las siguientes razones técnicas:
1. **Latencia determinista:** La inferencia en memoria sobre tensores compactos (`1×12×7`) alcanza `p95 = 1.43 ms` en modelo directo y `< 10 ms` vía HTTP, evitando latencias de serialización RPC/gRPC entre servicios de preprocesamiento, inferencia y BFS.
2. **Cohesión de contrato:** El escalador (`scaler.joblib`), las estadísticas de Z-score (`in_stats.parquet`) y los pesos (`modelo_clasificacion` / `modelo_regresion`) evolucionan atómicamente bajo un mismo `run_id`.
3. **Adecuación al equipo y operabilidad:** Para un equipo de 3–4 ingenieros en un entorno productivo simulado, un monolito modular con puertos e interfaces (`ModelAdapter`, `ArtifactRepository`) maximiza la mantenibilidad y permite extraer el servicio de entrenamiento o de inferencia a microservicios independientes en el futuro sin reescribir la lógica de dominio.

### 3.2 Diagrama de Arquitectura

```mermaid
flowchart LR
    subgraph Fuentes["Fuentes de Datos (Bronze)"]
        PISCO["PISCOp v3.0 Mensual CSV (1.38 GB)"]
        NOAA["Indices NOAA CPC Nino 1+2..3.4"]
    end

    subgraph Infra["Infraestructura & Wrappers"]
        Loader["ClimateDataLoader (Silver Parquet 1x1 deg)"]
        Wrapper["ModelAdapter (sklearn / PyTorch)"]
        Repo["ArtifactRepository (SHA-256 + SQLite)"]
    end

    subgraph App["Logica de Aplicacion (Ciega)"]
        FE["Feature Engineering A+B+C"]
        Train["Training Pipeline MLOps (D)"]
        Inf["Inference Service"]
        BFS["BFS Alert Propagation O(V+E)"]
        Mon["Monitoring Service (PSI)"]
    end

    subgraph Interfaz["Backend API & UI Streamlit"]
        API["FastAPI (REST + OpenAPI + Error Handler)"]
        UI["Streamlit Dashboard (src/ui/streamlit_app.py)"]
    end

    subgraph Lakehouse["Databricks Lakehouse (Cloud)"]
        DBX["PySpark Bronze/Silver/Gold + MLflow + DABs"]
    end

    PISCO --> Loader
    NOAA --> Loader
    Loader --> FE --> Train
    Train --> Wrapper
    Train --> Repo
    Repo --> Inf
    Inf --> BFS
    Repo --> Mon
    Inf --> API
    BFS --> API
    Mon --> API
    Train --> API
    API <--> UI
    PISCO -.-> DBX
    DBX -.-> API
```

---

## 4. Implementación de la Solución y Algoritmo BFS

### 4.1 Integración del Modelo de IA en el Sistema de Software
El sistema vive en el paquete `src/` bajo cuatro capas desacopladas:
- **`src/domain/`:** Define entidades inmutables (`@dataclass(frozen=True)`) como `GeoCell`, `ModelContract`, `PredictionResult`, `BfsPropagationResult`, `DriftReport` en `models.py`; la segmentación regional y grafo espacial en `geography.py`; y la política operativa anti-degeneración en `decision_policy.py`.
- **`src/infrastructure/`:** Aísla las dependencias externas. `torch_architectures.py` implementa `MLP`, `CNN1D`, `LSTM`, `GRU`, `CNN_LSTM` y `Transformer` corrigiendo el bug de `WINDOW_SIZE` fijo. `model_wrapper.py` unifica scikit-learn y PyTorch bajo `ModelAdapter`. `artifact_repository.py` gestiona el versionado atómico en `mlops_registry/` y la base de auditoría SQLite `telemetry.db`.
- **`src/application/`:** Implementa los casos de uso puros (`feature_engineering.py`, `training_pipeline.py`, `inference_service.py`, `monitoring_service.py`, `bfs_alert_propagation.py`).
- **`src/api/`:** Expone endpoints REST en `app.py` (`/health`, `/api/v1/metadata`, `/api/v1/runs`, `/api/v1/predict`, `/api/v1/predict/window`, `/api/v1/alerts/snapshot-bfs`, `/api/v1/monitoring/drift`, `/api/v1/mlops/retrain`, `/api/v1/databricks/status`).
- **`src/ui/` (Streamlit Desacoplado):** Frontend multipestaña en `streamlit_app.py` con tokens centralizados (`theme.py`), componentes reutilizables (`components.py`) y un wrapper HTTP agnóstico (`api_client.py`) que consume exclusivamente la API FastAPI.
- **`databricks/` (Lakehouse + MLflow + Asset Bundle):** Implementa la ingesta distribuida PySpark y tablas Delta Lake (`01_bronze_silver_spark.py`), entrenamiento con tracking nativo MLflow y tabla Delta de alertas BFS (`02_gold_mlflow_train_bfs.py`), orquestación declarativa (`databricks.yml`), manifiesto para Databricks Apps (`app.yaml`) y conector remoto opcional (`src/infrastructure/databricks_connector.py`).

### 4.2 Algoritmo BFS para Propagación Territorial de Alertas
Se modeló la grilla climática del Perú como un grafo no dirigido $G = (V, E)$, donde cada vértice $v \in V$ es una celda geográfica de 1°×1° (`204` celdas totales) y existe una arista $(u, v) \in E$ si $u$ y $v$ son celdas vecinas (vecindad de Moore 8-conexa, distancia $\le \sqrt{2} + 0.05$ grados).

Cuando el modelo de IA detecta una o más celdas foco en `ALERTA_ROJA` (Nivel 0), la función `propagar_alerta_bfs` (implementada con `collections.deque`) ejecuta una **Búsqueda en Anchura (BFS)** hasta `profundidad_maxima` saltos:
1. Encola todas las celdas foco en nivel 0 y las marca en `visitados`.
2. Extrae nodos FIFO por niveles estrictos ($k = 0, 1, 2, \dots$), garantizando el camino más corto en saltos desde el foco (`ruta_desde_foco`).
3. Calcula el riesgo propagado atenuado $\text{riesgo}(v) = \max(p_{\text{local}}(v), p_{\text{foco}} \cdot \alpha^{k})$ con $\alpha = 0.72$.
4. Construye el árbol jerárquico de expansión (`Nacional → Macroregión → Árbol BFS`) para priorizar evacuación y monitoreo hidrológico en cuencas colindantes.
5. **Complejidad:** $O(|V| + |E|)$ tanto en tiempo como en espacio, ejecutándose en menos de $2\text{ ms}$ para todo el Perú.

**Caso real verificado (Febrero 2023 – antesala del Ciclón Yaku y El Niño Costero 2023):**
Al consultar `POST /api/v1/alerts/snapshot-bfs` con `fecha_observada = "2023-02-01"`, `region = "costa_norte"` y `profundidad_bfs = 3`:
- De 27 celdas evaluadas en Costa Norte, el modelo emitió **21 alertas rojas** (`nivel 0`) y **6 alertas de vigilancia**.
- La propagación BFS alcanzó **67 celdas en total** distribuidas por niveles: **Nivel 0: 21 celdas**, **Nivel 1: 18 celdas**, **Nivel 2: 13 celdas**, **Nivel 3: 15 celdas**.

---

## 5. Flujo MLOps: Versionado, Automatización y Monitoreo

1. **Automatización (`run_pipeline.py` y `POST /api/v1/mlops/retrain`):** Ejecuta de principio a fin la ingesta Silver, ingeniería Gold sin fuga temporal, entrenamiento de 11 clasificadores y 5 regresores, selección en validación, evaluación única en test, verificación de 5 aserciones de contrato (`checks`) y promoción automática del campeón.
2. **Versionado e Integridad:** Cada ejecución genera una carpeta inmutable `mlops_registry/runs/<run_id>/` (ejemplo activo: `20261216_032327_b8bbda4e`) que contiene modelo, escalador, estadísticas Z-score, `contrato.json`, `evidencia.json`, `referencia_psi.json` y un `manifest.json` con hashes **SHA-256** verificados antes de cada carga en memoria. El puntero `active_run.json` y la tabla `mlops_runs` en SQLite registran el historial de versiones (Costa Norte y comparativo Nacional).
3. **Monitoreo (PSI + Telemetría):** `MonitoringService` evalúa la deriva poblacional mediante el **Population Stability Index (PSI)** respecto a los deciles congelados de entrenamiento (1981–2007). En el periodo productivo 2017–2025 (`n = 2,916` observaciones de Costa Norte), `nino12` obtuvo `PSI = 0.0394` (`ESTABLE`), `z_anomalia_in` obtuvo `PSI = 0.0823` (`ESTABLE`) y `gradiente_costero` obtuvo `PSI = 0.1503` (`DERIVA_MODERADA`), reflejando la intensificación de eventos costeros recientes sin superar el umbral crítico de reentrenamiento (`0.50`).

---

## 6. Evaluación del Desempeño del Sistema

### 6.1 Impacto Comparativo de las Mejoras A + B + C + D (Resultados Verificados)

| Dimensión / Métrica | Línea Base Original (`Clase3_El_Nino_Peru_Result.ipynb`) | Comparativo Nacional (con B+C+D, `run e9ee05b3`) | Sistema Mejorado Costa Norte (A+B+C+D + `gradiente_costero`, `run b8bbda4e`) |
|---|---|---|---|
| **Ámbito / Objetivo** | Todo el Perú (204 celdas), anomalía mm, 12 meses | Todo el Perú, Z-score, dic–abr | **Costa Norte (27 celdas), Z-score, dic–abr** |
| **Correlación física (`anomalia`, `nino12_lag1`)** | ~0.00 en ~185 celdas (señal diluida) | Mixta por regiones | **+0.4288** (`+0.4770` contemporánea) |
| **Clasificación Campeón (Test)** | `DecisionTree` (umbral 0.02) | `SVM` (umbral 0.14) | **`SVM` (umbral 0.05) / `LogisticRegression` (top AP)** |
| **AP en Test (vs Azar)** | `0.1198` (azar ~0.111) | `0.1492` (azar 0.120) | **SVM: `0.2913` \| LogReg: `0.3838`** (azar ~0.139) |
| **ROC-AUC en Test** | `0.5205` (casi azar) | `0.5753` | **SVM: `0.6989` \| LogReg: `0.7788`** |
| **Tasa de alertas en Test** | **100.0% (degenerado)** | `8.59%` | **SVM: `53.17%` (Recall `73.4%`) \| LogReg: `37.37%` (Recall `74.0%`)** |
| **Regresión Campeón (Test)** | `CNN1D` (RMSE 62.35 mm vs Clim 62.09 mm) | `Ridge` | **`GRU`** |
| **Skill Regresión vs Climatología** | **`-0.0042` (peor que climatología)** | `+0.0113` (`+1.1%`) | **`+0.0823` (`+8.23%`, corr = `+0.3944`)** |
| **Latencia local p95** | `0.32 ms` | `1.37 ms` | **`1.43 ms` (API HTTP p95: `8.81 ms`)** |

### 6.2 Comparativa Detallada de Modelos en Costa Norte (`run 20261216_032327_b8bbda4e`)

#### Clasificación (11 arquitecturas ML y Deep Learning)
| Modelo | AP Val | AP Test | ROC-AUC Test | F1 Test | Recall Test | Umbral | % Alertas Test |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LogisticRegression** | 0.099 | **0.384** | **0.779** | **0.401** | 0.740 | 0.07 | 37.4% |
| **RandomForest** | 0.081 | 0.341 | 0.718 | 0.327 | **0.858** | 0.20 | 59.0% |
| **HistGradientBoosting** | 0.082 | 0.324 | 0.709 | 0.325 | 0.716 | 0.03 | 47.4% |
| **GRU** | 0.090 | 0.292 | 0.762 | 0.359 | 0.787 | 0.05 | 47.1% |
| **SVM (Campeón por costo J val=260,250)** | 0.091 | 0.291 | 0.699 | 0.304 | 0.734 | 0.05 | 53.2% |
| **MLP** | 0.109 | 0.287 | 0.732 | 0.332 | 0.746 | 0.05 | 48.5% |
| **LSTM** | 0.100 | 0.259 | 0.731 | 0.353 | 0.817 | 0.04 | 50.5% |
| **CNN_LSTM** | 0.097 | 0.236 | 0.703 | 0.355 | 0.621 | 0.06 | 34.8% |
| **CNN1D** | 0.096 | 0.168 | 0.568 | 0.272 | 0.408 | 0.10 | 27.8% |
| **Transformer** | 0.084 | 0.164 | 0.587 | 0.251 | 0.396 | 0.08 | 30.0% |
| **DecisionTree** | 0.110 | 0.152 | 0.459 | 0.079 | 0.083 | 0.11 | 15.4% |

#### Regresión de Anomalía Estandarizada (Z-score)
| Modelo | RMSE Val | RMSE Test | MAE Test | Correlación Test | Skill vs Climatología |
|---|---:|---:|---:|---:|---:|
| **GRU (Campeón)** | **0.722** | **0.866** | **0.621** | **+0.394** | **+8.23%** |
| **Ridge** | 0.743 | 0.868 | 0.629 | +0.379 | +8.02% |
| **HistGradientBoostingRegressor** | 0.861 | 0.907 | 0.628 | +0.281 | +3.91% |
| **RandomForestRegressor** | 0.844 | 0.946 | 0.649 | +0.192 | -0.24% |
| **CNN1D** | 0.723 | 0.966 | 0.669 | +0.021 | -2.41% |

### 6.3 Verificación Funcional y Pruebas Automatizadas
La suite `python -m unittest discover -s tests -v` ejecutó **9 pruebas unitarias y de integración** (`TestGeographyAndBfs`, `TestDecisionPolicyAndPsi`, `TestDataAndApiIntegration`) aprobando **9/9 en 1.945 s** sin advertencias, verificando BFS, no-fuga temporal, PSI y todos los endpoints REST de FastAPI. Adicionalmente, la prueba de humo en vivo con `uvicorn` confirmó respuestas HTTP 200 OK y verificación de integridad SHA-256 en producción simulada.

### 6.4 Evidencia de Despliegue Real en Databricks Cloud (Serverless + Unity Catalog + MLflow)
El sistema fue desplegado y ejecutado exitosamente en Databricks (`https://dbc-aa96b0f4-0b58.cloud.databricks.com`, perfil OAuth2 `el-nino-peru-dev`) mediante `databricks bundle deploy -t dev` y `databricks bundle run el_nino_medallion_mlops_job -t dev`:
- **Ejecución del Job Serverless (`STANDARD`):** Job ID `1047394018549341`, Run ID `766255054300114`, estado **`TERMINATED SUCCESS`** (`bronze_silver_etl` → `gold_mlflow_train_bfs`).
- **Tablas Delta Lake en Unity Catalog (`workspace.el_nino_peru`):**
  - `workspace.el_nino_peru.bronze_el_nino_peru`: `110,160` registros.
  - `workspace.el_nino_peru.silver_el_nino_peru`: `110,160` registros enriquecidos por macroregión y gradiente costero.
  - `workspace.el_nino_peru.gold_alertas_bfs`: `64` nodos propagados por niveles BFS (`nivel 0`: 8 celdas, `nivel 1`: 15, `nivel 2`: 22, `nivel 3`: 19).
- **Experimento MLflow (`/Shared/el_nino_peru_mlops`, ID `1669761435886235`, Run `fa1c78d37b5e4ca4b22d13eec25b896f`):**
  - `ap_test = 0.2902`, `roc_auc_test = 0.6948`, `recall_test = 0.7396`, `precision_test = 0.1888`, `f1_test = 0.3008`, `reg_skill_test = +0.0802` (`+8.02%`), con modelos serializados `clasificador_svm` y `regresor_ridge`.

---

## 7. Análisis de Calidad: Rendimiento, Escalabilidad, Mantenibilidad y Trazabilidad

- **Rendimiento:** La preagregación Silver a Parquet redujo la lectura inicial de `15.82 s` (1.38 GB CSV) a `< 0.10 s`. El caché en memoria del artefacto activo permite inferencias individuales con `p95 = 1.43 ms` (local) y `8.81 ms` (vía HTTP incluyendo logging SQLite).
- **Escalabilidad:** Actualmente el sistema escala verticalmente con facilidad para grillas de 1° (`204` celdas) o 0.5° (~800 celdas). Al usar `ModelAdapter`, puede escalarse horizontalmente replicando contenedores *stateless* de FastAPI detrás de un balanceador si las tablas `telemetry.db` migran de SQLite a PostgreSQL y `mlops_registry/` se aloja en almacenamiento de objetos (S3/MinIO).
- **Mantenibilidad:** La separación estricta en capas (SOC), la tokenización CSS sin valores mágicos y el patrón *Early Return* permiten reemplazar cualquier algoritmo (ej. incorporar XGBoost o LightGBM) creando un nuevo `ModelAdapter` sin alterar la API ni el frontend.
- **Trazabilidad:** Completa de extremo a extremo: cada predicción queda vinculada a un `request_id`, un `run_id`, el código fuente de `contrato.json`, el `manifest.json` SHA-256 y las particiones cronológicas exactas en `evidencia.json`.

---

## 8. Fallas Potenciales y Limitaciones en Producción

1. **Cambio de régimen climático (Concept Drift / El Niño Canónico vs Costero):** El periodo de validación 2008–2016 estuvo dominado por El Niño Canónico 2015–2016, mientras que 2017–2025 presentó eventos costeros intensos. Esto explica que `LogisticRegression` lograra `AP_test = 0.384` pero no fuese elegida sobre `SVM` en validación (`AP_val = 0.091` vs `0.099`).
2. **Latencia de publicación de datos satelitales:** PISCOp v3.0 es un producto mensual consolidado; en operación diaria en tiempo real existiría un desfase de días o semanas antes del cierre del mes `t`.
3. **Resolución espacial gruesa (1°×1° ≈ 111 km):** Útil para alertas macroregionales, pero insuficiente para capturar tormentas convectivas locales o activación puntual de quebradas sin downscaling topográfico.
4. **Calibración probabilística en `SVM` (`Platt scaling`) y submuestreo:** Con series históricas cortas (27 celdas × 5 meses/año), las probabilidades crudas pueden concentrarse en rangos bajos (`0.05–0.20`), requiriendo recalibración isotónica periódica.

---

## 9. Propuestas de Mejora Técnica y Arquitectónica (Sustentadas en Literatura)

1. **Validación Cruzada Temporal Expansiva (*Rolling/Expanding Window CV*):** Para mitigar la sensibilidad a un único bloque de validación (2008–2016), implementar validación deslizante multi-década antes de congelar el campeón, evitando la "deuda técnica oculta" por selección inestable de modelos (Sculley et al., *Hidden Technical Debt in Machine Learning Systems*).
2. **Calibración Probabilística e Índice Oficial ICEN / Caudales:** Sustituir `SVC(probability=True)` por `CalibratedClassifierCV(method='isotonic')` y fusionar índices oficiales de ENFEN (ICEN) y pronósticos subestacionales de modelos climáticos globales (CFSv2/NMME).
3. **Orquestación de Reentrenamiento Continuo (CT) y Despliegue Canary:** Automatizar el reentrenamiento cuando el monitor PSI supere `0.25` en variables no estacionales o caiga el *rolling skill*, migrando el registro SQLite hacia MLflow/PostgreSQL con despliegue *Blue-Green* o *Canary* (Paleyes et al., *Challenges in Deploying Machine Learning*).
4. **Enriquecimiento del Grafo BFS con Pesos Hidrológicos:** Extender las aristas del grafo `G = (V, E)` con dirección de flujo de cuencas hidrográficas (pendiente topográfica) para convertir el BFS no ponderado en una propagación dirigida por cuenca vertiente del Pacífico.

---

## 10. Relación con Aplicaciones Reales en Contextos Productivos

La arquitectura implementada refleja directamente sistemas reales de alerta temprana y analítica geoespacial en producción:
- **Gestión del Riesgo de Desastres (SENAMHI / COEN / INDECI):** Pronóstico probabilístico mensual por grilla con propagación territorial BFS hacia provincias y distritos colindantes para pre-posicionar maquinaria y ayuda humanitaria.
- **Sector Hidroenergético y Agrícola:** Estimación de `z_anomalia_predicho` (regresión GRU/Ridge) para planificación de embalses (Poechos, Gallito Ciego) y campañas agrícolas en la costa norte.
- **Seguros Paramétricos Climáticos:** Uso de contratos inmutables auditables mediante hashes SHA-256 (`manifest.json`) y trazabilidad en base de datos para activar indemnizaciones automáticas ante lluvias extremas verificables.

---

## 11. Conclusiones

1. **Calidad científica y de software van de la mano:** Aplicar las mejoras A+B+C+D y la variable física `gradiente_costero` transformó un modelo inoperante (`AP=0.12`, alerta 100% degenerada, skill negativo) en un sistema con capacidad predictiva verificable en Costa Norte (`AUC` hasta `0.779`, `AP` hasta `0.384`, skill de regresión `+8.23%`).
2. **Importancia de la trazabilidad:** Sin particiones disjuntas, contratos de inferencia (`contrato.json`), hashes SHA-256 y bitácoras SQLite (`request_id` ↔ `run_id`), es imposible auditar por qué un sistema emitió o omitió una alerta crítica ante un desastre natural.
3. **Importancia de la automatización y el monitoreo:** Un flujo MLOps automatizado (`run_pipeline.py`) combinado con monitoreo continuo de deriva (`PSI`) y latencia (`p95`) convierte un experimento estático de notebook en un servicio sostenible capaz de detectar cambios de régimen climático (como la transición hacia El Niño Costero) antes de que degraden las decisiones operativas.
4. **Valor de algoritmos clásicos dentro de sistemas de IA:** Integrar **BFS** sobre el grafo espacial de celdas demuestra que los algoritmos fundamentales de estructuras de datos potencian la salida de modelos predictivos de IA, traduciendo probabilidades aisladas en planes accionables de propagación territorial.

---

## Referencias Bibliográficas y Fuentes del Curso

- Figueroa, J. (2026). *Materiales de Clase 3: Ingeniería de Sistemas Inteligentes (M00–M12, E01–E08)*. Universidad Continental.
- Diagnóstico interno del equipo (2026). *Diagnóstico de resultados — Clase 3 El Niño Perú*.
- Sculley, D. et al. (2015). *Hidden Technical Debt in Machine Learning Systems*. NeurIPS.
- Paleyes, A., Urma, R.-G., & Lawrence, N. D. (2022). *Challenges in Deploying Machine Learning: A Survey of Case Studies*. ACM Computing Surveys.
- Martin, R. C. (2017). *Clean Architecture: A Craftsman's Guide to Software Structure and Design*. Prentice Hall.
- Huerta, A., Aybar, C., & Lavado-Casimiro, W. (SENAMHI). *PISCOp v3.0: Peruvian Interpolated data of the SENAMHI's Climatological and Hydrological Observation — Precipitation*. Figshare DOI: `10.6084/m9.figshare.32411886`.
- NOAA Climate Prediction Center (CPC). *ERSSTv5 Monthly Niño 1+2, 3, 4, 3.4 Indices (1991–2020 base)*.
