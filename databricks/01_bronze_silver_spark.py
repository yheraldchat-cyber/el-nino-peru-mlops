# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Ingesta Bronze y Agregación Silver (PySpark + Delta Lake)
# MAGIC Proyecto: Sistema Inteligente de Alerta Temprana El Niño – Perú.
# MAGIC Convierte el dataset maestro PISCOp v3.0 + NOAA CPC en tablas Delta Lake (`bronze_el_nino_peru` y `silver_el_nino_peru`).

# COMMAND ----------

dbutils.widgets.text("catalog_name", "workspace", "Catálogo Unity Catalog")
dbutils.widgets.text("schema_name", "el_nino_peru", "Esquema Delta Lake")
dbutils.widgets.text("raw_csv_path", "/Volumes/workspace/el_nino_peru/raw/dataset_el_nino_peru_mensual.csv", "Ruta CSV Bronze")
dbutils.widgets.text("grados", "1.0", "Agregación espacial en grados")

CATALOG = dbutils.widgets.get("catalog_name")
SCHEMA = dbutils.widgets.get("schema_name")
RAW_CSV = dbutils.widgets.get("raw_csv_path")
GRADOS = float(dbutils.widgets.get("grados"))

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

df_raw = (
    spark.read.option("header", True)
    .option("inferSchema", True)
    .csv(RAW_CSV)
    .withColumn("fecha", F.to_date("fecha"))
)

bronze_table = f"{CATALOG}.{SCHEMA}.bronze_el_nino_peru"
df_raw.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(bronze_table)
print(f"Bronze escrita en {bronze_table}: {df_raw.count()} filas")

# COMMAND ----------

# Agregación espacial a celdas de 1°x1° en PySpark
df_grid = (
    df_raw.withColumn("latitud_c", F.round(F.floor(F.col("latitud") / GRADOS) * GRADOS + GRADOS / 2.0, 3))
    .withColumn("longitud_c", F.round(F.floor(F.col("longitud") / GRADOS) * GRADOS + GRADOS / 2.0, 3))
    .groupBy("latitud_c", "longitud_c", "fecha")
    .agg(
        F.avg("precipitacion_mm").alias("precipitacion_mm"),
        F.avg("anomalia_precipitacion_mm").alias("anomalia_precipitacion_mm"),
        F.count("*").alias("n_subceldas"),
        F.first("nino12").alias("nino12"),
        F.first("nino3").alias("nino3"),
        F.first("nino4").alias("nino4"),
        F.first("nino34").alias("nino34"),
    )
    .withColumnRenamed("latitud_c", "latitud")
    .withColumnRenamed("longitud_c", "longitud")
)

# Filtrar celdas con serie mensual completa y cobertura >= 25% del máximo de subceldas
total_meses = df_grid.select("fecha").distinct().count()
cob = df_grid.groupBy("latitud", "longitud").agg(
    F.countDistinct("fecha").alias("meses"),
    F.percentile_approx("n_subceldas", 0.5).alias("med_subceldas"),
)
max_sub = cob.agg(F.max("med_subceldas")).collect()[0][0]
validas = cob.filter((F.col("meses") == total_meses) & (F.col("med_subceldas") >= 0.25 * max_sub)).select("latitud", "longitud")

w_cell = Window.orderBy("latitud", "longitud")
cell_ids = validas.withColumn("celda", F.dense_rank().over(w_cell) - 1)

df_silver = (
    df_grid.join(cell_ids, on=["latitud", "longitud"], how="inner")
    .dropna(subset=["nino12", "nino3", "nino4", "nino34"])
    .withColumn(
        "region",
        F.when((F.col("latitud") >= -8.5) & (F.col("longitud") <= -78.5), "costa_norte")
        .when(
            ((F.col("latitud") < -8.5) & (F.col("longitud") <= -76.5) & (F.col("latitud") >= -14.5))
            | ((F.col("latitud") < -14.5) & (F.col("longitud") <= -71.5) & ((F.col("latitud") + 0.8 * F.col("longitud")) < -71.0)),
            "resto_costa",
        )
        .when((F.col("longitud") >= -75.5) & (F.col("latitud") >= -13.5), "selva")
        .otherwise("sierra"),
    )
    .withColumn("mes", F.month("fecha"))
    .withColumn("mes_sin", F.sin(2.0 * F.lit(3.141592653589793) * F.col("mes") / 12.0))
    .withColumn("mes_cos", F.cos(2.0 * F.lit(3.141592653589793) * F.col("mes") / 12.0))
    .withColumn("gradiente_costero", F.col("nino12") - F.col("nino34"))
)

silver_table = f"{CATALOG}.{SCHEMA}.silver_el_nino_peru"
df_silver.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(silver_table)
print(f"Silver escrita en {silver_table}: {df_silver.count()} filas")
