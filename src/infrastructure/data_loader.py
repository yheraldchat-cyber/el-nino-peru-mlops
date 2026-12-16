from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.domain.geography import clasificar_region

COLUMNAS_FUENTE = [
    "fecha",
    "latitud",
    "longitud",
    "precipitacion_mm",
    "anomalia_precipitacion_mm",
    "nino12",
    "nino3",
    "nino4",
    "nino34",
]
INDICES_NINO = ["nino12", "nino3", "nino4", "nino34"]


class ClimateDataLoader:
    """Wrapper agnóstico de lectura y agregación espacial a capa Silver (1°x1°)."""

    def __init__(
        self,
        raw_csv_path: Path = Path("dataset_el_nino_peru_mensual.csv"),
        parquet_cache_path: Path = Path("data/processed/piscop_1deg_base.parquet"),
        grados: float = 1.0,
    ) -> None:
        self.raw_csv_path = raw_csv_path
        self.parquet_cache_path = parquet_cache_path
        self.grados = grados

    def load_silver_grid(self, force_rebuild: bool = False) -> pd.DataFrame:
        """Carga la grilla agregada desde caché Parquet o reconstruye desde el CSV maestro."""
        if self.parquet_cache_path.exists() and not force_rebuild:
            df = pd.read_parquet(self.parquet_cache_path)
            return self._enrich_base(df)

        if not self.raw_csv_path.exists():
            raise FileNotFoundError(
                f"No se encontró ni la caché {self.parquet_cache_path} ni el CSV {self.raw_csv_path}"
            )

        df = self._aggregate_from_raw_csv()
        self.parquet_cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(self.parquet_cache_path, index=False)
        return self._enrich_base(df)

    def _aggregate_from_raw_csv(self) -> pd.DataFrame:
        tipos = {c: "float32" for c in COLUMNAS_FUENTE if c != "fecha"}
        sumas, indices = [], []
        for chunk in pd.read_csv(
            self.raw_csv_path,
            usecols=COLUMNAS_FUENTE,
            dtype=tipos,
            parse_dates=["fecha"],
            chunksize=2_000_000,
        ):
            chunk["lat_c"] = (np.floor(chunk["latitud"] / self.grados) * self.grados + self.grados / 2).round(3)
            chunk["lon_c"] = (np.floor(chunk["longitud"] / self.grados) * self.grados + self.grados / 2).round(3)
            sumas.append(
                chunk.groupby(["lat_c", "lon_c", "fecha"]).agg(
                    p=("precipitacion_mm", "sum"),
                    a=("anomalia_precipitacion_mm", "sum"),
                    n=("precipitacion_mm", "size"),
                )
            )
            indices.append(chunk[["fecha"] + INDICES_NINO].drop_duplicates("fecha"))

        g = pd.concat(sumas).groupby(level=[0, 1, 2]).sum().reset_index()
        g["precipitacion_mm"] = g["p"] / g["n"]
        g["anomalia_precipitacion_mm"] = g["a"] / g["n"]
        nino = pd.concat(indices).drop_duplicates("fecha")
        df = g.merge(nino, on="fecha", how="left").rename(
            columns={"lat_c": "latitud", "lon_c": "longitud", "n": "n_subceldas"}
        )

        meses_totales = df["fecha"].nunique()
        cobertura = df.groupby(["latitud", "longitud"]).agg(
            meses=("fecha", "nunique"),
            subceldas=("n_subceldas", "median"),
        )
        validas = cobertura[
            (cobertura["meses"] == meses_totales)
            & (cobertura["subceldas"] >= 0.25 * cobertura["subceldas"].max())
        ].index
        df = df.set_index(["latitud", "longitud"]).loc[validas].reset_index()
        df = df.dropna(subset=INDICES_NINO).copy()
        df["celda"] = df.groupby(["latitud", "longitud"]).ngroup()
        return df[
            [
                "celda",
                "fecha",
                "latitud",
                "longitud",
                "n_subceldas",
                "precipitacion_mm",
                "anomalia_precipitacion_mm",
            ]
            + INDICES_NINO
        ]

    @staticmethod
    def _enrich_base(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["fecha"] = pd.to_datetime(out["fecha"])
        if "region" not in out.columns:
            out["region"] = [clasificar_region(la, lo) for la, lo in zip(out["latitud"], out["longitud"])]
        out["mes"] = out["fecha"].dt.month.astype("int8")
        out["mes_sin"] = np.sin(2.0 * np.pi * out["mes"] / 12.0).astype("float32")
        out["mes_cos"] = np.cos(2.0 * np.pi * out["mes"] / 12.0).astype("float32")
        out["gradiente_costero"] = (out["nino12"] - out["nino34"]).astype("float32")
        return out.sort_values(["celda", "fecha"]).reset_index(drop=True)
