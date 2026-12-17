from __future__ import annotations

import unittest

import numpy as np
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.application.bfs_alert_propagation import propagar_alerta_bfs
from src.application.feature_engineering import TEMPORADA_LLUVIAS, preparar_dataset_entrenamiento
from src.application.monitoring_service import calcular_psi, clasificar_estado_psi
from src.domain.decision_policy import clasificar_nivel_alerta, seleccionar_umbral_operativo
from src.domain.geography import clasificar_region, construir_grafo_espacial
from src.domain.models import GeoCell
from src.infrastructure.data_loader import ClimateDataLoader


class TestGeographyAndBfs(unittest.TestCase):
    def setUp(self) -> None:
        # Grilla 3x3 sintética de Costa Norte
        self.celdas = [
            GeoCell(celda=0, latitud=-4.5, longitud=-81.5, region="costa_norte"),
            GeoCell(celda=1, latitud=-4.5, longitud=-80.5, region="costa_norte"),
            GeoCell(celda=2, latitud=-4.5, longitud=-79.5, region="costa_norte"),
            GeoCell(celda=3, latitud=-5.5, longitud=-81.5, region="costa_norte"),
            GeoCell(celda=4, latitud=-5.5, longitud=-80.5, region="costa_norte"),
            GeoCell(celda=5, latitud=-5.5, longitud=-79.5, region="costa_norte"),
            GeoCell(celda=6, latitud=-6.5, longitud=-81.5, region="costa_norte"),
            GeoCell(celda=7, latitud=-6.5, longitud=-80.5, region="costa_norte"),
            GeoCell(celda=8, latitud=-6.5, longitud=-79.5, region="costa_norte"),
        ]

    def test_clasificacion_regional(self) -> None:
        self.assertEqual(clasificar_region(-5.5, -80.5), "costa_norte")
        self.assertEqual(clasificar_region(-12.5, -77.5), "resto_costa")
        self.assertEqual(clasificar_region(-5.5, -73.5), "selva")
        self.assertEqual(clasificar_region(-14.5, -71.5), "sierra")

    def test_grafo_simetrico(self) -> None:
        grafo = construir_grafo_espacial(self.celdas, incluir_diagonales=False)
        self.assertEqual(set(grafo[4]), {1, 3, 5, 7})
        for u, vecinos in grafo.items():
            for v in vecinos:
                self.assertIn(u, grafo[v])

    def test_bfs_niveles_y_atenuacion(self) -> None:
        res = propagar_alerta_bfs(
            celdas=self.celdas,
            celdas_foco=[0],
            probabilidades_por_celda={0: 0.90},
            profundidad_maxima=2,
            factor_atenuacion=0.5,
            incluir_diagonales=False,
        )
        self.assertEqual(res.nodos_por_nivel, {0: 1, 1: 2, 2: 3})
        self.assertEqual(res.total_nodos_alcanzados, 6)
        nivel_por_celda = {n.celda: n for n in res.nodos}
        self.assertEqual(nivel_por_celda[0].nivel_bfs, 0)
        self.assertAlmostEqual(nivel_por_celda[0].riesgo_propagado, 0.90)
        self.assertEqual(nivel_por_celda[1].nivel_bfs, 1)
        self.assertAlmostEqual(nivel_por_celda[1].riesgo_propagado, 0.45)
        self.assertEqual(nivel_por_celda[4].nivel_bfs, 2)
        self.assertAlmostEqual(nivel_por_celda[4].riesgo_propagado, 0.225)
        self.assertEqual(nivel_por_celda[4].ruta_desde_foco, (0, 1, 4))

    def test_bfs_error_foco_invalido(self) -> None:
        with self.assertRaises(ValueError):
            propagar_alerta_bfs(self.celdas, celdas_foco=[999])


class TestDecisionPolicyAndPsi(unittest.TestCase):
    def test_umbral_no_degenerado(self) -> None:
        rng = np.random.default_rng(42)
        y_val = (rng.random(500) < 0.12).astype(int)
        p_val = np.clip(0.08 + 0.35 * y_val + rng.normal(0, 0.1, 500), 0.01, 0.99)
        opt = seleccionar_umbral_operativo(y_val, p_val)
        self.assertLessEqual(opt["tasa_alertas"], 0.60)
        self.assertGreater(opt["recall"], 0.0)

    def test_niveles_alerta(self) -> None:
        self.assertEqual(clasificar_nivel_alerta(0.25, 0.15, 0.09), "ALERTA_ROJA")
        self.assertEqual(clasificar_nivel_alerta(0.11, 0.15, 0.09), "VIGILANCIA")
        self.assertEqual(clasificar_nivel_alerta(0.04, 0.15, 0.09), "NORMAL")

    def test_psi_deriva(self) -> None:
        rng = np.random.default_rng(42)
        ref = rng.normal(0, 1, 2000)
        internos = list(np.quantile(ref, np.linspace(0, 1, 11))[1:-1])
        bordes = np.r_[-np.inf, internos, np.inf]
        frec_ref = list(np.histogram(ref, bordes)[0] / len(ref))

        psi_estable = calcular_psi(internos, frec_ref, rng.normal(0, 1, 2000))
        psi_deriva = calcular_psi(internos, frec_ref, rng.normal(2.5, 1, 2000))
        self.assertEqual(clasificar_estado_psi(psi_estable), "ESTABLE")
        self.assertEqual(clasificar_estado_psi(psi_deriva), "DERIVA_ALTA")


class TestDataAndApiIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_app()
        cls.client = TestClient(cls.app)

    def test_feature_engineering_no_leakage(self) -> None:
        df_base = ClimateDataLoader().load_silver_grid()
        prep = preparar_dataset_entrenamiento(df_base, region_objetivo="costa_norte")
        self.assertLess(prep.meta_train["fecha_objetivo"].max(), prep.meta_val["fecha_objetivo"].min())
        self.assertLess(prep.meta_val["fecha_objetivo"].max(), prep.meta_test["fecha_objetivo"].min())
        self.assertTrue(set(prep.meta_test["fecha_objetivo"].dt.month.unique()).issubset(set(TEMPORADA_LLUVIAS)))
        self.assertTrue(np.isfinite(prep.X_train).all())
        self.assertTrue(np.isfinite(prep.X_test).all())

    def test_api_endpoints_end_to_end(self) -> None:
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn("Sistema de Alerta Temprana", r_home.text)

        r_health = self.client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        health = r_health.json()
        self.assertEqual(health["status"], "OK")
        self.assertTrue(health["integridad_sha256_ok"])

        r_meta = self.client.get("/api/v1/metadata")
        self.assertEqual(r_meta.status_code, 200)
        meta = r_meta.json()
        self.assertEqual(len(meta["celdas"]), 204)
        celda_norte = next(c["celda"] for c in meta["celdas"] if c["region"] == "costa_norte")

        r_runs = self.client.get("/api/v1/runs")
        self.assertEqual(r_runs.status_code, 200)
        self.assertGreaterEqual(len(r_runs.json()["runs"]), 1)

        r_pred = self.client.post(
            "/api/v1/predict",
            json={"celda": celda_norte, "fecha_observada": "2023-02-01"},
        )
        self.assertEqual(r_pred.status_code, 200)
        pred = r_pred.json()
        self.assertIn(pred["nivel_alerta"], {"NORMAL", "VIGILANCIA", "ALERTA_ROJA"})
        self.assertGreaterEqual(pred["probabilidad_extremo"], 0.0)
        self.assertLessEqual(pred["probabilidad_extremo"], 1.0)

        r_bad = self.client.post(
            "/api/v1/predict/window",
            json={"ventana": [[0.0, 1.0]]},
        )
        self.assertEqual(r_bad.status_code, 400)

        r_bfs = self.client.post(
            "/api/v1/alerts/snapshot-bfs",
            json={"fecha_observada": "2023-02-01", "region": "costa_norte", "profundidad_bfs": 3},
        )
        self.assertEqual(r_bfs.status_code, 200)
        bfs_data = r_bfs.json()
        self.assertGreater(bfs_data["propagacion_bfs"]["total_nodos_alcanzados"], 1)

        r_drift = self.client.get("/api/v1/monitoring/drift?anio_inicio=2017&anio_fin=2025")
        self.assertEqual(r_drift.status_code, 200)
        self.assertGreater(len(r_drift.json()["variables"]), 0)

        r_dbx = self.client.get("/api/v1/databricks/status")
        self.assertEqual(r_dbx.status_code, 200)
        self.assertIn("lakehouse_layers", r_dbx.json())

    def test_manifest_cross_platform_eol_and_tamper(self) -> None:
        import tempfile
        from pathlib import Path
        from src.infrastructure.artifact_repository import ArtifactRepository

        with tempfile.TemporaryDirectory() as tmp:
            repo = ArtifactRepository(base_dir=Path(tmp))
            run_dir = repo.create_run_dir("test_run")
            (run_dir / "contrato.json").write_bytes(b'{"a": 1}\r\n')
            (run_dir / "weights.pt").write_bytes(b"\x00\x01\r\n\x02")
            repo.write_manifest_sha256(run_dir)
            self.assertTrue(repo.verify_manifest_sha256("test_run"))
            # Simular checkout en Linux (CRLF -> LF en texto, binario intacto)
            (run_dir / "contrato.json").write_bytes(b'{"a": 1}\n')
            self.assertTrue(repo.verify_manifest_sha256("test_run"))
            # Alteración real de contenido sí debe fallar
            (run_dir / "contrato.json").write_bytes(b'{"a": 2}\n')
            self.assertFalse(repo.verify_manifest_sha256("test_run"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
