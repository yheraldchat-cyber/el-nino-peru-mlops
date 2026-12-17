from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from src.domain.models import ModelContract


class ArtifactRepository:
    """Repositorio versionado de artefactos MLOps, manifiestos SHA-256 y telemetría SQLite."""

    def __init__(self, base_dir: Path = Path("mlops_registry")) -> None:
        self.base_dir = base_dir
        self.runs_dir = base_dir / "runs"
        self.active_pointer = base_dir / "active_run.json"
        self.db_path = base_dir / "telemetry.db"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_logs (
                    request_id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    celda INTEGER NOT NULL,
                    region TEXT NOT NULL,
                    fecha_objetivo TEXT NOT NULL,
                    probabilidad REAL NOT NULL,
                    nivel_alerta TEXT NOT NULL,
                    z_anomalia REAL NOT NULL,
                    latencia_ms REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS mlops_runs (
                    run_id TEXT PRIMARY KEY,
                    created_utc TEXT NOT NULL,
                    region_objetivo TEXT NOT NULL,
                    modelo_clasificacion TEXT NOT NULL,
                    ap_test REAL NOT NULL,
                    roc_auc_test REAL NOT NULL,
                    f1_test REAL NOT NULL,
                    modelo_regresion TEXT NOT NULL,
                    skill_regresion REAL NOT NULL
                )
                """
            )

    def create_run_dir(self, run_id: str) -> Path:
        run_dir = self.runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def save_contract(self, run_dir: Path, contract: ModelContract) -> None:
        (run_dir / "contrato.json").write_text(
            json.dumps(asdict(contract), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load_contract(self, run_id: str) -> ModelContract:
        run_dir = self.runs_dir / run_id
        data = json.loads((run_dir / "contrato.json").read_text(encoding="utf-8"))
        return ModelContract(
            version=data["version"],
            run_id=data["run_id"],
            region_objetivo=data["region_objetivo"],
            modelo_clasificacion=data["modelo_clasificacion"],
            formato_clasificacion=data["formato_clasificacion"],
            modelo_regresion=data["modelo_regresion"],
            formato_regresion=data["formato_regresion"],
            variables=tuple(data["variables"]),
            ventana=int(data["ventana"]),
            stride=int(data["stride"]),
            horizonte_meses=int(data["horizonte_meses"]),
            umbral_alerta=float(data["umbral_alerta"]),
            umbral_vigilancia=float(data["umbral_vigilancia"]),
            temporada_lluvias_meses=tuple(data["temporada_lluvias_meses"]),
            costos=data["costos"],
            desestandarizar_regresion=data.get("desestandarizar_regresion"),
        )

    def save_scaler(self, run_dir: Path, scaler: Any) -> Path:
        path = run_dir / "scaler.joblib"
        joblib.dump(scaler, path)
        return path

    def load_scaler(self, run_id: str) -> Any:
        return joblib.load(self.runs_dir / run_id / "scaler.joblib")

    TEXT_EXTENSIONS = {".json", ".csv", ".txt", ".md"}

    @classmethod
    def _hash_artifact(cls, path: Path) -> str:
        raw = path.read_bytes()
        if path.suffix.lower() in cls.TEXT_EXTENSIONS:
            raw = raw.replace(b"\r\n", b"\n")
        return hashlib.sha256(raw).hexdigest()

    def write_manifest_sha256(self, run_dir: Path) -> dict[str, str]:
        manifest = {
            str(f.relative_to(run_dir)).replace("\\", "/"): self._hash_artifact(f)
            for f in sorted(run_dir.rglob("*"))
            if f.is_file() and f.name != "manifest.json"
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def verify_manifest_sha256(self, run_id: str) -> bool:
        run_dir = self.runs_dir / run_id
        manifest_file = run_dir / "manifest.json"
        if not manifest_file.exists():
            return False
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        for rel_path, expected_hash in manifest.items():
            target = run_dir / rel_path
            if not target.exists():
                return False
            if self._hash_artifact(target) != expected_hash:
                return False
        return True

    def set_active_run(self, run_id: str) -> None:
        payload = {
            "active_run_id": run_id,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.active_pointer.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_active_run_id(self) -> str:
        if not self.active_pointer.exists():
            raise FileNotFoundError("No hay ningún modelo activo registrado en mlops_registry/active_run.json")
        data = json.loads(self.active_pointer.read_text(encoding="utf-8"))
        return str(data["active_run_id"])

    def register_run_summary(self, summary: dict[str, Any]) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO mlops_runs (
                    run_id, created_utc, region_objetivo, modelo_clasificacion,
                    ap_test, roc_auc_test, f1_test, modelo_regresion, skill_regresion
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary["run_id"],
                    summary["created_utc"],
                    summary["region_objetivo"],
                    summary["modelo_clasificacion"],
                    float(summary["ap_test"]),
                    float(summary["roc_auc_test"]),
                    float(summary["f1_test"]),
                    summary["modelo_regresion"],
                    float(summary["skill_regresion"]),
                ),
            )

    def list_runs(self) -> list[dict[str, Any]]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM mlops_runs ORDER BY created_utc DESC").fetchall()
            return [dict(r) for r in rows]

    def log_inference(
        self,
        request_id: str,
        run_id: str,
        celda: int,
        region: str,
        fecha_objetivo: str,
        probabilidad: float,
        nivel_alerta: str,
        z_anomalia: float,
        latencia_ms: float,
    ) -> None:
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT INTO inference_logs (
                    request_id, timestamp_utc, run_id, celda, region,
                    fecha_objetivo, probabilidad, nivel_alerta, z_anomalia, latencia_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    datetime.now(timezone.utc).isoformat(),
                    run_id,
                    int(celda),
                    region,
                    fecha_objetivo,
                    float(probabilidad),
                    nivel_alerta,
                    float(z_anomalia),
                    float(latencia_ms),
                ),
            )

    def get_inference_telemetry(self) -> dict[str, Any]:
        with closing(sqlite3.connect(self.db_path)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT latencia_ms, nivel_alerta, timestamp_utc FROM inference_logs ORDER BY timestamp_utc DESC LIMIT 1000"
            ).fetchall()
        if not rows:
            return {"total_inferencias": 0, "p50_ms": 0.0, "p95_ms": 0.0, "tasa_alerta_roja": 0.0}
        import numpy as np

        latencias = [float(r["latencia_ms"]) for r in rows]
        rojas = sum(1 for r in rows if r["nivel_alerta"] == "ALERTA_ROJA")
        return {
            "total_inferencias": len(rows),
            "p50_ms": float(np.percentile(latencias, 50)),
            "p95_ms": float(np.percentile(latencias, 95)),
            "tasa_alerta_roja": float(rojas / len(rows)),
        }
