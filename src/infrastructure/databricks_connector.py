from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class DatabricksConfig:
    """Configuración opcional para conectar con Databricks Workspace / Model Serving."""

    host: str | None
    token: str | None
    serving_endpoint: str | None

    @classmethod
    def from_env(cls) -> "DatabricksConfig":
        return cls(
            host=os.environ.get("DATABRICKS_HOST"),
            token=os.environ.get("DATABRICKS_TOKEN"),
            serving_endpoint=os.environ.get("DATABRICKS_SERVING_ENDPOINT"),
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.host and self.token)


class DatabricksConnector:
    """Wrapper agnóstico para consultar Databricks Model Serving o operar en modo local."""

    def __init__(self, config: DatabricksConfig | None = None) -> None:
        self.config = config or DatabricksConfig.from_env()

    def get_integration_status(self) -> dict[str, Any]:
        return {
            "mode": "DATABRICKS_REMOTE" if self.config.is_configured else "LOCAL_LAKEHOUSE_SIMULATION",
            "host_configured": bool(self.config.host),
            "serving_endpoint": self.config.serving_endpoint or "local:mlops_registry",
            "lakehouse_layers": ["bronze_el_nino_peru", "silver_el_nino_peru", "gold_alertas_bfs"],
        }

    def invoke_serving_endpoint(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.config.is_configured or not self.config.serving_endpoint:
            raise RuntimeError("Databricks Model Serving no configurado (faltan DATABRICKS_HOST/TOKEN/ENDPOINT).")
        url = f"{self.config.host.rstrip('/')}/serving-endpoints/{self.config.serving_endpoint}/invocations"
        headers = {"Authorization": f"Bearer {self.config.token}"}
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(url, json={"dataframe_records": records}, headers=headers)
            resp.raise_for_status()
            return resp.json()
