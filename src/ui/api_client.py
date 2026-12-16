from __future__ import annotations

from typing import Any

import httpx


class ApiClientError(RuntimeError):
    """Error propagado desde la capa HTTP hacia la UI para manejo visible."""


class ElNinoApiClient:
    """Wrapper agnóstico sobre httpx para consumir el backend FastAPI."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                resp = client.request(method, url, **kwargs)
            data = resp.json()
        except httpx.RequestError as exc:
            raise ApiClientError(
                f"No se pudo conectar con la API FastAPI en {self.base_url}: {exc}"
            ) from exc
        except ValueError as exc:
            raise ApiClientError(f"Respuesta no JSON desde {url}") from exc

        if resp.status_code >= 400:
            detail = data.get("detail") or data.get("error") or f"HTTP {resp.status_code}"
            raise ApiClientError(f"Error de API ({resp.status_code}): {detail}")
        return data

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def get_metadata(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/metadata")

    def get_runs(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/runs")

    def predict_cell(self, celda: int, fecha_observada: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/predict",
            json={"celda": int(celda), "fecha_observada": fecha_observada},
        )

    def evaluate_snapshot_bfs(
        self,
        fecha_observada: str,
        region: str,
        profundidad_bfs: int,
        factor_atenuacion: float = 0.72,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/alerts/snapshot-bfs",
            json={
                "fecha_observada": fecha_observada,
                "region": region,
                "profundidad_bfs": int(profundidad_bfs),
                "factor_atenuacion": float(factor_atenuacion),
            },
        )

    def get_drift(
        self,
        anio_inicio: int,
        anio_fin: int,
        desplazamiento_simulado_std: float = 0.0,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "/api/v1/monitoring/drift",
            params={
                "anio_inicio": int(anio_inicio),
                "anio_fin": int(anio_fin),
                "desplazamiento_simulado_std": float(desplazamiento_simulado_std),
            },
        )

    def trigger_retrain(self, region_objetivo: str, incluir_deep_learning: bool = False) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/mlops/retrain",
            json={
                "region_objetivo": region_objetivo,
                "incluir_deep_learning": incluir_deep_learning,
                "epochs_dl": 15,
            },
            timeout=120.0,
        )
