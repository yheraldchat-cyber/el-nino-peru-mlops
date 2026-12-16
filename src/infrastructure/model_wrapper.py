from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from torch import nn

from src.infrastructure.torch_architectures import TORCH_ARCHITECTURES


def resumir_ventanas_tabular(X: np.ndarray) -> np.ndarray:
    """Resume ventanas 3D (N, T, D) en vector tabular (N, 4*D): media, std, pendiente OLS y último."""
    t = np.arange(X.shape[1], dtype=np.float32)
    t = t - t.mean()
    pendiente = np.einsum("ntd,t->nd", X, t) / float(t @ t)
    return np.concatenate([X.mean(axis=1), X.std(axis=1), pendiente, X[:, -1, :]], axis=1)


class ModelAdapter(ABC):
    """Puerto agnóstico que abstrae cualquier librería ML/DL detrás de una interfaz común."""

    formato: str

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Entrena el modelo y devuelve metadatos/historial del entrenamiento."""

    @abstractmethod
    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """Devuelve probabilidades (clasificación) o valores continuos (regresión)."""

    @abstractmethod
    def save(self, directory: Path, stem: str) -> Path:
        """Serializa el modelo entrenado en disco."""


class SklearnClassifierAdapter(ModelAdapter):
    """Wrapper para modelos de clasificación scikit-learn sobre resumen tabular de ventanas."""

    formato = "joblib"

    def __init__(self, estimator: Any, max_samples: int | None = None, seed: int = 42) -> None:
        self.estimator = estimator
        self.max_samples = max_samples
        self.seed = seed

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, Any]:
        tabular = resumir_ventanas_tabular(X_train)
        idx = np.arange(len(tabular))
        if self.max_samples is not None and len(tabular) > self.max_samples:
            rng = np.random.default_rng(self.seed)
            sel = [
                rng.choice(idx[y_train == k], max(1, int(self.max_samples * (y_train == k).mean())), replace=False)
                for k in np.unique(y_train)
            ]
            idx = np.sort(np.concatenate(sel))
        self.estimator.fit(tabular[idx], y_train[idx])
        return {"muestras_train": int(len(idx))}

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(resumir_ventanas_tabular(X))[:, 1]

    def save(self, directory: Path, stem: str) -> Path:
        path = directory / f"{stem}.joblib"
        joblib.dump(self.estimator, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "SklearnClassifierAdapter":
        return cls(estimator=joblib.load(path))


class SklearnRegressorAdapter(ModelAdapter):
    """Wrapper para modelos de regresión scikit-learn sobre resumen tabular de ventanas."""

    formato = "joblib"

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, Any]:
        self.estimator.fit(resumir_ventanas_tabular(X_train), y_train)
        return {"muestras_train": int(len(X_train))}

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict(resumir_ventanas_tabular(X))

    def save(self, directory: Path, stem: str) -> Path:
        path = directory / f"{stem}.joblib"
        joblib.dump(self.estimator, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "SklearnRegressorAdapter":
        return cls(estimator=joblib.load(path))


class TorchSequenceAdapter(ModelAdapter):
    """Wrapper agnóstico para redes PyTorch (clasificación binaria o regresión)."""

    formato = "torch_state_dict"

    def __init__(
        self,
        arch_name: str,
        num_features: int,
        window_size: int = 12,
        task: str = "classification",
        epochs: int = 25,
        lr: float = 1e-3,
        batch_size: int = 64,
        patience: int = 6,
        seed: int = 42,
    ) -> None:
        if arch_name not in TORCH_ARCHITECTURES:
            raise ValueError(f"Arquitectura desconocida: {arch_name}")
        self.arch_name = arch_name
        self.num_features = num_features
        self.window_size = window_size
        self.task = task
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.patience = patience
        self.seed = seed
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        self.model: nn.Module = TORCH_ARCHITECTURES[arch_name](num_features, window_size).to(self.device)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, Any]:
        torch.manual_seed(self.seed)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss() if self.task == "classification" else nn.MSELoss()

        ds = torch.utils.data.TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        )
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        xv = torch.tensor(X_val if X_val is not None else X_train, dtype=torch.float32).to(self.device)
        yv = torch.tensor(y_val if y_val is not None else y_train, dtype=torch.float32).to(self.device)

        best_val = float("inf")
        best_weights = copy.deepcopy(self.model.state_dict())
        best_epoch = 1
        wait = 0
        history: list[dict[str, float]] = []

        for ep in range(1, self.epochs + 1):
            self.model.train()
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.model(xb), yb)
                loss.backward()
                opt.step()
                total_loss += float(loss.item()) * len(yb)

            self.model.eval()
            with torch.no_grad():
                val_loss = float(loss_fn(self.model(xv), yv).item())
            history.append({"epoca": ep, "train_loss": total_loss / len(ds), "val_loss": val_loss})

            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_weights = copy.deepcopy(self.model.state_dict())
                best_epoch = ep
                wait = 0
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.model.load_state_dict(best_weights)
        self.model.eval()
        return {"mejor_epoca": best_epoch, "mejor_val_loss": best_val, "historial": history}

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X, dtype=torch.float32).to(self.device))
            if self.task == "classification":
                return torch.sigmoid(logits).cpu().numpy()
            return logits.cpu().numpy()

    def save(self, directory: Path, stem: str) -> Path:
        path = directory / f"{stem}.pt"
        torch.save(self.model.state_dict(), path)
        return path

    @classmethod
    def load(
        cls,
        path: Path,
        arch_name: str,
        num_features: int,
        window_size: int,
        task: str = "classification",
    ) -> "TorchSequenceAdapter":
        adapter = cls(arch_name=arch_name, num_features=num_features, window_size=window_size, task=task)
        adapter.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        adapter.model.eval()
        return adapter
