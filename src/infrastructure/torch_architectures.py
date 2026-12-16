from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Perceptrón multicapa sobre ventana temporal aplanada."""

    def __init__(self, num_features: int, window_size: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(window_size * num_features, 32),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class CNN1D(nn.Module):
    """Red convolucional 1D con promedio temporal global."""

    def __init__(self, num_features: int, window_size: int = 12) -> None:
        super().__init__()
        self.conv = nn.Conv1d(num_features, 16, kernel_size=3, padding=1)
        self.out = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        return self.out(h.mean(1)).squeeze(-1)


class LSTM(nn.Module):
    """Red recurrente LSTM que extrae el último estado oculto."""

    def __init__(self, num_features: int, window_size: int = 12) -> None:
        super().__init__()
        self.rec = nn.LSTM(num_features, 16, batch_first=True)
        self.out = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rec(x)
        return self.out(h[:, -1, :]).squeeze(-1)


class GRU(nn.Module):
    """Red recurrente GRU que extrae el último estado oculto."""

    def __init__(self, num_features: int, window_size: int = 12) -> None:
        super().__init__()
        self.rec = nn.GRU(num_features, 16, batch_first=True)
        self.out = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rec(x)
        return self.out(h[:, -1, :]).squeeze(-1)


class CNN_LSTM(nn.Module):
    """Arquitectura híbrida: extracción local Conv1D seguida de memoria LSTM."""

    def __init__(self, num_features: int, window_size: int = 12) -> None:
        super().__init__()
        self.conv = nn.Conv1d(num_features, 16, kernel_size=3, padding=1)
        self.rec = nn.LSTM(16, 16, batch_first=True)
        self.out = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.conv(x.transpose(1, 2))).transpose(1, 2)
        h, _ = self.rec(h)
        return self.out(h[:, -1, :]).squeeze(-1)


class Transformer(nn.Module):
    """Encoder Transformer compacto con codificación posicional aprendida."""

    def __init__(self, num_features: int, window_size: int = 12) -> None:
        super().__init__()
        self.proy = nn.Linear(num_features, 16)
        self.pos = nn.Parameter(torch.zeros(1, window_size, 16))
        self.att = nn.TransformerEncoderLayer(16, 2, 32, batch_first=True, dropout=0.1)
        self.out = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.att(self.proy(x) + self.pos)
        return self.out(h.mean(1)).squeeze(-1)


TORCH_ARCHITECTURES: dict[str, type[nn.Module]] = {
    "MLP": MLP,
    "CNN1D": CNN1D,
    "LSTM": LSTM,
    "GRU": GRU,
    "CNN_LSTM": CNN_LSTM,
    "Transformer": Transformer,
}
