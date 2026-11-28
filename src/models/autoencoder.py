"""PyTorch autoencoder for anomaly detection.

Idea: train the network to copy its input through a narrow "bottleneck". Trained only on
legitimate transactions, it learns what normal looks like and reconstructs normal inputs
well. A transaction unlike anything it has seen reconstructs badly, so a high
reconstruction error = suspicious. The labels are used ONLY to pick which rows to train on.
"""
from __future__ import annotations

import copy

import numpy as np

from src.common.exceptions import FraudPlatformError
from src.common.logger import get_logger

logger = get_logger(__name__)

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except (ImportError, OSError) as _exc:  # OSError: e.g. Windows blocks torch DLLs (WinError 4551)
    torch = None
    logger.warning("PyTorch unavailable (%s: %s). Neural autoencoder will be skipped.",
                   type(_exc).__name__, str(_exc)[:120])


def torch_available() -> bool:
    return torch is not None


def _require_torch() -> None:
    if torch is None:
        raise FraudPlatformError("PyTorch is not installed or cannot be loaded on this machine.")


def build_autoencoder(n_features: int, hidden_dims: list[int], latent_dim: int):
    """Encoder: n -> hidden... -> latent.  Decoder mirrors it back to n (no final activation)."""
    _require_torch()

    def mlp(sizes: list[int], last_activation: bool) -> nn.Sequential:
        layers: list[nn.Module] = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2 or last_activation:
                layers.append(nn.ReLU())
        return nn.Sequential(*layers)

    class Autoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = mlp([n_features, *hidden_dims, latent_dim], last_activation=False)
            self.decoder = mlp([latent_dim, *reversed(hidden_dims), n_features], last_activation=False)

        def forward(self, x):
            return self.decoder(self.encoder(x))

    return Autoencoder()


def train_autoencoder(X_train: np.ndarray, X_val: np.ndarray, hidden_dims: list[int], latent_dim: int,
                      epochs: int, batch_size: int, lr: float, weight_decay: float,
                      patience: int, seed: int):
    """Train on NORMAL rows with early stopping on NORMAL validation rows. Returns (model, history)."""
    _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_autoencoder(X_train.shape[1], hidden_dims, latent_dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    X_val_t = torch.from_numpy(X_val)

    best_state, best_val, wait, history = None, float("inf"), 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for (batch,) in loader:
            optimiser.zero_grad()
            loss = loss_fn(model(batch), batch)       # the target is the input itself
            loss.backward()
            optimiser.step()
            running += loss.item() * len(batch)
            seen += len(batch)
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_t), X_val_t).item()
        history.append({"epoch": epoch, "train_loss": running / seen, "val_loss": val_loss})
        if val_loss < best_val - 1e-6:
            best_val, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                logger.info("Early stopping at epoch %d (best val loss %.5f)", epoch, best_val)
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def per_feature_errors(model, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Squared reconstruction error for every feature of every row (shape n x d)."""
    _require_torch()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.from_numpy(X[i:i + batch_size])
            out.append(((model(batch) - batch) ** 2).numpy())
    return np.vstack(out)


def reconstruction_error(model, X: np.ndarray) -> np.ndarray:
    """One anomaly score per row: mean squared error across features."""
    return per_feature_errors(model, X).mean(axis=1)
