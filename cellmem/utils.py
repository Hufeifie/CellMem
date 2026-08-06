"""Shared helpers for training / evaluation."""

from __future__ import annotations

import json
import os
import random
from typing import Dict, Iterable

import numpy as np
import torch


def set_seed(seed: int = 22) -> None:
    """
    Fix Python / NumPy / PyTorch / CUDA RNG streams for reproducibility.

    @param seed: integer seed applied to all supported generators
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Required by some CUDA kernels when cudnn.deterministic=True.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def count_params(model: torch.nn.Module) -> int:
    """Count total parameters."""
    return sum(p.numel() for p in model.parameters())


def save_json(obj: dict, path: str) -> None:
    """Save a JSON file."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def aggregate_metrics(rows: Iterable[Dict[str, float]]) -> Dict[str, float]:
    """
    Aggregate per-seed metric dicts into mean / std.

    @param rows: iterable of metric dicts with identical keys
    @return: flat dict ``{key_mean, key_std, ...}`` plus ``n_seeds``
    """
    rows = list(rows)
    if not rows:
        return {"n_seeds": 0}
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    out: Dict[str, float] = {"n_seeds": len(rows)}
    for k in keys:
        vals = np.asarray([float(r[k]) for r in rows], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=0))
    return out


@torch.no_grad()
def evaluate_loss(model, loader, criterion, device) -> float:
    """
    Mean supervised loss on a loader (used for LR schedule / early stopping).

    @return: scalar loss
    """
    model.eval()
    total, n_batches = 0.0, 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        pred = model(x)
        total += float(criterion(pred, y).item())
        n_batches += 1
    return total / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, scaler, device) -> Dict[str, float]:
    """
    Compute RMSE / MAE / R2 after inverse MinMax transform.

    @return: metric dict
    """
    model.eval()
    preds, trues = [], []
    for x, y in loader:
        x = x.to(device)
        pred = model(x)
        preds.append(pred.cpu().numpy())
        trues.append(y.numpy())
    p = scaler.inverse_transform(np.concatenate(preds)).ravel()
    t = scaler.inverse_transform(np.concatenate(trues)).ravel()
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    mae = float(np.mean(np.abs(p - t)))
    denom = np.sum((t - t.mean()) ** 2) + 1e-8
    r2 = float(1.0 - np.sum((t - p) ** 2) / denom)
    return {"RMSE": rmse, "MAE": mae, "R2": r2}
