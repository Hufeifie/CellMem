"""
Dataset utilities for Milan cellular traffic (HDF5).

Expected HDF5 layout
--------------------
- ``data``: float32 array [T, 1, H, W]
  - Prefer **raw** (unnormalised) values; Min-Max is fitted on the training
    split inside :func:`get_dataloaders`.
  - If the file was already scaled with a train-only scaler, store
    ``data_min`` / ``data_max`` as HDF5 attributes (or pass ``scaler_path``).
- ``idx``: datetime strings length T
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class MinMaxNorm01:
    """Min-Max scaler mapping values to [0, 1] (train-split fit only)."""

    def __init__(self):
        self.min = 0.0
        self.max = 1.0
        self.fitted = False

    def fit(self, x: np.ndarray) -> "MinMaxNorm01":
        """
        Fit min/max on ``x`` (must be the training split only).

        @param x: array of any shape
        """
        self.min = float(np.min(x))
        self.max = float(np.max(x))
        self.fitted = True
        return self

    def load(self, vmin: float, vmax: float) -> "MinMaxNorm01":
        """Load a previously fitted train-split scaler."""
        self.min = float(vmin)
        self.max = float(vmax)
        self.fitted = True
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        denom = (self.max - self.min) if (self.max - self.min) > 0 else 1.0
        return ((x - self.min) / denom).astype(np.float32)

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * (self.max - self.min) + self.min


@dataclass
class DataConfig:
    """Sliding-window dataset configuration (Re1 / Implementation Details)."""

    seq_len: int = 12
    pred_len: int = 1
    test_size: int = 24 * 7
    val_ratio: float = 0.1
    height: int = 20
    width: int = 20
    batch_size: int = 32
    num_workers: int = 0
    # Trailing buffer kept for protocol compatibility with the original
    # windowing code (``range(seq_len, T - 25)`` → 1,451 samples at T=12).
    tail_buffer: int = 25


class TrafficWindowDataset(Dataset):
    """
    Pair of input window and next-step target on a spatial grid.

    @param X: [N, T, 1, H, W]
    @param y: [N, 1, H, W]
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def build_windows(
    data: np.ndarray,
    timestamps,
    seq_len: int,
    tail_buffer: int = 25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build chronological windows.

    @param data: [T, 1, H, W]
    @param timestamps: length-T datetime-like
    @param seq_len: history length
    @param tail_buffer: drop last ``tail_buffer`` steps (protocol compatibility)
    @return: X [N, seq_len, 1, H, W], y [N, 1, H, W], y_time [N]
    """
    T = data.shape[0]
    end = max(seq_len + 1, T - tail_buffer)
    Xs, ys, ts = [], [], []
    for i in range(seq_len, end):
        # history order matches the original training code: [i-1, i-2, ..., i-seq_len]
        hist = [data[i - c] for c in range(1, seq_len + 1)]
        Xs.append(np.stack(hist, axis=0))
        ys.append(data[i])
        ts.append(timestamps[i])
    return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.float32), np.asarray(ts)


def load_h5(path: str) -> Tuple[np.ndarray, pd.DatetimeIndex, dict]:
    """
    Load traffic tensor, timestamps, and optional scaler attributes.

    @param path: path to ``*_data.h5``
    @return: data [T,1,H,W], times, attrs dict (may contain data_min/data_max)
    """
    attrs = {}
    with h5py.File(path, "r") as f:
        data = f["data"][()].astype(np.float32)
        raw_idx = f["idx"][()]
        for key in ("data_min", "data_max", "scaler_fitted_on"):
            if key in f.attrs:
                attrs[key] = f.attrs[key]
    idx = []
    for x in raw_idx:
        if isinstance(x, bytes):
            idx.append(x.decode("utf-8"))
        else:
            idx.append(str(x))
    times = pd.to_datetime(idx)
    return data, times, attrs


def _resolve_scaler_from_file(scaler_path: str, h5_path: str) -> Tuple[float, float]:
    """
    Read train-fitted min/max from a scaler ``.npz``.

    Supports ``{min,max}`` or ``{traffic}_min/{traffic}_max`` keys.
    """
    z = np.load(scaler_path)
    if "min" in z.files and "max" in z.files:
        return float(z["min"]), float(z["max"])
    base = os.path.basename(h5_path).lower()
    for traffic in ("internet", "sms", "call"):
        if traffic in base:
            kmin, kmax = f"{traffic}_min", f"{traffic}_max"
            if kmin in z.files and kmax in z.files:
                return float(z[kmin]), float(z[kmax])
    mins = [k for k in z.files if k.endswith("_min")]
    maxs = [k for k in z.files if k.endswith("_max")]
    if len(mins) == 1 and len(maxs) == 1:
        return float(z[mins[0]]), float(z[maxs[0]])
    raise KeyError(f"Cannot resolve traffic min/max in {scaler_path}: {list(z.files)}")


def _looks_unit_interval(data: np.ndarray) -> bool:
    """Heuristic: series already mapped near [0, 1] (may slightly exceed on test)."""
    return float(np.min(data)) >= -1e-5 and float(np.percentile(data, 99)) <= 1.0 + 1e-5


def _fit_scaler_train_only(
    data: np.ndarray,
    times: pd.DatetimeIndex,
    cfg: DataConfig,
    h5_attrs: dict,
    h5_path: str = "",
    scaler_path: Optional[str] = None,
) -> Tuple[np.ndarray, MinMaxNorm01, dict]:
    """
    Fit Min-Max on the chronological training split only, then transform all.

    Protocol
    --------
    1. Build windows on the raw series to obtain the same index split as training.
    2. Training windows = all but last ``test_size``, minus last ``val_ratio``.
    3. Fit scaler on the raw frames that appear in those training windows
       (history + target), never on validation / test frames exclusively held out.
    4. If HDF5 already carries train-fitted ``data_min``/``data_max`` and data
       look pre-scaled, reuse them for inverse without refitting on the full series.
    """
    scaler = MinMaxNorm01()
    info = {"scaler_source": None}

    # Explicit sidecar / h5 attrs from preprocess (train-only fit).
    if scaler_path:
        vmin, vmax = _resolve_scaler_from_file(scaler_path, h5_path)
        scaler.load(vmin, vmax)
        info["scaler_source"] = f"file:{scaler_path}"
        already = str(h5_attrs.get("scaler_fitted_on", "")) == "train" or _looks_unit_interval(data)
        info["already_scaled"] = already
        if already:
            return data.astype(np.float32), scaler, info
        return scaler.transform(data), scaler, info

    if "data_min" in h5_attrs and "data_max" in h5_attrs:
        scaler.load(float(h5_attrs["data_min"]), float(h5_attrs["data_max"]))
        info["scaler_source"] = "h5_attrs"
        already = str(h5_attrs.get("scaler_fitted_on", "")) == "train" or _looks_unit_interval(data)
        info["already_scaled"] = already
        if already:
            return data.astype(np.float32), scaler, info
        return scaler.transform(data), scaler, info

    # Fit on training windows' underlying frames (no val/test leakage).
    X_raw, y_raw, _ = build_windows(data, times, cfg.seq_len, cfg.tail_buffer)
    n = len(X_raw)
    n_test = min(cfg.test_size, max(1, n // 5))
    n_trainval = n - n_test
    n_val = max(1, int(n_trainval * cfg.val_ratio))
    n_train = n_trainval - n_val

    train_frames = np.concatenate(
        [X_raw[:n_train].reshape(-1, *data.shape[1:]), y_raw[:n_train]],
        axis=0,
    )
    scaler.fit(train_frames)
    info["scaler_source"] = "train_windows"
    info["already_scaled"] = False
    info["n_train_frames_fitted"] = int(train_frames.shape[0])
    return scaler.transform(data), scaler, info


def get_dataloaders(
    h5_path: str,
    cfg: Optional[DataConfig] = None,
    scaler_path: Optional[str] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader, MinMaxNorm01, dict]:
    """
    Create train / val / test loaders with chronological split.

    Split protocol (Re1)
    --------------------
    - Build sliding windows with input length ``seq_len``.
    - Test: last ``cfg.test_size`` windows (default 168 = 24×7).
    - Of the remainder: first ``1 - val_ratio`` → train, last ``val_ratio`` → val.
    - Min-Max scaler is fitted on the **training split only**.
    - Test loader is returned for **final evaluation only** (callers must not
      use it for LR scheduling, early stopping, or checkpoint selection).

    @return: train_loader, val_loader, test_loader, scaler, meta
    """
    cfg = cfg or DataConfig()
    data_raw, times, h5_attrs = load_h5(h5_path)
    data, scaler, scaler_info = _fit_scaler_train_only(
        data_raw, times, cfg, h5_attrs, h5_path=h5_path, scaler_path=scaler_path
    )

    X, y, y_time = build_windows(data, times, cfg.seq_len, cfg.tail_buffer)

    n = len(X)
    n_test = min(cfg.test_size, max(1, n // 5))
    n_trainval = n - n_test
    n_val = max(1, int(n_trainval * cfg.val_ratio))
    n_train = n_trainval - n_val

    train_ds = TrafficWindowDataset(X[:n_train], y[:n_train])
    val_ds = TrafficWindowDataset(X[n_train:n_trainval], y[n_train:n_trainval])
    test_ds = TrafficWindowDataset(X[n_trainval:], y[n_trainval:])

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers
    )

    def _ts(i: int) -> str:
        return str(pd.Timestamp(y_time[i]))

    meta = {
        "n_windows": n,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": len(test_ds),
        "H": int(data.shape[-2]),
        "W": int(data.shape[-1]),
        "T": int(data.shape[0]),
        "seq_len": cfg.seq_len,
        "tail_buffer": cfg.tail_buffer,
        "series_start": str(times[0]),
        "series_end": str(times[-1]),
        "train_target_start": _ts(0),
        "train_target_end": _ts(n_train - 1),
        "val_target_start": _ts(n_train),
        "val_target_end": _ts(n_trainval - 1),
        "test_target_start": _ts(n_trainval),
        "test_target_end": _ts(n - 1),
        "y_time_test": y_time[n_trainval:],
        "scaler_min": scaler.min,
        "scaler_max": scaler.max,
        **scaler_info,
    }
    return train_loader, val_loader, test_loader, scaler, meta


def format_split_report(meta: dict) -> str:
    """Human-readable chronological split / timestamp report."""
    return (
        f"Series: T={meta['T']}  {meta['series_start']} -> {meta['series_end']}\n"
        f"Windows: N={meta['n_windows']}  (seq_len={meta['seq_len']}, "
        f"tail_buffer={meta.get('tail_buffer', 25)})\n"
        f"Split: train={meta['n_train']}  val={meta['n_val']}  test={meta['n_test']}\n"
        f"  train targets: {meta['train_target_start']} -> {meta['train_target_end']}\n"
        f"  val   targets: {meta['val_target_start']} -> {meta['val_target_end']}\n"
        f"  test  targets: {meta['test_target_start']} -> {meta['test_target_end']}\n"
        f"Scaler: source={meta.get('scaler_source')}  "
        f"min={meta.get('scaler_min'):.6g}  max={meta.get('scaler_max'):.6g}  "
        f"grid={meta['H']}x{meta['W']}"
    )
