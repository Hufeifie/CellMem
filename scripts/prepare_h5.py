"""
Build Milan HDF5 files expected by CellMem from NumPy arrays.

Input (per traffic type)
------------------------
- ``{sms,call,internet}_data.npy`` : float32 [T, 1, H, W]
  Prefer arrays already Min-Max normalised with a **train-split** scaler.
- ``idx.npy`` : object array of datetime strings length T
- Optional ``{traffic}_scaler.npz`` with keys ``min`` / ``max`` (or
  ``milan_scaler_crop.npz`` with ``{traffic}_min`` / ``{traffic}_max``).

Output
------
- ``{traffic}_data.h5`` with datasets ``data`` and ``idx``, plus attrs
  ``data_min``, ``data_max``, ``scaler_fitted_on='train'`` when a scaler
  sidecar is found.

This script does **not** redistribute the Telecom Italia CDR.
"""

from __future__ import annotations

import argparse
import os

import h5py
import numpy as np


def _load_scaler(input_dir: str, traffic: str):
    """
    Load train-fitted min/max for one traffic type.

    @return: (vmin, vmax) or None
    """
    per = os.path.join(input_dir, f"{traffic}_scaler.npz")
    if os.path.exists(per):
        z = np.load(per)
        return float(z["min"]), float(z["max"])
    combined = os.path.join(input_dir, "milan_scaler_crop.npz")
    if os.path.exists(combined):
        z = np.load(combined)
        kmin, kmax = f"{traffic}_min", f"{traffic}_max"
        if kmin in z.files and kmax in z.files:
            return float(z[kmin]), float(z[kmax])
    return None


def convert_one(npy_path: str, idx_path: str, out_h5: str, scaler=None) -> None:
    """Convert one traffic npy + shared idx into HDF5."""
    data = np.load(npy_path).astype(np.float32)
    idx = np.load(idx_path, allow_pickle=True).astype(str)
    assert len(idx) == data.shape[0], f"T mismatch: data={data.shape[0]} idx={len(idx)}"
    os.makedirs(os.path.dirname(out_h5) or ".", exist_ok=True)
    with h5py.File(out_h5, "w") as f:
        f.create_dataset("data", data=data, compression="gzip")
        f.create_dataset("idx", data=idx.astype("S"))
        if scaler is not None:
            f.attrs["data_min"] = scaler[0]
            f.attrs["data_max"] = scaler[1]
            f.attrs["scaler_fitted_on"] = "train"
    extra = f"  scaler=[{scaler[0]:.4f},{scaler[1]:.4f}]" if scaler else ""
    print(f"Wrote {out_h5}  shape={data.shape}{extra}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", type=str, required=True, help="Directory with *_data.npy and idx.npy")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--traffics", nargs="+", default=["sms", "call", "internet"])
    args = p.parse_args()

    idx_path = os.path.join(args.input_dir, "idx.npy")
    if not os.path.exists(idx_path):
        raise FileNotFoundError(idx_path)

    for t in args.traffics:
        npy = os.path.join(args.input_dir, f"{t}_data.npy")
        if not os.path.exists(npy):
            print(f"[skip] missing {npy}")
            continue
        out = os.path.join(args.output_dir, f"{t}_data.h5")
        convert_one(npy, idx_path, out, scaler=_load_scaler(args.input_dir, t))


if __name__ == "__main__":
    main()
