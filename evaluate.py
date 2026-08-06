"""
Evaluate a trained CellMem checkpoint on the test split (final evaluation only).

Example
-------
python evaluate.py --data ./data/internet_data.h5 --ckpt ./checkpoints/internet/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cellmem.data import DataConfig, format_split_report, get_dataloaders
from cellmem.model import CellMemGrid
from cellmem.utils import count_params, evaluate, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate CellMem")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--scaler_path", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else int(cfg["train"].get("seed", 22))
    set_seed(seed)
    device = torch.device(
        args.device
        or cfg["train"].get("device")
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    data_cfg = DataConfig(
        seq_len=cfg["data"]["seq_len"],
        pred_len=cfg["data"]["pred_len"],
        test_size=cfg["data"]["test_size"],
        val_ratio=cfg["data"]["val_ratio"],
        height=cfg["data"]["height"],
        width=cfg["data"]["width"],
        batch_size=args.batch_size or cfg["data"]["batch_size"],
        tail_buffer=cfg["data"].get("tail_buffer", 25),
    )
    _, _, test_loader, scaler, meta = get_dataloaders(
        args.data, data_cfg, scaler_path=args.scaler_path
    )
    print(format_split_report(meta))

    model = CellMemGrid(
        seq_len=cfg["data"]["seq_len"],
        H=meta["H"],
        W=meta["W"],
        pred_len=cfg["data"]["pred_len"],
        **cfg["model"],
    ).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state)
    print(f"Loaded {args.ckpt}  params={count_params(model):,}")

    metrics = evaluate(model, test_loader, scaler, device)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
