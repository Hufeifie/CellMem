"""
Train CellMem on a Milan traffic HDF5 file.

Protocol (aligned with Re1 Implementation Details)
--------------------------------------------------
- Chronological train / val / test split; Min-Max fitted on train only.
- ReduceLROnPlateau: LR halved after ``lr_patience`` epochs without val improvement.
- Early stopping with ``early_stop_patience`` on validation loss.
- Test set is evaluated **once** at the end with the best validation checkpoint.
- Default: five seeds → mean ± std (override with ``--seed`` for a single run).

Example
-------
python train.py --data ./data/internet_data.h5 --save_dir ./checkpoints/internet
python train.py --data ./data/internet_data.h5 --seed 22   # single seed
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from cellmem.data import DataConfig, format_split_report, get_dataloaders
from cellmem.model import CellMemGrid
from cellmem.utils import (
    aggregate_metrics,
    count_params,
    evaluate,
    evaluate_loss,
    save_json,
    set_seed,
)


def parse_args():
    p = argparse.ArgumentParser(description="Train CellMem")
    p.add_argument("--config", type=str, default=str(ROOT / "configs" / "default.yaml"))
    p.add_argument("--data", type=str, required=True, help="Path to *_data.h5")
    p.add_argument("--save_dir", type=str, default="./checkpoints/run")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--seed", type=int, default=None, help="Run a single seed (overrides seeds list)")
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit seed list, e.g. --seeds 22 42 123 456 789",
    )
    p.add_argument("--scaler_path", type=str, default=None, help="Optional train-fitted scaler .npz")
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_seeds(cfg: dict, args) -> list:
    """
    Resolve the seed list used for this launch.

    Priority: ``--seeds`` > ``--seed`` > ``train.seeds`` > ``[train.seed]``.
    """
    if args.seeds is not None:
        return list(args.seeds)
    if args.seed is not None:
        return [int(args.seed)]
    seeds = cfg["train"].get("seeds")
    if seeds:
        return [int(s) for s in seeds]
    return [int(cfg["train"].get("seed", 22))]


def train_one_seed(
    cfg: dict,
    args,
    seed: int,
    device: torch.device,
    save_dir: str,
) -> dict:
    """
    Train a single seed; return final test metrics (best val checkpoint).

    Validation loss alone drives LR scheduling, early stopping, and checkpointing.
    The test loader is touched only after training finishes.
    """
    set_seed(seed)
    os.makedirs(save_dir, exist_ok=True)

    data_cfg = DataConfig(
        seq_len=cfg["data"]["seq_len"],
        pred_len=cfg["data"]["pred_len"],
        test_size=cfg["data"]["test_size"],
        val_ratio=cfg["data"]["val_ratio"],
        height=cfg["data"]["height"],
        width=cfg["data"]["width"],
        batch_size=cfg["data"]["batch_size"],
        tail_buffer=cfg["data"].get("tail_buffer", 25),
    )
    train_loader, val_loader, test_loader, scaler, meta = get_dataloaders(
        args.data, data_cfg, scaler_path=args.scaler_path
    )
    print(format_split_report(meta))
    print(f"Seed: {seed}  device: {device}")

    model = CellMemGrid(
        seq_len=cfg["data"]["seq_len"],
        H=meta["H"],
        W=meta["W"],
        pred_len=cfg["data"]["pred_len"],
        **cfg["model"],
    ).to(device)
    print(f"Params: {count_params(model):,}")

    optim = torch.optim.Adam(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    lr_patience = int(cfg["train"].get("lr_patience", 5))
    lr_factor = float(cfg["train"].get("lr_factor", 0.5))
    early_stop_patience = int(cfg["train"].get("early_stop_patience", 15))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim,
        mode="min",
        factor=lr_factor,
        patience=lr_patience,
    )
    criterion = nn.L1Loss()

    run_meta = {
        "config": cfg,
        "seed": seed,
        "meta": {k: v for k, v in meta.items() if k != "y_time_test"},
        "protocol": {
            "test_used_during_training": False,
            "lr_scheduler": "ReduceLROnPlateau",
            "lr_patience": lr_patience,
            "lr_factor": lr_factor,
            "early_stop_patience": early_stop_patience,
            "monitor": "val_loss (L1)",
            "scaler_fitted_on": "training split only",
        },
    }
    save_json(run_meta, os.path.join(save_dir, "run_config.json"))

    best_val = float("inf")
    bad_epochs = 0
    history = []
    max_epochs = int(cfg["train"]["epochs"])

    for epoch in range(1, max_epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{max_epochs} seed={seed}", ncols=90)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optim.zero_grad(set_to_none=True)
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            optim.step()
            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.5f}", lr=f"{optim.param_groups[0]['lr']:.2e}")

        train_loss = total_loss / max(n_batches, 1)
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        val_m = evaluate(model, val_loader, scaler, device)
        scheduler.step(val_loss)

        row = {
            "epoch": epoch,
            "seed": seed,
            "lr": float(optim.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_rmse": val_m["RMSE"],
            "val_mae": val_m["MAE"],
            "val_r2": val_m["R2"],
        }
        history.append(row)
        print(
            f"  train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val RMSE={val_m['RMSE']:.4f} MAE={val_m['MAE']:.4f} R2={val_m['R2']:.4f}"
        )

        torch.save(model.state_dict(), os.path.join(save_dir, "last.pt"))
        if val_loss < best_val:
            best_val = val_loss
            bad_epochs = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best.pt"))
            print("  saved best.pt (val improvement)")
        else:
            bad_epochs += 1
            print(f"  no val improvement ({bad_epochs}/{early_stop_patience})")
            if bad_epochs >= early_stop_patience:
                print(f"  early stopping at epoch {epoch}")
                break

    pd.DataFrame(history).to_csv(os.path.join(save_dir, "metrics.csv"), index=False)

    # Final test — once only, with the best validation checkpoint.
    best_path = os.path.join(save_dir, "best.pt")
    model.load_state_dict(torch.load(best_path, map_location=device))
    final = evaluate(model, test_loader, scaler, device)
    final["seed"] = seed
    final["best_val_loss"] = best_val
    final["epochs_ran"] = history[-1]["epoch"] if history else 0
    save_json(final, os.path.join(save_dir, "test_metrics.json"))
    print(
        f"Final test (best ckpt, seed={seed}): "
        f"RMSE={final['RMSE']:.4f}  MAE={final['MAE']:.4f}  R2={final['R2']:.4f}"
    )
    return final


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["data"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr

    seeds = resolve_seeds(cfg, args)
    device = torch.device(
        args.device
        or cfg["train"].get("device")
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")
    print(f"Seeds: {seeds}")
    print(
        f"Protocol: seq_len={cfg['data']['seq_len']}  batch={cfg['data']['batch_size']}  "
        f"max_epochs={cfg['train']['epochs']}  "
        f"lr_patience={cfg['train'].get('lr_patience', 5)}  "
        f"early_stop_patience={cfg['train'].get('early_stop_patience', 15)}"
    )

    os.makedirs(args.save_dir, exist_ok=True)
    save_json(
        {
            "config": cfg,
            "seeds": seeds,
            "data": args.data,
            "protocol_note": (
                "Test set evaluated once per seed after training; "
                "LR schedule and early stopping monitor validation loss only."
            ),
        },
        os.path.join(args.save_dir, "launch_config.json"),
    )

    all_final = []
    for seed in seeds:
        seed_dir = (
            os.path.join(args.save_dir, f"seed_{seed}")
            if len(seeds) > 1
            else args.save_dir
        )
        all_final.append(train_one_seed(cfg, args, seed, device, seed_dir))

    if len(all_final) > 1:
        summary = aggregate_metrics(all_final)
        summary["seeds"] = seeds
        summary["per_seed"] = all_final
        save_json(summary, os.path.join(args.save_dir, "test_metrics_mean_std.json"))
        print(
            f"\nMean±std over {len(seeds)} seeds: "
            f"RMSE={summary['RMSE_mean']:.4f}±{summary['RMSE_std']:.4f}  "
            f"MAE={summary['MAE_mean']:.4f}±{summary['MAE_std']:.4f}  "
            f"R2={summary['R2_mean']:.4f}±{summary['R2_std']:.4f}"
        )
    else:
        save_json(all_final[0], os.path.join(args.save_dir, "test_metrics.json"))


if __name__ == "__main__":
    main()
