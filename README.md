# CellMem

Memory-Guided Adaptive Spatiotemporal Forecasting for City-Level Cellular Network Traffic Prediction.

**CellMem** combines:

- DLinear temporal backbone  
- Dual-branch prototype memory (global + node)  
- Prototype-conditioned dynamic graph  
- Prototype-aware gated residual fusion  

## Install

```bash
pip install -r requirements.txt
```

## Experimental protocol (Re1)

Defaults live in [`configs/default.yaml`](configs/default.yaml) and match the manuscript Implementation Details:

| Item | Value |
|------|--------|
| Input window $\mathcal{T}$ | **12** |
| Batch size | **32** |
| Max epochs | **100** |
| Optimiser | Adam, lr $=10^{-3}$ |
| LR schedule | `ReduceLROnPlateau`: **halve after 5** epochs without val improvement |
| Early stopping | patience **15** on validation L1 loss |
| Seeds | **5** shared seeds: `22, 42, 123, 456, 789` |
| Split | chronological windows: last **168** test; of remainder **90% / 10%** train / val |
| Normalisation | Min-Max fitted on the **training split only** |
| Test usage | evaluated **once** after training with the best val checkpoint |

Training prints exact series / window timestamps and sample counts (e.g. under $\mathcal{T}=12$: train $1{,}154$ / val $129$ / test $168$; test targets $2013\textrm{-}12\textrm{-}24\ 23{:}00$–$2013\textrm{-}12\textrm{-}31\ 22{:}00$ when $T=1{,}488$).

## Data

Place preprocessed HDF5 files under `./data/` (e.g. `internet_data.h5`), with datasets:

- `data`: `[T, 1, H, W]` (prefer train-split Min-Max normalised)
- `idx`: datetime strings of length `T`
- attrs (recommended): `data_min`, `data_max`, `scaler_fitted_on='train'`

Convert from `.npy` (and optional scaler sidecars) if needed:

```bash
python scripts/prepare_h5.py --input_dir /path/to/npy --output_dir ./data
```

Upstream Milan preprocessing (`../preprocess.py`) fits Min-Max on the chronological training block only and writes scaler attrs into each `*_data.h5`.

## Train / Evaluate

```bash
# Five-seed run (default) → checkpoints/<run>/seed_<s>/ + test_metrics_mean_std.json
python train.py --data ./data/internet_data.h5 --save_dir ./checkpoints/internet

# Single seed
python train.py --data ./data/internet_data.h5 --save_dir ./checkpoints/internet_s22 --seed 22

# Explicit seeds
python train.py --data ./data/internet_data.h5 --seeds 22 42 123 456 789

# Evaluate one checkpoint (test split only)
python evaluate.py --data ./data/internet_data.h5 --ckpt ./checkpoints/internet/seed_22/best.pt
```

Each run writes `launch_config.json` / `run_config.json` (hyperparameters, split timestamps, sample counts) and `metrics.csv` (train/val only — no per-epoch test).

## License

MIT
