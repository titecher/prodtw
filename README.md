# prodtw

Regularised Procrustes Dynamic Time Warping (Pro-DTW) for building multiscale
pattern dictionaries from financial time series.

From a 1-D series of log returns, `prodtw`

1. cuts sliding windows at several timeframes (1m, 5m, 1h, ...),
2. learns a dictionary of K recurring shapes (k-medoids under Pro-DTW, which
   allows bounded scaling, rotation, translation, time warping and up/down inversion),
3. assigns every window to its nearest shape and accepts or rejects the match with
   a threshold set on a validation period,
4. reports coverage and turns a period into a sequence of non-overlapping pattern tokens.

> Status: experimental (0.1.x). The API may change.

## Install

```bash
pip install git+https://github.com/titecher/prodtw.git          # CPU
pip install "prodtw[gpu] @ git+https://github.com/titecher/prodtw.git"   # + CUDA via CuPy
```

## Quick start

```python
import numpy as np, pandas as pd
import prodtw as pt

r = pd.Series(log_returns, index=timestamps)      # 1-D log returns, equally spaced

cfg = pt.make_config("my_series", "", standardize="train", n_clusters=30)
base = pt.from_returns(r, cfg)                    # or pt.load_market_data(cfg) for a CSV
res = pt.run_dictionary(base, cfg, method="prodtw", seed=1, out_dir="runs/demo")

res["prototypes"]          # ndarray (K, 64): the dictionary
res["occurrences"]         # DataFrame: one row per window (pattern_id, distance, margin, orientation, accepted, ...)
res["metrics"]             # dict: acceptance rate, effective dictionary size, duplicate rate, threshold
pt.describe_prototypes(res["prototypes"])   # ["up-down", "down-up-down", ...]
```

## Input

| | |
|---|---|
| Data | 1-D array or `pandas.Series` of log returns (NaN allowed; windows with NaN are skipped) |
| Split | first 60% Train, next 20% Validation, rest Test (`train_fraction`, `validation_fraction`) |
| Scale | Pro-DTW depends on amplitude. Use `standardize="train"` unless your returns are already standardised |

### Main options (`make_config(..., **options)`)

| Option | Default | Meaning |
|---|---|---|
| `standardize` | `"none"` | `"none"`, `"train"` (std of Train only), `"all"` |
| `standardize_center` | `False` | also subtract the mean |
| `n_clusters` | 30 | dictionary size K |
| `timeframe_factors` | 1m ... 1D | bars aggregated per timeframe |
| `window_lengths` | per timeframe | window lengths in bars |
| `validation_distance_quantile` | 0.95 | acceptance threshold from Validation distances |
| `min_assignment_margin` | 0.05 | minimum gap between nearest and second-nearest pattern |
| `compute_backend` | `"auto"` | `"cpu"`, `"gpu"`, `"auto"` |
| `profile` | `"paper"` | `"debug"`, `"compare"`, `"paper"` presets |

Methods (`run_dictionary(method=...)`): `prodtw` (proposed), baselines `dtw`, `dtw_inv`,
`zdtw_inv`, `zeuclid_inv`, `kshape`, `zsbd_inv`, ablations `prodtw_noreg`, `prodtw_noinv`,
`prodtw_nostrat`, `procrustes_only`.

## Example

`examples/synthetic_demo.py` runs the whole pipeline on synthetic data in a few seconds on CPU.

## Development

```bash
pip install -e ".[dev]"
pytest
python -m build
```
