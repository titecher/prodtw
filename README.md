# Regularized Procrustes–DTW Divergence

Python implementation of **normProDTW**, from
[*Constructing Multiscale Pattern Dictionaries for Financial Time Series with a Regularized Procrustes–DTW Divergence*](https://arxiv.org/abs/2611.39245)
(Tamura & Maskawa, 2026).
normProDTW compares price-path shapes after amplitude normalisation, time warping, up/down flipping and
regularised Procrustes alignment (scale, rotation, shift). With it, the package learns, without labels, a
dictionary of recurring shapes shared across timeframes, and describes a series as occurrences of those
shapes (element, orientation, timeframe, duration, range).

talk @ "The 3rd IEEE International Workshop on Large Language Models for Finance"

<p align="center"><img src="docs/images/dictionary_nikkei.png" width="560" alt="Learned dictionary"></p>

*Dictionary learned on Nikkei 225 (K = 30). Each panel is one element (black), its aligned occurrences
(light blue) and their mean (dark blue); the title gives its up/down sequence and number of occurrences.*

<p align="center"><img src="docs/images/assignment_nikkei.png" width="760" alt="Dictionary applied to a series"></p>

*The same dictionary applied to four Nikkei test days. Top: cumulative return. Bottom: element assigned at
each timeframe (1m to 4h); blue = as in the dictionary, red = flipped. Both figures are from the paper.*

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

x = pd.Series(values, index=timestamps)          # any equally spaced 1-D series of increments
                                                 # (log returns, sensor changes, ...); ndarray also works
cfg  = pt.make_config("my_series", standardize="train", n_clusters=30)
base = pt.from_returns(x, cfg)
res  = pt.run_dictionary(base, cfg, method="normprodtw", seed=1, out_dir="runs/demo")
```

`run_dictionary` shows two figures and saves them in `out_dir`
(`dictionary.png`, `assignment.png`); pass `plot=False` to skip them.
They can also be drawn later with `pt.plot_dictionary(res)` and `pt.plot_assignment(res, base)`.

| Output | Type | Content |
|---|---|---|
| `res["prototypes"]` | ndarray (K, 64) | the dictionary |
| `res["occurrences"]` | DataFrame | one row per window: position, nearest element, distance, margin, orientation, accepted |
| `res["dictionary_metadata"]` | DataFrame | where each element came from |
| `res["metrics"]` | dict | acceptance rate, effective dictionary size, duplicate rate, threshold |
| `pt.describe_prototypes(res["prototypes"])` | list of str | `"up-down"`, `"down-up-down"`, ... |

### One scale or several

By default the series is used **as given**: windows of 32, 64, 128 and 256 points slide over it
(`window_lengths={"raw": (32, 64, 128, 256)}`), and no aggregated series is built.
To use aggregated timeframes, either

```python
cfg = pt.make_config("fx", multiscale=True)      # the paper's 1m, 5m, 15m, 30m, 1h, 4h, 1D (from 1-minute data)
cfg = pt.make_config("x", timeframe_factors={"raw": 1, "x10": 10},
                     window_lengths={"raw": (32, 64), "x10": (16, 32)})   # your own
```

## Input

| | |
|---|---|
| Data | 1-D array or `pandas.Series` of increments, e.g. log returns (NaN allowed; windows with NaN are skipped) |
| Split | first 60% Train, next 20% Validation, rest Test (`train_fraction`, `validation_fraction`) |
| Scale | Pro-DTW depends on amplitude. Use `standardize="train"` unless your returns are already standardised |

### Main options (`make_config(..., **options)`)

| Option | Default | Meaning |
|---|---|---|
| `standardize` | `"none"` | `"none"`, `"train"` (std of Train only), `"all"` |
| `standardize_center` | `False` | also subtract the mean |
| `n_clusters` | 30 | dictionary size K |
| `multiscale` | `False` | `True` = the paper's aggregated timeframes (1m ... 1D) |
| `timeframe_factors` | `{"raw": 1}` | points aggregated per timeframe |
| `window_lengths` | `{"raw": (32, 64, 128, 256)}` | window lengths per timeframe |
| `validation_distance_quantile` | 0.95 | acceptance threshold from Validation distances |
| `min_assignment_margin` | 0.05 | minimum gap between nearest and second-nearest pattern |
| `compute_backend` | `"auto"` | `"cpu"`, `"gpu"`, `"auto"` |
| `profile` | `"paper"` | `"debug"`, `"compare"`, `"paper"` presets |

Methods (`run_dictionary(method=...)`): `normprodtw` (the paper's method), `prodtw` (without amplitude normalisation), baselines `dtw`, `dtw_inv`,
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

## Citation

If you use this package, please cite:

```bibtex
@misc{tamura2026prodtw,
  title         = {Constructing Multiscale Pattern Dictionaries for Financial Time Series
                   with a Regularized Procrustes--DTW Divergence},
  author        = {Tamura, Koutarou and Maskawa, Jun-ichi},
  year          = {2026},
  eprint        = {2611.39245},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.39245}
}
```
