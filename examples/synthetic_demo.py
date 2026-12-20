"""Run Pro-DTW on synthetic 1-minute log returns (CPU, a few seconds)."""
import numpy as np
import pandas as pd

import prodtw as pt

rng = np.random.default_rng(42)
n = 40_000
r = rng.standard_t(5, n) * 1e-4                        # heavy-tailed noise
for _ in range(120):                                   # plant V-shapes and trends
    m = int(rng.choice([60, 120, 240])); s = int(rng.integers(0, n - m))
    shape = np.r_[np.full(m // 2, -1.0), np.full(m - m // 2, 1.0)] if rng.random() < 0.5 else np.ones(m)
    r[s:s + m] += rng.choice([-1, 1]) * shape * 3e-5
idx = pd.date_range("2024-01-01", periods=n, freq="min")

cfg = pt.make_config(
    "synthetic", "", profile="debug", compute_backend="cpu", standardize="train",
    n_clusters=12, debug_assignment_cap=2_000,
    timeframe_factors={"1m": 1, "5m": 5, "15m": 15, "1h": 60},
    window_lengths={"1m": (30, 60, 120), "5m": (12, 24, 48), "15m": (12, 24), "1h": (8, 12)},
)
base = pt.from_returns(pd.Series(r, index=idx), cfg)
res = pt.run_dictionary(base, cfg, "normprodtw", seed=1, out_dir="runs/synthetic", overwrite=True, verbose=False)

print("dictionary:", res["prototypes"].shape)
print(pt.describe_prototypes(res["prototypes"]))
print(res["occurrences"][["timeframe", "base_start_bar", "pattern_id", "distance", "orientation", "accepted"]].head())
print({k: round(res["metrics"][k], 3) for k in ("A_te", "K_eff_train", "duplicate_rate", "delta")})
print(pt.coverage_table(res["occurrences"], base, "test"))
