"""Shared core for the multiscale Pro-DTW pattern-dictionary experiments.

Ported from ``01_pattern_extraction.ipynb`` (ICAIF'26 version):
  * PatternConfig, data loading, multiscale aggregation, smoothing/resampling,
    vertical canonicalisation, morphology strata, Pro-DTW / DTW matching and
    the CUDA kernels are copied from the original notebook (vectorised where
    the original iterated row by row).
New in this version:
  * a single method registry (proposed, baselines, ablations),
  * batched distance matrices (GPU via CuPy, CPU via Numba with the same maths),
  * Algorithm 1 (sampled k-medoids, Validation threshold, margin rule),
  * k-Shape baseline, surrogate series, evaluation metrics,
  * coverage / tokenisation utilities used by notebooks 04 and 05.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(x=None, **kwargs):
        return x

try:
    import cupy as cp
except Exception:  # pragma: no cover
    cp = None

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator if not (args and callable(args[0])) else args[0]
    prange = range

SPLITS = ("train", "validation", "test")
MORPHOLOGY_BINS = ("monotonic", "single_turn", "multi_turn", "oscillatory")


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
@dataclass
class PatternConfig:
    market: str = "FTSE"
    input_path: str = ""
    return_col: str | None = None          # None -> auto-detect
    date_col: str | None = None
    time_col: str | None = None
    base_minutes: int = 1

    # Default: one scale only (the series as given); windows of several lengths slide over it.
    # Aggregated timeframes are built only when asked for (multiscale=True or your own dict).
    timeframe_factors: dict = field(default_factory=lambda: {"raw": 1})
    window_lengths: dict = field(default_factory=lambda: {"raw": (32, 64, 128, 256)})
    fit_stride_ratio: float = 0.50
    assignment_stride_ratio: float = 0.20
    normalized_length: int = 64
    smoothing_ratio: float = 0.08
    polyorder: int = 2

    train_fraction: float = 0.60
    validation_fraction: float = 0.20

    # standardisation of the input returns
    #   "none"  : use the returns as given (paper setting; data already deseasonalised)
    #   "train" : divide by the std of the Train split only (no look-ahead)
    #   "all"   : divide by the std of the whole series
    standardize: str = "none"
    standardize_center: bool = False   # True -> also subtract the mean (removes drift)

    # dictionary learning
    n_clusters: int = 30
    max_fit_candidates: int = 10_000
    dictionary_max_iter: int = 20
    minimum_dictionary_iter: int = 4
    medoid_candidate_fraction: float = 0.35
    medoid_candidates_min: int = 64
    medoid_candidates_max: int = 256
    medoid_evaluation_fraction: float = 0.80
    medoid_evaluation_min: int = 240
    medoid_evaluation_max: int = 600
    medoid_min_relative_improvement: float = 1e-5
    medoid_polish_rounds: int = 2
    convergence_label_change: float = 0.03
    convergence_relative_loss: float = 0.002
    convergence_patience: int = 5

    # matching (Table 2)
    match_max_iter: int = 10
    match_tol: float = 1e-4
    sakoe_chiba_radius: int = 6
    transform_penalty: float = 0.05     # lambda_s
    rotation_penalty: float = 0.30      # lambda_r
    translation_penalty: float = 0.05   # lambda_t
    path_penalty: float = 0.02          # lambda_pi

    # acceptance
    validation_distance_quantile: float = 0.95
    min_assignment_margin: float = 0.05
    min_recurrence: int = 10
    duplicate_signature_rmse_threshold: float = 0.15
    duplicate_signature_points: int = 16

    compute_backend: str = "auto"       # auto | cpu | gpu
    gpu_pair_batch_size: int = 32_768
    random_state: int = 1
    run_profile: str = "paper"          # debug | compare | paper
    debug_assignment_cap: int = 3_000   # per split, debug only


# Multiscale setting of the paper: labels are observation counts ("1D" = 1,440 one-minute rows).
PAPER_TIMEFRAMES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1D": 1440}
PAPER_WINDOW_LENGTHS = {
    "1m": (30, 60, 120, 240, 480, 960),
    "5m": (12, 24, 48, 96, 192, 384),
    "15m": (12, 24, 48, 96, 192),
    "30m": (12, 24, 48, 96),
    "1h": (12, 24, 48, 96),
    "4h": (8, 16, 32, 64),
    "1D": (8, 16, 32, 64),
}

PROFILES = {
    # quick smoke test
    "debug": dict(max_fit_candidates=900, dictionary_max_iter=3, minimum_dictionary_iter=1,
                  medoid_candidates_min=8, medoid_candidates_max=16,
                  medoid_evaluation_min=20, medoid_evaluation_max=40,
                  medoid_polish_rounds=0, convergence_patience=1, n_clusters=12),
    # lighter medoid search for the many runs of the comparison grid
    "compare": dict(dictionary_max_iter=15, medoid_candidates_min=32, medoid_candidates_max=96,
                    medoid_evaluation_min=120, medoid_evaluation_max=300,
                    medoid_polish_rounds=1, convergence_patience=3),
    # settings of the paper (Table 2)
    "paper": dict(),
}


def make_config(market: str, input_path: str = "", profile: str = "paper",
                multiscale: bool = False, **overrides) -> PatternConfig:
    """Build a PatternConfig.

    multiscale=False (default): no aggregation; windows of ``window_lengths["raw"]`` slide over
    the series as given. multiscale=True: the paper's seven aggregated timeframes (1m ... 1D).
    Passing ``timeframe_factors`` / ``window_lengths`` yourself overrides both.
    """
    cfg = PatternConfig(market=market, input_path=str(input_path), run_profile=profile)
    cfg = replace(cfg, **PROFILES[profile])
    if multiscale:
        cfg = replace(cfg, timeframe_factors=dict(PAPER_TIMEFRAMES),
                      window_lengths=dict(PAPER_WINDOW_LENGTHS))
    if overrides:
        cfg = replace(cfg, **overrides)
    missing = [tf for tf in cfg.timeframe_factors if tf not in cfg.window_lengths]
    if missing:
        raise ValueError(f"window_lengths has no entry for timeframe(s) {missing}")
    return cfg


# ---------------------------------------------------------------------------
# 2. Methods (proposed / baselines / ablations)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MethodSpec:
    name: str
    kernel: str = "prodtw"          # prodtw | dtw | sbd
    znorm: bool = False             # z-normalise y before matching
    allow_inversion: bool = True    # min over o in {-1,+1}
    canonicalize: bool = True       # canonicalise fit candidates (mirror images share an ID)
    stratified: bool = True         # stratified reservoir sampling of fit candidates
    radius: int | None = None       # None -> cfg.sakoe_chiba_radius
    regularize: bool = True         # False -> all lambda = 0
    centroid: bool = False          # True -> synthesized centroids (k-Shape); False -> observed medoids
    description: str = ""


METHODS: dict[str, MethodSpec] = {s.name: s for s in [
    MethodSpec("normprodtw", "prodtw", znorm=True,
               description="normProDTW (Tamura & Maskawa, arXiv:2611.39245): amplitude normalisation "
                           "+ regularised Procrustes-DTW + inversion"),
    MethodSpec("zprodtw_inv", "prodtw", znorm=True, description="Same as normprodtw (earlier name)"),
    MethodSpec("prodtw", "prodtw", description="Regularised Procrustes-DTW + inversion, no amplitude normalisation"),
    # baselines
    MethodSpec("dtw", "dtw", allow_inversion=False, canonicalize=False,
               description="Paper baseline: DTW with Sakoe-Chiba band, no inversion"),
    MethodSpec("dtw_inv", "dtw", description="DTW + the same inversion canonicalisation"),
    MethodSpec("zdtw_inv", "dtw", znorm=True,
               description="z-normalised DTW + inversion (amplitude-invariant baseline)"),
    MethodSpec("zeuclid_inv", "dtw", znorm=True, radius=0,
               description="z-normalised Euclidean + inversion"),
    MethodSpec("kshape", "sbd", znorm=True, centroid=True, description="k-Shape (SBD centroids) + inversion"),
    MethodSpec("zsbd_inv", "sbd", znorm=True,
               description="SBD of k-Shape on z-normalised curves + inversion, k-medoids (observed curves)"),
    # ablations of the proposed method
    MethodSpec("prodtw_noreg", "prodtw", regularize=False, description="Ablation: no regularisation"),
    MethodSpec("prodtw_noinv", "prodtw", allow_inversion=False, canonicalize=False,
               description="Ablation: no inversion"),
    MethodSpec("prodtw_nostrat", "prodtw", stratified=False,
               description="Ablation: uniform (non-stratified) candidate sampling"),
    MethodSpec("procrustes_only", "prodtw", radius=0,
               description="Ablation: Procrustes without time warping (radius 0)"),
]}


# ---------------------------------------------------------------------------
# 3. Data loading, splits, surrogates
# ---------------------------------------------------------------------------
def load_market_data(cfg: PatternConfig) -> pd.DataFrame:
    raw = pd.read_csv(cfg.input_path)
    col = cfg.return_col
    if col is None or col not in raw.columns:
        for guess in ("logreturn", "log_return", "x", "r", "return"):
            if guess in raw.columns:
                col = guess
                break
        else:
            numeric = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])
                       and c not in {cfg.date_col, cfg.time_col, "date", "time"}]
            col = numeric[-1]
    dates = raw[cfg.date_col].astype(str) if (cfg.date_col and cfg.date_col in raw.columns) else None
    frame = _frame_from_returns(pd.to_numeric(raw[col], errors="coerce"), cfg, dates)
    frame.attrs["return_col"] = col
    return frame


def from_returns(returns, cfg: PatternConfig | None = None, **overrides) -> pd.DataFrame:
    """Build the base frame from a 1-D numpy array or pandas Series of log returns.

    A Series with a DatetimeIndex keeps its timestamps in the ``timestamp`` column.
    ``cfg`` defaults to ``make_config("series", "")``; keyword overrides are applied to it.
    """
    cfg = cfg if cfg is not None else make_config("series", "")
    if overrides:
        cfg = replace(cfg, **overrides)
    if isinstance(returns, pd.DataFrame):
        if returns.shape[1] != 1:
            raise ValueError("pass a single column of returns")
        returns = returns.iloc[:, 0]
    values = pd.Series(np.asarray(returns, dtype=float).ravel())
    frame = _frame_from_returns(values, cfg, None)
    if isinstance(returns, pd.Series) and isinstance(returns.index, pd.DatetimeIndex):
        frame["timestamp"] = returns.index.to_numpy()
    frame.attrs["return_col"] = getattr(returns, "name", None)
    return frame


def _frame_from_returns(values: pd.Series, cfg: PatternConfig, dates=None) -> pd.DataFrame:
    frame = pd.DataFrame({"source_row": np.arange(len(values), dtype=np.int64)})
    frame["log_return"] = values.to_numpy(dtype=float)
    if dates is not None:
        frame["date"] = np.asarray(dates)
    frame["bar_id"] = np.arange(len(frame), dtype=np.int64)
    frame["is_valid"] = np.isfinite(frame["log_return"].to_numpy())
    frame = assign_splits(frame, cfg)
    frame = standardize_returns(frame, cfg)
    frame["log_price"] = frame["log_return"].where(frame["is_valid"], 0.0).cumsum()
    return frame


def standardize_returns(frame: pd.DataFrame, cfg: PatternConfig) -> pd.DataFrame:
    """Scale returns as set by ``cfg.standardize``; the fitted mean/std go to frame.attrs."""
    mode = cfg.standardize
    if mode in (None, False, "none"):
        frame.attrs["standardization"] = {"mode": "none", "mean": 0.0, "std": 1.0}
        return frame
    if mode not in ("train", "all"):
        raise ValueError(f"standardize must be 'none', 'train' or 'all', got {mode!r}")
    ref = frame["is_valid"] & ((frame["data_split"] == "train") if mode == "train" else True)
    x = frame.loc[ref, "log_return"].to_numpy(dtype=float)
    mu = float(x.mean()) if cfg.standardize_center else 0.0
    sd = float(x.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("cannot standardise: zero or undefined standard deviation")
    frame["log_return"] = (frame["log_return"] - mu) / sd
    frame.attrs["standardization"] = {"mode": mode, "center": cfg.standardize_center,
                                      "mean": mu, "std": sd}
    return frame


def assign_splits(frame: pd.DataFrame, cfg: PatternConfig) -> pd.DataFrame:
    n = len(frame)
    t_end = int(n * cfg.train_fraction)
    v_end = int(n * (cfg.train_fraction + cfg.validation_fraction))
    bar = np.arange(n)
    frame["data_split"] = np.where(bar < t_end, "train", np.where(bar < v_end, "validation", "test"))
    return frame


def make_surrogate(base: pd.DataFrame, kind: str, seed: int = 0) -> pd.DataFrame:
    """Null-model series with the same length, split boundaries and marginal scale.

    shuffle : random permutation (keeps the heavy-tailed marginal, destroys all dependence)
    phase   : amplitude-adjusted phase randomisation (keeps marginal + linear autocorrelation)
    gauss   : i.i.d. Gaussian with the same mean / std
    """
    rng = np.random.default_rng(seed)
    r = base["log_return"].to_numpy(dtype=float).copy()
    ok = np.isfinite(r)
    x = r[ok]
    if kind == "shuffle":
        y = rng.permutation(x)
    elif kind == "gauss":
        y = rng.normal(x.mean(), x.std(), size=len(x))
    elif kind == "phase":
        n = len(x)
        gauss = np.sort(rng.normal(size=n))[np.argsort(np.argsort(x))]   # AAFT step 1
        f = np.fft.rfft(gauss)
        phases = rng.uniform(0, 2 * np.pi, len(f))
        phases[0] = 0.0
        if n % 2 == 0:
            phases[-1] = 0.0
        g = np.fft.irfft(np.abs(f) * np.exp(1j * phases), n)
        y = np.sort(x)[np.argsort(np.argsort(g))]                          # rank re-map
    else:
        raise ValueError(kind)
    r[ok] = y
    out = base.copy()
    out["log_return"] = r
    out["log_price"] = out["log_return"].where(out["is_valid"], 0.0).cumsum()
    return out


def summary_statistics(base: pd.DataFrame) -> dict:
    from scipy import stats
    x = base.loc[base["is_valid"], "log_return"].to_numpy()
    return {"Observations": len(x), "Mean": x.mean(), "Std. dev.": x.std(ddof=1),
            "Skewness": stats.skew(x), "Excess kurtosis": stats.kurtosis(x)}


# ---------------------------------------------------------------------------
# 4. Multiscale aggregation and candidate curves
# ---------------------------------------------------------------------------
def aggregate_timeframe(base: pd.DataFrame, timeframe: str, factor: int) -> pd.DataFrame:
    group = base["bar_id"].to_numpy() // factor
    g = base.assign(group_id=group).groupby("group_id", sort=True)
    out = g.agg(base_start_bar=("bar_id", "min"), base_end_bar=("bar_id", "max"),
                n_rows=("bar_id", "size"), n_valid=("is_valid", "sum"),
                log_return=("log_return", "sum"), data_split=("data_split", "last"),
                first_split=("data_split", "first")).reset_index(drop=True)
    ok = (out["n_rows"] == factor) & (out["n_valid"] == out["n_rows"]) & (out["data_split"] == out["first_split"])
    out.loc[~ok, "log_return"] = np.nan
    out["timeframe"] = timeframe
    out["scale_bar_id"] = np.arange(len(out), dtype=np.int64)
    return out.drop(columns="first_split")


def build_multiscale(base: pd.DataFrame, cfg: PatternConfig) -> dict[str, pd.DataFrame]:
    return {tf: aggregate_timeframe(base, tf, f) for tf, f in cfg.timeframe_factors.items()}


def _smoothing_width(n: int, ratio: float, polyorder: int) -> int | None:
    if n < 7 or ratio <= 0:
        return None
    width = max(polyorder + 3, int(round(n * ratio)))
    if width % 2 == 0:
        width += 1
    if width >= n:
        width = n - 1 if n % 2 == 0 else n - 2
    if width <= polyorder or width < 3:
        return None
    return width


def preprocess_windows(windows: np.ndarray, cfg: PatternConfig) -> np.ndarray:
    """(n, L) returns -> (n, M) cumulative, smoothed, resampled shapes starting at 0."""
    n, L = windows.shape
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(windows, axis=1)], axis=1)
    width = _smoothing_width(L + 1, cfg.smoothing_ratio, cfg.polyorder)
    if width is not None:
        cum = savgol_filter(cum, window_length=width, polyorder=cfg.polyorder, axis=1)
    pos = np.linspace(0.0, L, cfg.normalized_length)
    i0 = np.clip(np.floor(pos).astype(int), 0, L)
    i1 = np.clip(i0 + 1, 0, L)
    w = pos - i0
    shape = cum[:, i0] * (1 - w) + cum[:, i1] * w
    return shape - shape[:, :1]


def build_candidates(scales: dict, cfg: PatternConfig, stride_ratio: float,
                     split: str | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """All sliding-window candidates; windows crossing a split boundary are dropped."""
    shapes, metas = [], []
    split_code = {s: i for i, s in enumerate(SPLITS)}
    for tf, sf in scales.items():
        r = sf["log_return"].to_numpy(dtype=float)
        sc = sf["data_split"].map(split_code).to_numpy()
        bs, be = sf["base_start_bar"].to_numpy(), sf["base_end_bar"].to_numpy()
        factor = cfg.timeframe_factors[tf]
        for L in cfg.window_lengths[tf]:
            if len(r) < L:
                continue
            stride = max(1, int(round(L * stride_ratio)))
            starts = np.arange(0, len(r) - L + 1, stride)
            idx = starts[:, None] + np.arange(L)[None, :]
            W = r[idx]
            S = sc[idx]
            keep = np.isfinite(W).all(1) & (S == S[:, :1]).all(1)
            keep &= np.nan_to_num(W).std(1) > 1e-12
            if split is not None:
                keep &= S[:, 0] == split_code[split]
            if not keep.any():
                continue
            st = starts[keep]
            shapes.append(preprocess_windows(W[keep], cfg).astype(np.float32))
            metas.append(pd.DataFrame({
                "market": cfg.market, "data_split": np.array(SPLITS)[S[keep, 0]],
                "timeframe": tf, "timeframe_factor": factor, "window_length_bars": L,
                "window_minutes": L * factor * cfg.base_minutes,
                "scale_start_bar": st, "scale_end_bar": st + L - 1,
                "base_start_bar": bs[st], "base_end_bar": be[st + L - 1],
            }))
    meta = pd.concat(metas, ignore_index=True)
    return np.concatenate(shapes), meta


def canonicalize_shapes(shapes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vertical canonicalisation: endpoint sign if |end| >= 20% of max |y|, else signed area."""
    s = shapes - shapes[:, :1]
    amp = np.maximum(np.abs(s).max(1), 1e-12)
    end = s[:, -1]
    area = np.trapezoid(s, axis=1) if hasattr(np, "trapezoid") else np.trapz(s, axis=1)
    score = np.where(np.abs(end) >= 0.20 * amp, end, area)
    o = np.where(score < 0, -1, 1).astype(np.int8)
    return (s * o[:, None]).astype(np.float32), o


@njit(cache=True)
def _morphology_row(y):
    m = y.shape[0]
    delta = np.empty(m - 1)
    for t in range(m - 1):
        delta[t] = y[t + 1] - y[t]
    thr = max(np.std(delta) * 0.15, 1e-12)
    prev = 0
    turns = 0
    tv = 0.0
    for t in range(m - 1):
        tv += abs(delta[t])
        s = 1 if delta[t] > thr else (-1 if delta[t] < -thr else 0)
        if s != 0:
            if prev != 0 and s != prev:
                turns += 1
            prev = s
    disp = abs(y[m - 1] - y[0])
    amp = max(y.max() - y.min(), 1e-12)
    tort = tv / max(disp, 0.15 * amp, 1e-12)
    if turns <= 1 and tort <= 1.5:
        cls = 0
    elif turns <= 2:
        cls = 1
    elif turns <= 4:
        cls = 2
    else:
        cls = 3
    return cls, turns, tort


@njit(cache=True, parallel=True)
def _morphology_batch(shapes):
    n = shapes.shape[0]
    cls = np.empty(n, np.int64)
    turns = np.empty(n, np.int64)
    tort = np.empty(n)
    for i in prange(n):
        c, t, q = _morphology_row(shapes[i].astype(np.float64))
        cls[i] = c
        turns[i] = t
        tort[i] = q
    return cls, turns, tort


def morphology(shapes: np.ndarray) -> pd.DataFrame:
    c, t, q = _morphology_batch(np.ascontiguousarray(shapes, dtype=np.float64))
    return pd.DataFrame({"morphology": np.array(MORPHOLOGY_BINS)[c], "turning_points": t, "tortuosity": q})


def collect_fit_candidates(scales: dict, cfg: PatternConfig, spec: MethodSpec,
                           seed: int | None = None):
    """Train-only fit pool. Stratified: equal cap per (timeframe x morphology)."""
    rng = np.random.default_rng(cfg.random_state if seed is None else seed)
    shapes, meta = build_candidates(scales, cfg, cfg.fit_stride_ratio, split="train")
    canon, o = canonicalize_shapes(shapes)
    feats = morphology(canon)
    meta = pd.concat([meta, feats], axis=1)
    meta["canonicalization_orientation"] = o
    use = canon if spec.canonicalize else shapes.astype(np.float32)
    if spec.stratified:
        cap = max(1, math.ceil(cfg.max_fit_candidates / (len(scales) * len(MORPHOLOGY_BINS))))
        keep = []
        for _, idx in meta.groupby(["timeframe", "morphology"]).indices.items():
            keep.append(idx if len(idx) <= cap else rng.choice(idx, cap, replace=False))
        keep = np.sort(np.concatenate(keep))
    else:
        n_target = min(len(meta), cfg.max_fit_candidates)
        keep = np.sort(rng.choice(len(meta), n_target, replace=False))
    if cfg.run_profile == "debug" and len(keep) > cfg.max_fit_candidates:
        keep = np.sort(rng.choice(keep, cfg.max_fit_candidates, replace=False))
    return use[keep], meta.iloc[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Distance kernels (CUDA copied from the original notebook; Numba mirrors it)
# ---------------------------------------------------------------------------
_PRODTW_CUDA_SOURCE = r"""
#define MAX_L 64
#define STRIDE 65
#define MAX_PATH 128

extern "C" __global__
void prodtw_pairs(
    const float* shapes, const float* prototypes, float* output,
    const int n_pairs, const int length, const int radius, const int max_iter,
    const float tolerance, const float transform_penalty, const float path_penalty,
    const float rotation_penalty, const float translation_penalty,
    const int allow_inversion
) {
    const int pair = blockIdx.x;
    const int tid = threadIdx.x;
    if (pair >= n_pairs || length > MAX_L) return;

    __shared__ float dp[STRIDE * STRIDE];
    __shared__ signed char parent[STRIDE * STRIDE];
    __shared__ float transformed_x[MAX_L];
    __shared__ float transformed_y[MAX_L];
    __shared__ int path_i[MAX_PATH];
    __shared__ int path_j[MAX_PATH];
    __shared__ int path_length;
    __shared__ int stop_iteration;
    __shared__ float state[16];
    __shared__ float best[8];

    if (tid < 8) best[tid] = (tid == 0) ? 1.0e30f : 0.0f;
    __syncthreads();

    const int orientation_count = allow_inversion ? 2 : 1;
    for (int oi = 0; oi < orientation_count; ++oi) {
        const float orientation = allow_inversion ? ((oi == 0) ? -1.0f : 1.0f) : 1.0f;
        if (tid == 0) {
            state[0] = 1.0f; state[1] = 0.0f; state[2] = 1.0f; state[3] = 0.0f;
            state[4] = 0.0f; state[5] = 0.0f; state[6] = 1.0e30f; state[7] = 1.0e30f;
            stop_iteration = 0;
        }
        __syncthreads();

        for (int iteration = 0; iteration < max_iter; ++iteration) {
            if (tid < length) {
                const float px = (float)tid / (float)(length - 1);
                const float py = orientation * prototypes[pair * length + tid];
                transformed_x[tid] = state[0] * (px * state[2] - py * state[3]) + state[4];
                transformed_y[tid] = state[0] * (px * state[3] + py * state[2]) + state[5];
            }
            for (int index = tid; index < STRIDE * STRIDE; index += blockDim.x) {
                dp[index] = 1.0e30f;
                parent[index] = -1;
            }
            if (tid == 0) dp[0] = 0.0f;
            __syncthreads();

            for (int diagonal = 2; diagonal <= 2 * length; ++diagonal) {
                const int i = tid + 1;
                const int j = diagonal - i;
                if (i <= length && j >= 1 && j <= length
                    && (i - j) <= radius && (j - i) <= radius) {
                    const float ox = (float)(i - 1) / (float)(length - 1);
                    const float oy = shapes[pair * length + i - 1];
                    const float dx = ox - transformed_x[j - 1];
                    const float dy = oy - transformed_y[j - 1];
                    const float diagonal_offset = (float)(i - j) / (float)(length - 1);
                    const float local = dx * dx + dy * dy
                        + path_penalty * diagonal_offset * diagonal_offset;
                    float candidate = dp[(i - 1) * STRIDE + (j - 1)];
                    signed char move = 0;
                    const float up = dp[(i - 1) * STRIDE + j];
                    const float left = dp[i * STRIDE + (j - 1)];
                    if (up < candidate) { candidate = up; move = 1; }
                    if (left < candidate) { candidate = left; move = 2; }
                    dp[i * STRIDE + j] = local + candidate;
                    parent[i * STRIDE + j] = move;
                }
                __syncthreads();
            }

            if (tid == 0) {
                int i = length, j = length, count = 0;
                while (i > 0 && j > 0 && count < MAX_PATH) {
                    path_i[count] = i - 1;
                    path_j[count] = j - 1;
                    ++count;
                    const signed char move = parent[i * STRIDE + j];
                    if (move == 0) { --i; --j; }
                    else if (move == 1) { --i; }
                    else { --j; }
                }
                path_length = count;

                float src_mean_x = 0.0f, src_mean_y = 0.0f;
                float tgt_mean_x = 0.0f, tgt_mean_y = 0.0f;
                for (int q = 0; q < count; ++q) {
                    const int si = path_j[q], ti = path_i[q];
                    src_mean_x += (float)si / (float)(length - 1);
                    src_mean_y += orientation * prototypes[pair * length + si];
                    tgt_mean_x += (float)ti / (float)(length - 1);
                    tgt_mean_y += shapes[pair * length + ti];
                }
                const float inverse_count = 1.0f / (float)count;
                src_mean_x *= inverse_count; src_mean_y *= inverse_count;
                tgt_mean_x *= inverse_count; tgt_mean_y *= inverse_count;

                float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f, src_ss = 0.0f;
                for (int q = 0; q < count; ++q) {
                    const int si = path_j[q], ti = path_i[q];
                    const float sx = (float)si / (float)(length - 1) - src_mean_x;
                    const float sy = orientation * prototypes[pair * length + si] - src_mean_y;
                    const float tx = (float)ti / (float)(length - 1) - tgt_mean_x;
                    const float ty = shapes[pair * length + ti] - tgt_mean_y;
                    c00 += sx * tx; c01 += sx * ty;
                    c10 += sy * tx; c11 += sy * ty;
                    src_ss += sx * sx + sy * sy;
                }
                const float rot_u = c00 + c11;
                const float rot_v = c01 - c10;
                const float rot_norm = fmaxf(sqrtf(rot_u * rot_u + rot_v * rot_v), 1.0e-12f);
                float c = rot_u / rot_norm;
                float s = rot_v / rot_norm;
                float rotated_dot = 0.0f;
                for (int q = 0; q < count; ++q) {
                    const int si = path_j[q], ti = path_i[q];
                    const float sx = (float)si / (float)(length - 1) - src_mean_x;
                    const float sy = orientation * prototypes[pair * length + si] - src_mean_y;
                    const float tx = (float)ti / (float)(length - 1) - tgt_mean_x;
                    const float ty = shapes[pair * length + ti] - tgt_mean_y;
                    rotated_dot += (sx * c - sy * s) * tx + (sx * s + sy * c) * ty;
                }
                const float rho_raw = fmaxf(rotated_dot / fmaxf(src_ss, 1.0e-12f), 1.0e-6f);
                const float rho = expf(logf(rho_raw) / (1.0f + transform_penalty));
                const float phi = atan2f(s, c) / (1.0f + rotation_penalty);
                c = cosf(phi); s = sinf(phi);
                const float rotated_mean_x = src_mean_x * c - src_mean_y * s;
                const float rotated_mean_y = src_mean_x * s + src_mean_y * c;
                const float bx = (tgt_mean_x - rho * rotated_mean_x) / (1.0f + translation_penalty);
                const float by = (tgt_mean_y - rho * rotated_mean_y) / (1.0f + translation_penalty);

                float residual_sum = 0.0f;
                for (int q = 0; q < count; ++q) {
                    const int si = path_j[q], ti = path_i[q];
                    const float sx = (float)si / (float)(length - 1);
                    const float sy = orientation * prototypes[pair * length + si];
                    const float fitted_x = rho * (sx * c - sy * s) + bx;
                    const float fitted_y = rho * (sx * s + sy * c) + by;
                    const float rx = (float)ti / (float)(length - 1) - fitted_x;
                    const float ry = shapes[pair * length + ti] - fitted_y;
                    residual_sum += rx * rx + ry * ry;
                }
                const float log_rho = logf(fmaxf(rho, 1.0e-12f));
                const float loss = residual_sum * inverse_count
                    + transform_penalty * log_rho * log_rho
                    + rotation_penalty * phi * phi
                    + translation_penalty * (bx * bx + by * by);
                const float previous = state[6];
                state[0] = rho; state[1] = phi; state[2] = c; state[3] = s;
                state[4] = bx; state[5] = by; state[7] = loss;
                stop_iteration = (previous < 1.0e29f)
                    && fabsf(previous - loss) <= tolerance * fmaxf(1.0f, fabsf(previous));
                state[6] = loss;
            }
            __syncthreads();
            if (stop_iteration) break;
        }

        if (tid == 0) {
            float residual_mean = 0.0f, residual_square = 0.0f;
            for (int q = 0; q < path_length; ++q) {
                const int si = path_j[q], ti = path_i[q];
                const float sx = (float)si / (float)(length - 1);
                const float sy = orientation * prototypes[pair * length + si];
                const float fitted_y = state[0] * (sx * state[3] + sy * state[2]) + state[5];
                const float residual_y = shapes[pair * length + ti] - fitted_y;
                residual_mean += residual_y;
                residual_square += residual_y * residual_y;
            }
            residual_mean /= (float)path_length;
            const float residual_std = sqrtf(fmaxf(
                residual_square / (float)path_length - residual_mean * residual_mean, 0.0f));
            float warp = 0.0f;
            for (int i = 0; i < length; ++i) {
                float sum_j = 0.0f; int count_j = 0;
                for (int q = 0; q < path_length; ++q) {
                    if (path_i[q] == i) { sum_j += (float)path_j[q]; ++count_j; }
                }
                const float gamma = (sum_j / (float)count_j) / (float)(length - 1);
                const float delta = gamma - (float)i / (float)(length - 1);
                warp += delta * delta;
            }
            warp /= (float)length;
            const float distance = sqrtf(fmaxf(state[7], 0.0f));
            if (distance < best[0]) {
                best[0] = distance; best[1] = orientation; best[2] = state[0];
                best[3] = state[1]; best[4] = state[4]; best[5] = state[5];
                best[6] = residual_std; best[7] = warp;
            }
        }
        __syncthreads();
    }
    if (tid < 8) output[pair * 8 + tid] = best[tid];
}
"""

_DTW_CUDA_SOURCE = r"""
#define MAX_L 64
#define STRIDE 65
#define MAX_PATH 128

extern "C" __global__
void dtw_pairs(
    const float* shapes, const float* prototypes, float* output,
    const int n_pairs, const int length, const int radius,
    const float path_penalty, const int allow_inversion
) {
    const int pair = blockIdx.x;
    const int tid = threadIdx.x;
    if (pair >= n_pairs || length > MAX_L) return;

    __shared__ float dp[STRIDE * STRIDE];
    __shared__ signed char parent[STRIDE * STRIDE];
    __shared__ int path_i[MAX_PATH];
    __shared__ int path_j[MAX_PATH];
    __shared__ float best[8];

    if (tid < 8) best[tid] = (tid == 0) ? 1.0e30f : 0.0f;
    __syncthreads();

    const int orientation_count = allow_inversion ? 2 : 1;
    for (int oi = 0; oi < orientation_count; ++oi) {
        const float orientation = allow_inversion ? ((oi == 0) ? -1.0f : 1.0f) : 1.0f;
        for (int index = tid; index < STRIDE * STRIDE; index += blockDim.x) {
            dp[index] = 1.0e30f;
            parent[index] = -1;
        }
        if (tid == 0) dp[0] = 0.0f;
        __syncthreads();

        for (int diagonal = 2; diagonal <= 2 * length; ++diagonal) {
            const int i = tid + 1;
            const int j = diagonal - i;
            if (i <= length && j >= 1 && j <= length
                && (i - j) <= radius && (j - i) <= radius) {
                const float ox = (float)(i - 1) / (float)(length - 1);
                const float px = (float)(j - 1) / (float)(length - 1);
                const float oy = shapes[pair * length + i - 1];
                const float py = orientation * prototypes[pair * length + j - 1];
                const float dx = ox - px;
                const float dy = oy - py;
                const float diagonal_offset = (float)(i - j) / (float)(length - 1);
                const float local = dx * dx + dy * dy
                    + path_penalty * diagonal_offset * diagonal_offset;
                float candidate = dp[(i - 1) * STRIDE + (j - 1)];
                signed char move = 0;
                const float up = dp[(i - 1) * STRIDE + j];
                const float left = dp[i * STRIDE + (j - 1)];
                if (up < candidate) { candidate = up; move = 1; }
                if (left < candidate) { candidate = left; move = 2; }
                dp[i * STRIDE + j] = local + candidate;
                parent[i * STRIDE + j] = move;
            }
            __syncthreads();
        }

        if (tid == 0) {
            int i = length, j = length, count = 0;
            while (i > 0 && j > 0 && count < MAX_PATH) {
                path_i[count] = i - 1;
                path_j[count] = j - 1;
                ++count;
                const signed char move = parent[i * STRIDE + j];
                if (move == 0) { --i; --j; }
                else if (move == 1) { --i; }
                else { --j; }
            }
            float residual_mean = 0.0f, residual_square = 0.0f, warp = 0.0f;
            for (int q = 0; q < count; ++q) {
                const int si = path_j[q], ti = path_i[q];
                const float residual = shapes[pair * length + ti]
                    - orientation * prototypes[pair * length + si];
                residual_mean += residual;
                residual_square += residual * residual;
                const float delta = (float)(ti - si);
                warp += delta * delta;
            }
            const float inverse_count = 1.0f / (float)count;
            residual_mean *= inverse_count;
            const float residual_std = sqrtf(fmaxf(
                residual_square * inverse_count - residual_mean * residual_mean, 0.0f));
            warp *= inverse_count;
            const float distance = sqrtf(fmaxf(dp[length * STRIDE + length] * inverse_count, 0.0f));
            if (distance < best[0]) {
                best[0] = distance; best[1] = orientation; best[2] = 1.0f; best[3] = 0.0f;
                best[4] = 0.0f; best[5] = 0.0f; best[6] = residual_std; best[7] = warp;
            }
        }
        __syncthreads();
    }
    if (tid < 8) output[pair * 8 + tid] = best[tid];
}
"""


@njit(cache=True)
def _band_dtw(ox, oy, tx, ty, radius, path_penalty, dp, parent, pi, pj):
    L = ox.shape[0]
    for a in range(L + 1):
        for b in range(L + 1):
            dp[a, b] = 1e30
            parent[a, b] = -1
    dp[0, 0] = 0.0
    for i in range(1, L + 1):
        for j in range(max(1, i - radius), min(L, i + radius) + 1):
            dx = ox[i - 1] - tx[j - 1]
            dy = oy[i - 1] - ty[j - 1]
            off = (i - j) / (L - 1)
            local = dx * dx + dy * dy + path_penalty * off * off
            cand = dp[i - 1, j - 1]
            mv = 0
            if dp[i - 1, j] < cand:
                cand = dp[i - 1, j]
                mv = 1
            if dp[i, j - 1] < cand:
                cand = dp[i, j - 1]
                mv = 2
            dp[i, j] = local + cand
            parent[i, j] = mv
    i, j, cnt = L, L, 0
    while i > 0 and j > 0 and cnt < 2 * L:
        pi[cnt] = i - 1
        pj[cnt] = j - 1
        cnt += 1
        mv = parent[i, j]
        if mv == 0:
            i -= 1
            j -= 1
        elif mv == 1:
            i -= 1
        else:
            j -= 1
    return cnt


@njit(cache=True)
def _prodtw_pair(shape, proto, radius, max_iter, tol, lam_s, lam_pi, lam_r, lam_t, allow_inv, out):
    L = shape.shape[0]
    ox = np.empty(L)
    for t in range(L):
        ox[t] = t / (L - 1)
    oy = shape.astype(np.float64)
    tx = np.empty(L)
    ty = np.empty(L)
    dp = np.empty((L + 1, L + 1))
    parent = np.empty((L + 1, L + 1), np.int8)
    pi = np.empty(2 * L, np.int64)
    pj = np.empty(2 * L, np.int64)
    out[0] = 1e30
    n_or = 2 if allow_inv else 1
    for oi in range(n_or):
        o = (-1.0 if oi == 0 else 1.0) if allow_inv else 1.0
        py = o * proto.astype(np.float64)
        rho, phi, c, s, bx, by = 1.0, 0.0, 1.0, 0.0, 0.0, 0.0
        prev = 1e30
        loss = 1e30
        cnt = 0
        for it in range(max_iter):
            for t in range(L):
                tx[t] = rho * (ox[t] * c - py[t] * s) + bx
                ty[t] = rho * (ox[t] * s + py[t] * c) + by
            cnt = _band_dtw(ox, oy, tx, ty, radius, lam_pi, dp, parent, pi, pj)
            smx = smy = tmx = tmy = 0.0
            for q in range(cnt):
                smx += ox[pj[q]]
                smy += py[pj[q]]
                tmx += ox[pi[q]]
                tmy += oy[pi[q]]
            smx /= cnt
            smy /= cnt
            tmx /= cnt
            tmy /= cnt
            c00 = c01 = c10 = c11 = ss = 0.0
            for q in range(cnt):
                sx = ox[pj[q]] - smx
                sy = py[pj[q]] - smy
                qx = ox[pi[q]] - tmx
                qy = oy[pi[q]] - tmy
                c00 += sx * qx
                c01 += sx * qy
                c10 += sy * qx
                c11 += sy * qy
                ss += sx * sx + sy * sy
            ru = c00 + c11
            rv = c01 - c10
            rn = max(math.sqrt(ru * ru + rv * rv), 1e-12)
            cc = ru / rn
            sn = rv / rn
            dot = 0.0
            for q in range(cnt):
                sx = ox[pj[q]] - smx
                sy = py[pj[q]] - smy
                qx = ox[pi[q]] - tmx
                qy = oy[pi[q]] - tmy
                dot += (sx * cc - sy * sn) * qx + (sx * sn + sy * cc) * qy
            rho_raw = max(dot / max(ss, 1e-12), 1e-6)
            rho = math.exp(math.log(rho_raw) / (1.0 + lam_s))
            phi = math.atan2(sn, cc) / (1.0 + lam_r)
            c = math.cos(phi)
            s = math.sin(phi)
            rmx = smx * c - smy * s
            rmy = smx * s + smy * c
            bx = (tmx - rho * rmx) / (1.0 + lam_t)
            by = (tmy - rho * rmy) / (1.0 + lam_t)
            res = 0.0
            for q in range(cnt):
                fx = rho * (ox[pj[q]] * c - py[pj[q]] * s) + bx
                fy = rho * (ox[pj[q]] * s + py[pj[q]] * c) + by
                res += (ox[pi[q]] - fx) ** 2 + (oy[pi[q]] - fy) ** 2
            lr = math.log(max(rho, 1e-12))
            loss = res / cnt + lam_s * lr * lr + lam_r * phi * phi + lam_t * (bx * bx + by * by)
            stop = prev < 1e29 and abs(prev - loss) <= tol * max(1.0, abs(prev))
            prev = loss
            if stop:
                break
        rm = rs = 0.0
        for q in range(cnt):
            fy = rho * (ox[pj[q]] * s + py[pj[q]] * c) + by
            r = oy[pi[q]] - fy
            rm += r
            rs += r * r
        rm /= cnt
        rstd = math.sqrt(max(rs / cnt - rm * rm, 0.0))
        warp = 0.0
        for i in range(L):
            sj = 0.0
            nj = 0
            for q in range(cnt):
                if pi[q] == i:
                    sj += pj[q]
                    nj += 1
            g = (sj / nj) / (L - 1)
            warp += (g - i / (L - 1)) ** 2
        warp /= L
        dist = math.sqrt(max(loss, 0.0))
        if dist < out[0]:
            out[0] = dist
            out[1] = o
            out[2] = rho
            out[3] = phi
            out[4] = bx
            out[5] = by
            out[6] = rstd
            out[7] = warp


@njit(cache=True)
def _dtw_pair(shape, proto, radius, lam_pi, allow_inv, out):
    L = shape.shape[0]
    ox = np.empty(L)
    for t in range(L):
        ox[t] = t / (L - 1)
    oy = shape.astype(np.float64)
    dp = np.empty((L + 1, L + 1))
    parent = np.empty((L + 1, L + 1), np.int8)
    pi = np.empty(2 * L, np.int64)
    pj = np.empty(2 * L, np.int64)
    out[0] = 1e30
    n_or = 2 if allow_inv else 1
    for oi in range(n_or):
        o = (-1.0 if oi == 0 else 1.0) if allow_inv else 1.0
        py = o * proto.astype(np.float64)
        cnt = _band_dtw(ox, oy, ox, py, radius, lam_pi, dp, parent, pi, pj)
        rm = rs = w = 0.0
        for q in range(cnt):
            r = oy[pi[q]] - py[pj[q]]
            rm += r
            rs += r * r
            w += (pi[q] - pj[q]) ** 2
        rm /= cnt
        dist = math.sqrt(max(dp[L, L] / cnt, 0.0))
        if dist < out[0]:
            out[0] = dist
            out[1] = o
            out[2] = 1.0
            out[3] = 0.0
            out[4] = 0.0
            out[5] = 0.0
            out[6] = math.sqrt(max(rs / cnt - rm * rm, 0.0))
            out[7] = w / cnt


@njit(cache=True, parallel=True)
def _prodtw_batch_cpu(X, P, radius, max_iter, tol, lam_s, lam_pi, lam_r, lam_t, allow_inv):
    n = X.shape[0]
    out = np.empty((n, 8))
    for k in prange(n):
        _prodtw_pair(X[k], P[k], radius, max_iter, tol, lam_s, lam_pi, lam_r, lam_t, allow_inv, out[k])
    return out


@njit(cache=True, parallel=True)
def _dtw_batch_cpu(X, P, radius, lam_pi, allow_inv):
    n = X.shape[0]
    out = np.empty((n, 8))
    for k in prange(n):
        _dtw_pair(X[k], P[k], radius, lam_pi, allow_inv, out[k])
    return out


def znormalize(shapes: np.ndarray) -> np.ndarray:
    s = shapes - shapes.mean(1, keepdims=True)
    return (s / np.maximum(s.std(1, keepdims=True), 1e-8)).astype(np.float32)


def _sbd_pairs(X: np.ndarray, P: np.ndarray, allow_inv: bool, use_gpu: bool = False,
               chunk: int = 262_144) -> np.ndarray:
    """Shape-based distance (k-Shape). Output columns follow the kernel layout.
    Column 4 holds the lag of the best cross-correlation for the chosen orientation:
    window[t] ~ o * prototype[t - lag]."""
    n, L = X.shape
    out = np.zeros((n, 8), np.float32)
    if n == 0:
        return out
    xp = cp if (use_gpu and cp is not None) else np
    nfft = 1 << (2 * L - 1).bit_length()
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        Xa = xp.asarray(X[a:b], dtype=xp.float32)
        Pa = xp.asarray(P[a:b], dtype=xp.float32)
        fx = xp.fft.rfft(Xa, nfft, axis=1)
        fp = xp.fft.rfft(Pa, nfft, axis=1)
        cc = xp.fft.irfft(fx * xp.conj(fp), nfft, axis=1)
        cc = xp.concatenate([cc[:, -(L - 1):], cc[:, :L]], axis=1)
        den = xp.maximum(xp.linalg.norm(Xa, axis=1) * xp.linalg.norm(Pa, axis=1), 1e-12)[:, None]
        ncc = cc / den
        i_pos = ncc.argmax(1)
        best_pos = ncc.max(1)
        if allow_inv:
            i_neg = ncc.argmin(1)
            best_neg = -ncc.min(1)
            neg = best_neg > best_pos
            o = xp.where(neg, -1.0, 1.0)
            val = xp.maximum(best_pos, best_neg)
            idx = xp.where(neg, i_neg, i_pos)
        else:
            o = xp.ones(b - a)
            val = best_pos
            idx = i_pos
        res = xp.zeros((b - a, 8), xp.float32)
        res[:, 0] = xp.sqrt(xp.maximum(1.0 - val, 0.0))
        res[:, 1] = o
        res[:, 2] = 1.0
        res[:, 4] = idx - (L - 1)
        out[a:b] = cp.asnumpy(res) if xp is not np else res
    return out


class DistanceEngine:
    """Pairwise matching for one method. ``pairs(X, P)`` -> (n, 8) array:
    [distance, orientation, scale, rotation, shift_time, shift_value, residual_std, warp]."""

    def __init__(self, spec: MethodSpec, cfg: PatternConfig):
        self.spec, self.cfg = spec, cfg
        self.radius = cfg.sakoe_chiba_radius if spec.radius is None else spec.radius
        if spec.regularize:
            self.lam = (cfg.transform_penalty, cfg.path_penalty, cfg.rotation_penalty, cfg.translation_penalty)
        else:
            self.lam = (0.0, 0.0, 0.0, 0.0)
        self.backend = self._resolve_backend()
        self._kernels = {}

    def _resolve_backend(self) -> str:
        req = self.cfg.compute_backend
        ok = False
        if cp is not None:
            try:
                ok = cp.cuda.runtime.getDeviceCount() > 0
            except Exception:
                ok = False
        if req == "gpu" and not ok:
            raise RuntimeError("GPU requested but CUDA is not available (Colab: Runtime > Change runtime type > GPU).")
        return "gpu" if (req == "gpu" or (req == "auto" and ok)) else "cpu"

    def prepare(self, shapes: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(shapes, dtype=np.float32)
        return znormalize(x) if self.spec.znorm else x

    # -- raw pair evaluation (inputs already prepared) --
    def pairs(self, X: np.ndarray, P: np.ndarray) -> np.ndarray:
        if self.spec.kernel == "sbd":
            return _sbd_pairs(X, P, self.spec.allow_inversion, use_gpu=self.backend == "gpu")
        if self.backend == "gpu":
            return self._pairs_gpu(X, P)
        lam_s, lam_pi, lam_r, lam_t = self.lam
        if self.spec.kernel == "prodtw":
            return _prodtw_batch_cpu(X, P, self.radius, self.cfg.match_max_iter, self.cfg.match_tol,
                                     lam_s, lam_pi, lam_r, lam_t, self.spec.allow_inversion).astype(np.float32)
        return _dtw_batch_cpu(X, P, self.radius, lam_pi, self.spec.allow_inversion).astype(np.float32)

    def _kernel(self, name):
        if name not in self._kernels:
            src = _PRODTW_CUDA_SOURCE if name == "prodtw" else _DTW_CUDA_SOURCE
            fn = "prodtw_pairs" if name == "prodtw" else "dtw_pairs"
            self._kernels[name] = cp.RawKernel(src, fn, options=("--std=c++11",))
        return self._kernels[name]

    def _launch_gpu(self, Xg, Pg):
        n, L = Xg.shape
        out = cp.empty((n, 8), dtype=cp.float32)
        lam_s, lam_pi, lam_r, lam_t = self.lam
        inv = np.int32(1 if self.spec.allow_inversion else 0)
        if self.spec.kernel == "prodtw":
            self._kernel("prodtw")((n,), (64,), (
                Xg, Pg, out, np.int32(n), np.int32(L), np.int32(self.radius),
                np.int32(self.cfg.match_max_iter), np.float32(self.cfg.match_tol),
                np.float32(lam_s), np.float32(lam_pi), np.float32(lam_r), np.float32(lam_t), inv))
        else:
            self._kernel("dtw")((n,), (64,), (
                Xg, Pg, out, np.int32(n), np.int32(L), np.int32(self.radius), np.float32(lam_pi), inv))
        return out

    def _pairs_gpu(self, X, P):
        B = self.cfg.gpu_pair_batch_size
        res = []
        for a in range(0, len(X), B):
            Xg = cp.asarray(X[a:a + B], dtype=cp.float32)
            Pg = cp.asarray(P[a:a + B], dtype=cp.float32)
            res.append(cp.asnumpy(self._launch_gpu(Xg, Pg)))
        return np.concatenate(res) if res else np.zeros((0, 8), np.float32)

    # -- distance matrix X (n, M) vs prototypes (k, M) --
    def matrix(self, X: np.ndarray, P: np.ndarray, desc: str | None = None) -> np.ndarray:
        """Returns (n, k, 8)."""
        n, k = len(X), len(P)
        rows = max(1, self.cfg.gpu_pair_batch_size // k)
        out = np.empty((n, k, 8), np.float32)
        it = range(0, n, rows)
        if desc is not None and n > rows:
            it = tqdm(it, desc=desc, total=math.ceil(n / rows), unit="batch")
        for a in it:
            b = min(n, a + rows)
            if self.backend == "gpu" and self.spec.kernel != "sbd":
                Xg = cp.repeat(cp.asarray(X[a:b]), k, axis=0)
                Pg = cp.tile(cp.asarray(P), (b - a, 1))
                out[a:b] = cp.asnumpy(self._launch_gpu(Xg, Pg)).reshape(b - a, k, 8)
            else:
                out[a:b] = self.pairs(np.repeat(X[a:b], k, axis=0), np.tile(P, (b - a, 1))).reshape(b - a, k, 8)
        return out

    def parity_check(self, n: int = 256, seed: int = 0) -> dict | None:
        """CPU vs GPU agreement on random curves (only when the GPU is used)."""
        if self.backend != "gpu" or self.spec.kernel == "sbd":
            return None
        rng = np.random.default_rng(seed)
        X = np.cumsum(rng.normal(size=(n, self.cfg.normalized_length)), 1).astype(np.float32) * 0.2
        P = np.cumsum(rng.normal(size=(n, self.cfg.normalized_length)), 1).astype(np.float32) * 0.2
        X, P = self.prepare(X), self.prepare(P)
        g = self._pairs_gpu(X, P)
        self.backend = "cpu"
        c = self.pairs(X, P)
        self.backend = "gpu"
        rel = np.abs(g[:, 0] - c[:, 0]) / np.maximum(np.abs(c[:, 0]), 1e-6)
        return {"max_rel_err": float(rel.max()), "orientation_agreement": float((g[:, 1] == c[:, 1]).mean())}

    def benchmark(self, n: int = 2048) -> float:
        rng = np.random.default_rng(0)
        X = self.prepare(np.cumsum(rng.normal(size=(n, self.cfg.normalized_length)), 1) * 0.2)
        self.pairs(X[:64], X[::-1][:64])
        t = time.perf_counter()
        self.pairs(X, X[::-1].copy())
        return n / (time.perf_counter() - t)


# ---------------------------------------------------------------------------
# 6. Dictionary learning (Algorithm 1)
# ---------------------------------------------------------------------------
def _kmeanspp_init(engine: DistanceEngine, X: np.ndarray, K: int, rng) -> np.ndarray:
    first = int(rng.integers(len(X)))
    medoids = [first]
    d2 = engine.matrix(X, X[[first]])[:, 0, 0].astype(float) ** 2
    for _ in range(1, K):
        p = d2 / d2.sum() if d2.sum() > 0 else None
        nxt = int(rng.choice(len(X), p=p))
        medoids.append(nxt)
        d2 = np.minimum(d2, engine.matrix(X, X[[nxt]])[:, 0, 0].astype(float) ** 2)
    return np.array(medoids)


def learn_medoid_dictionary(X: np.ndarray, engine: DistanceEngine, cfg: PatternConfig,
                            seed: int | None = None, verbose: bool = True) -> dict:
    """Sampled k-medoids with refreshed candidate/evaluation samples (Sec. 3.3)."""
    rng = np.random.default_rng(cfg.random_state if seed is None else seed)
    K = cfg.n_clusters
    medoids = _kmeanspp_init(engine, X, K, rng)
    history, best = [], None
    prev_labels, stable = None, 0
    polish_start = cfg.dictionary_max_iter
    n_rounds = cfg.dictionary_max_iter + cfg.medoid_polish_rounds
    bar = tqdm(range(n_rounds), desc=f"k-medoids [{engine.spec.name}]", disable=not verbose)
    for it in bar:
        polish = it >= polish_start
        D = engine.matrix(X, X[medoids])[:, :, 0]
        labels = D.argmin(1)
        loss = float((D.min(1) ** 2).sum())
        change = 1.0 if prev_labels is None else float((labels != prev_labels).mean())
        if best is None or loss < best["loss"]:
            best = {"loss": loss, "medoids": medoids.copy(), "iteration": it}
        history.append({"iteration": it, "loss": loss, "label_change": change, "polish": polish})
        if hasattr(bar, "set_postfix"):
            bar.set_postfix(loss=f"{loss:.2f}", change=f"{change:.3f}")
        if not polish and len(history) > 1:
            rel = abs(history[-2]["loss"] - loss) / max(history[-2]["loss"], 1e-12)
            stable = stable + 1 if (change <= cfg.convergence_label_change and rel <= cfg.convergence_relative_loss) else 0
            if stable >= cfg.convergence_patience and it + 1 >= cfg.minimum_dictionary_iter:
                polish_start = it + 1
                n_rounds = it + 1 + cfg.medoid_polish_rounds  # jump to polishing
        if it + 1 >= n_rounds:
            break
        prev_labels = labels
        # empty clusters: re-seed at the worst-represented candidate
        nearest = D.min(1)
        for k in range(K):
            if not (labels == k).any():
                order = np.argsort(-nearest)
                new = next(i for i in order if i not in set(medoids))
                medoids[k] = new
                labels[new] = k
                nearest[new] = 0.0
        # medoid update: batched over all clusters
        scale = 2 if polish else 1
        jobs, ev_all, cd_all = [], [], []
        for k in range(K):
            members = np.flatnonzero(labels == k)
            if len(members) < 2:
                continue
            nc = int(np.clip(round(cfg.medoid_candidate_fraction * len(members)),
                             cfg.medoid_candidates_min, cfg.medoid_candidates_max * scale))
            ne = int(np.clip(round(cfg.medoid_evaluation_fraction * len(members)),
                             cfg.medoid_evaluation_min, cfg.medoid_evaluation_max * scale))
            cand = rng.choice(members, min(nc, len(members)), replace=False)
            cand = np.unique(np.append(cand, medoids[k]))
            ev = rng.choice(members, min(ne, len(members)), replace=False)
            jobs.append((k, cand, ev))
            ev_all.append(np.repeat(ev, len(cand)))
            cd_all.append(np.tile(cand, len(ev)))
        if not jobs:
            continue
        ev_all, cd_all = np.concatenate(ev_all), np.concatenate(cd_all)
        dist = engine.pairs(X[ev_all], X[cd_all])[:, 0].astype(float)
        pos = 0
        for k, cand, ev in jobs:
            m = len(cand) * len(ev)
            cost = (dist[pos:pos + m].reshape(len(ev), len(cand)) ** 2).sum(0)
            pos += m
            cur = cost[np.flatnonzero(cand == medoids[k])[0]]
            j = int(cost.argmin())
            if cost[j] < cur * (1 - cfg.medoid_min_relative_improvement):
                medoids[k] = cand[j]
    return {"medoid_index": best["medoids"], "loss": best["loss"], "best_iteration": best["iteration"],
            "history": pd.DataFrame(history)}


def learn_kshape(X: np.ndarray, cfg: PatternConfig, seed: int | None = None, verbose=True) -> dict:
    """k-Shape (Paparrizos & Gravano, 2015) on z-normalised curves."""
    rng = np.random.default_rng(cfg.random_state if seed is None else seed)
    K, n, L = cfg.n_clusters, len(X), X.shape[1]
    labels = rng.integers(K, size=n)
    C = np.zeros((K, L), np.float32)
    history = []
    for it in tqdm(range(cfg.dictionary_max_iter), desc="k-Shape", disable=not verbose):
        for k in range(K):
            mem = X[labels == k]
            if len(mem) == 0:
                C[k] = X[rng.integers(n)]
                continue
            if np.any(C[k]):  # align members to the current centroid
                out = _sbd_shift_align(mem, C[k])
            else:
                out = mem
            S = out.T @ out
            Q = np.eye(L) - np.ones((L, L)) / L
            M = Q @ S @ Q
            w, v = np.linalg.eigh(M)
            c = v[:, -1]
            if np.linalg.norm(out[0] - c) > np.linalg.norm(out[0] + c):
                c = -c
            C[k] = znormalize(c[None, :])[0]
        D = np.stack([_sbd_pairs(X, np.repeat(C[[k]], n, 0), True)[:, 0] for k in range(K)], 1)
        new = D.argmin(1)
        change = float((new != labels).mean())
        history.append({"iteration": it, "loss": float((D.min(1) ** 2).sum()), "label_change": change})
        labels = new
        if change < cfg.convergence_label_change and it + 1 >= cfg.minimum_dictionary_iter:
            break
    return {"centroids": C, "history": pd.DataFrame(history), "loss": history[-1]["loss"]}


def _sbd_shift_align(mem: np.ndarray, c: np.ndarray) -> np.ndarray:
    L = mem.shape[1]
    nfft = 1 << (2 * L - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(mem, nfft, 1) * np.conj(np.fft.rfft(c, nfft)), nfft, 1)
    cc = np.concatenate([cc[:, -(L - 1):], cc[:, :L]], 1)
    shift = cc.argmax(1) - (L - 1)
    out = np.zeros_like(mem)
    for i, s in enumerate(shift):
        if s >= 0:
            out[i, s:] = mem[i, :L - s]
        else:
            out[i, :L + s] = mem[i, -s:]
    return out


# ---------------------------------------------------------------------------
# 7. Assignment, threshold, metrics
# ---------------------------------------------------------------------------
def assign_candidates(engine: DistanceEngine, shapes: np.ndarray, prototypes: np.ndarray,
                      desc: str | None = None) -> pd.DataFrame:
    """Nearest / second-nearest prototype for each (raw, un-canonicalised) candidate."""
    R = engine.matrix(engine.prepare(shapes), engine.prepare(prototypes), desc=desc)
    D = R[:, :, 0]
    order = np.argsort(D, 1)
    k1, k2 = order[:, 0], order[:, 1]
    rows = np.arange(len(D))
    d1, d2 = D[rows, k1], D[rows, k2]
    return pd.DataFrame({
        "pattern_id": k1, "distance": d1, "second_distance": d2,
        "margin": (d2 - d1) / np.maximum(d2, 1e-12),
        "orientation": R[rows, k1, 1].astype(np.int8),
        "scale": R[rows, k1, 2], "rotation": R[rows, k1, 3],
        "residual_std": R[rows, k1, 6], "time_warp": R[rows, k1, 7],
    })


def effective_size(counts: np.ndarray) -> float:
    p = counts[counts > 0] / max(counts.sum(), 1)
    return float(np.exp(-(p * np.log(p)).sum())) if len(p) else 0.0


def duplicate_rate(prototypes: np.ndarray, cfg: PatternConfig) -> tuple[float, int]:
    canon, _ = canonicalize_shapes(np.asarray(prototypes, float))
    canon = canon / np.maximum(np.abs(canon).max(1, keepdims=True), 1e-12)
    g = np.linspace(0, 1, cfg.duplicate_signature_points)
    t = np.linspace(0, 1, canon.shape[1])
    sig = np.stack([np.interp(g, t, c) for c in canon])
    K = len(sig)
    iu = np.triu_indices(K, 1)
    rmse = np.sqrt(((sig[:, None, :] - sig[None, :, :]) ** 2).mean(-1))[iu]
    B = int((rmse <= cfg.duplicate_signature_rmse_threshold).sum())
    return B / max(len(rmse), 1), B


def dictionary_metrics(occ: pd.DataFrame, prototypes: np.ndarray, cfg: PatternConfig) -> dict:
    K = len(prototypes)
    te = occ[occ["data_split"] == "test"]
    tr = occ[occ["data_split"] == "train"]
    acc_te = te[te["accepted"]]
    cnt_tr = np.bincount(tr["pattern_id"], minlength=K)
    cnt_te = np.bincount(acc_te["pattern_id"], minlength=K)
    U, B = duplicate_rate(prototypes, cfg)
    return {
        "A_te": float(te["accepted"].mean()) if len(te) else np.nan,
        "K_eff_train": effective_size(cnt_tr),
        "K_eff_test_accepted": effective_size(cnt_te),
        "duplicate_rate": U, "duplicate_pairs": B,
        "G_te_ge10": float((cnt_te >= cfg.min_recurrence).mean()),
        "G_te_ge1": float((cnt_te >= 1).mean()),
        "unused_train_elements": int((cnt_tr == 0).sum()),
        "test_mean_nearest_distance": float(te["distance"].mean()) if len(te) else np.nan,
        "n_test_candidates": int(len(te)), "n_test_accepted": int(len(acc_te)),
    }


def apply_threshold(occ: pd.DataFrame, cfg: PatternConfig, quantile: float | None = None) -> float:
    q = cfg.validation_distance_quantile if quantile is None else quantile
    delta = float(np.quantile(occ.loc[occ["data_split"] == "validation", "distance"], q))
    occ["accepted"] = (occ["distance"] <= delta) & (occ["margin"] >= cfg.min_assignment_margin)
    return delta


def threshold_sweep(occ: pd.DataFrame, prototypes, cfg, quantiles=(0.80, 0.85, 0.90, 0.95, 0.975, 0.99)):
    rows = []
    for q in quantiles:
        o = occ.copy()
        delta = apply_threshold(o, cfg, q)
        rows.append({"quantile": q, "delta": delta, **dictionary_metrics(o, prototypes, cfg)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. One full run (fit -> threshold -> assign -> metrics), cached on disk
# ---------------------------------------------------------------------------
def run_dictionary(base: pd.DataFrame, cfg: PatternConfig, method: str, seed: int,
                   out_dir: str | Path, overwrite: bool = False, verbose: bool = True,
                   assignment_cache: dict | None = None, plot: bool = True) -> dict:
    """Fit the dictionary, assign every window, save the results in ``out_dir``.

    plot=True also draws the dictionary and its assignment to the Test period, saves them as
    ``dictionary.png`` / ``assignment.png`` in ``out_dir`` and shows them (in notebooks).
    """
    out_dir = Path(out_dir)
    if (out_dir / "metrics.json").exists() and not overwrite:
        res = load_run(out_dir)
    else:
        res = _fit_and_assign(base, cfg, method, seed, out_dir, verbose, assignment_cache)
    if plot:
        from .plotting import _plot_run
        _plot_run(res, base)
    return res


def _fit_and_assign(base, cfg, method, seed, out_dir, verbose, assignment_cache) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    spec = METHODS[method]
    engine = DistanceEngine(spec, cfg)
    t0 = time.perf_counter()
    scales = build_multiscale(base, cfg)
    X, fit_meta = collect_fit_candidates(scales, cfg, spec, seed=seed)
    Xp = engine.prepare(X)
    if spec.centroid:
        res = learn_kshape(Xp, cfg, seed=seed, verbose=verbose)
        prototypes = res["centroids"]
        medoid_meta = pd.DataFrame({"pattern_id": np.arange(len(prototypes))})
    else:
        res = learn_medoid_dictionary(Xp, engine, cfg, seed=seed, verbose=verbose)
        idx = res["medoid_index"]
        prototypes = X[idx]
        medoid_meta = fit_meta.iloc[idx].reset_index(drop=True)
        medoid_meta.insert(0, "pattern_id", np.arange(len(idx)))
    t_fit = time.perf_counter() - t0

    # assignment over every split (stride 0.2); cached shapes are reused across methods
    key = ("assign", cfg.market, len(base))
    if assignment_cache is not None and key in assignment_cache:
        shapes_all, occ_meta = assignment_cache[key]
    else:
        shapes_all, occ_meta = build_candidates(scales, cfg, cfg.assignment_stride_ratio)
        if cfg.run_profile == "debug":
            rng = np.random.default_rng(0)
            keep = np.sort(np.concatenate([
                rng.choice(ix, min(len(ix), cfg.debug_assignment_cap), replace=False)
                for ix in occ_meta.groupby("data_split").indices.values()]))
            shapes_all, occ_meta = shapes_all[keep], occ_meta.iloc[keep].reset_index(drop=True)
        if assignment_cache is not None:
            assignment_cache[key] = (shapes_all, occ_meta)
    shapes_assign = shapes_all
    if spec.kernel == "sbd":
        shapes_assign = shapes_all  # z-normalised inside engine.prepare
    occ = pd.concat([occ_meta, assign_candidates(engine, shapes_assign, prototypes,
                                                 desc=f"assign [{method}]" if verbose else None)], axis=1)
    delta = apply_threshold(occ, cfg)
    metrics = dictionary_metrics(occ, prototypes, cfg)
    metrics.update({"method": method, "seed": seed, "market": cfg.market, "delta": delta,
                    "fit_candidates": int(len(X)), "loss": float(res["loss"]),
                    "fit_seconds": t_fit, "total_seconds": time.perf_counter() - t0,
                    "backend": engine.backend, "profile": cfg.run_profile})
    np.savez_compressed(out_dir / "dictionary.npz", prototypes=prototypes)
    medoid_meta.to_csv(out_dir / "dictionary_metadata.csv", index=False)
    occ.to_parquet(out_dir / "occurrences.parquet", index=False)
    res["history"].to_csv(out_dir / "training_history.csv", index=False)
    threshold_sweep(occ, prototypes, cfg).to_csv(out_dir / "threshold_sweep.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "method_spec": asdict(spec)},
                                                    indent=2, ensure_ascii=False, default=str))
    return load_run(out_dir)


def load_run(out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    return {
        "metrics": json.loads((out_dir / "metrics.json").read_text()),
        "prototypes": np.load(out_dir / "dictionary.npz")["prototypes"],
        "occurrences": pd.read_parquet(out_dir / "occurrences.parquet"),
        "dictionary_metadata": pd.read_csv(out_dir / "dictionary_metadata.csv"),
        "dir": out_dir,
    }


# ---------------------------------------------------------------------------
# 9. Coverage and tokenisation
# ---------------------------------------------------------------------------
def split_bar_range(base: pd.DataFrame, split: str) -> tuple[int, int]:
    b = base.loc[base["data_split"] == split, "bar_id"]
    return int(b.min()), int(b.max())


def coverage_mask(occ: pd.DataFrame, lo: int, hi: int) -> np.ndarray:
    """Boolean mask over base bars [lo, hi] covered by >= 1 occurrence (difference-array union)."""
    n = hi - lo + 1
    diff = np.zeros(n + 1, np.int64)
    s = np.clip(occ["base_start_bar"].to_numpy() - lo, 0, n)
    e = np.clip(occ["base_end_bar"].to_numpy() - lo + 1, 0, n)
    np.add.at(diff, s, 1)
    np.add.at(diff, e, -1)
    return np.cumsum(diff[:-1]) > 0


def coverage_table(occ: pd.DataFrame, base: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    lo, hi = split_bar_range(base, split)
    acc = occ[(occ["data_split"] == split) & occ["accepted"]]
    rows = [{"timeframe": "all", "coverage": coverage_mask(acc, lo, hi).mean(), "n_occurrences": len(acc)}]
    for tf, g in acc.groupby("timeframe", sort=False):
        rows.append({"timeframe": tf, "coverage": coverage_mask(g, lo, hi).mean(), "n_occurrences": len(g)})
    return pd.DataFrame(rows)


def coverage_by_topk(occ: pd.DataFrame, base: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """Coverage achieved by the k most frequent (in Train) dictionary elements, k = 1..K."""
    lo, hi = split_bar_range(base, split)
    order = occ[occ["data_split"] == "train"]["pattern_id"].value_counts().index.tolist()
    acc = occ[(occ["data_split"] == split) & occ["accepted"]]
    rows = []
    for k in range(1, len(order) + 1):
        rows.append({"k": k, "coverage": coverage_mask(acc[acc["pattern_id"].isin(order[:k])], lo, hi).mean()})
    return pd.DataFrame(rows)


def weighted_interval_schedule(start: np.ndarray, end: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Exact max-weight set of non-overlapping closed intervals. Returns selected indices."""
    n = len(start)
    if n == 0:
        return np.array([], int)
    order = np.argsort(end, kind="stable")
    s, e, w = start[order], end[order], weight[order]
    p = np.searchsorted(e, s, side="left") - 1          # last interval ending strictly before s
    best = np.zeros(n + 1)
    take = np.zeros(n, bool)
    for i in range(n):
        incl = w[i] + best[p[i] + 1]
        if incl > best[i]:
            best[i + 1], take[i] = incl, True
        else:
            best[i + 1] = best[i]
    sel, i = [], n - 1
    while i >= 0:
        if take[i] and w[i] + best[p[i] + 1] >= best[i]:
            sel.append(order[i])
            i = p[i]
        else:
            i -= 1
    return np.array(sel[::-1], int)


def tokenize_segment(occ: pd.DataFrame, lo: int, hi: int, delta: float,
                     mode: str = "quality", token_cost: float = 0.0) -> pd.DataFrame:
    """Non-overlapping tiling of [lo, hi] by accepted occurrences lying fully inside it.

    mode='coverage' : weight = window length  (maximise covered bars)
    mode='quality'  : weight = length x (1 - d/delta)  (prefer well-matched windows)
    token_cost      : bars subtracted per token, i.e. a description-length penalty that
                      favours fewer, longer tokens (0 = pure coverage/quality)
    """
    sub = occ[occ["accepted"] & (occ["base_start_bar"] >= lo) & (occ["base_end_bar"] <= hi)]
    if sub.empty:
        return sub
    length = (sub["base_end_bar"] - sub["base_start_bar"] + 1).to_numpy(float)
    w = length if mode == "coverage" else length * np.clip(1 - sub["distance"].to_numpy() / delta, 0.05, 1)
    w = w - token_cost
    keep = w > 0
    if not keep.any():
        return sub.iloc[:0]
    sub, w = sub[keep], w[keep]
    sel = weighted_interval_schedule(sub["base_start_bar"].to_numpy(), sub["base_end_bar"].to_numpy(), w)
    return sub.iloc[sel].sort_values("base_start_bar")


def tokenization_stats(base: pd.DataFrame, occ: pd.DataFrame, delta: float, split="test",
                       segment=1440, mode="quality", token_cost: float = 0.0) -> pd.DataFrame:
    lo, hi = split_bar_range(base, split)
    acc = occ[(occ["data_split"] == split) & occ["accepted"]]
    rows = []
    for a in range(lo, hi - segment + 2, segment):
        tok = tokenize_segment(acc, a, a + segment - 1, delta, mode, token_cost)
        cov = coverage_mask(tok, a, a + segment - 1).mean() if len(tok) else 0.0
        rows.append({"segment_start": a, "n_tokens": len(tok), "tiling_coverage": cov})
    return pd.DataFrame(rows)


def describe_prototypes(prototypes: np.ndarray, n_legs_max: int = 4, threshold: float = 0.25) -> list[str]:
    """Plain-word description of each prototype via a zig-zag filter, e.g. 'up-down-up'."""
    out = []
    for p in np.asarray(prototypes, float):
        y = p - p[0]
        thr = threshold * max(np.ptp(y), 1e-12)
        pivots, trend, ext = [0], 0, 0
        for t in range(1, len(y)):
            if trend == 0:
                if y[t] - y[0] >= thr:
                    trend, ext = 1, t
                elif y[0] - y[t] >= thr:
                    trend, ext = -1, t
            elif trend == 1:
                if y[t] > y[ext]:
                    ext = t
                elif y[ext] - y[t] >= thr:
                    pivots.append(ext); trend, ext = -1, t
            else:
                if y[t] < y[ext]:
                    ext = t
                elif y[t] - y[ext] >= thr:
                    pivots.append(ext); trend, ext = 1, t
        if trend != 0:
            pivots.append(ext)
        if abs(y[-1] - y[pivots[-1]]) >= 0.6 * thr and pivots[-1] != len(y) - 1:
            pivots.append(len(y) - 1)
        legs = []
        for a, b in zip(pivots[:-1], pivots[1:]):
            word = "up" if y[b] > y[a] else "down"
            if not legs or legs[-1] != word:
                legs.append(word)
        out.append("-".join(legs[:n_legs_max]) if legs else "flat")
    return out


def flip_description(desc: str) -> str:
    return "-".join({"up": "down", "down": "up"}.get(w, w) for w in desc.split("-"))


# ---------------------------------------------------------------------------
# 10. Paths / markets shared by the notebooks
# ---------------------------------------------------------------------------
def default_markets(data_dir: str | Path) -> dict:
    d = Path(data_dir)
    return {
        "FTSE": dict(input_path=str(d / "ftse111_logreturn_marketmode_deseasonalized_raw.csv"),
                     return_col="x", expected_rows=198_490),
        "NIKKEI": dict(input_path=str(d / "nikkei225_marketmode_2007.10-2009.12_deseasonalized.csv"),
                       return_col="logreturn", date_col="date", expected_rows=131_283),
    }


def market_config(market: str, data_dir: str | Path, profile: str = "paper", **overrides) -> PatternConfig:
    m = dict(default_markets(data_dir)[market])
    m.pop("expected_rows", None)
    return make_config(market, profile=profile, multiscale=True, **m, **overrides)


def run_dir(project_dir: str | Path, market: str, dataset: str, method: str, seed: int,
            profile: str) -> Path:
    return Path(project_dir) / "runs" / profile / market / dataset / f"{method}_s{seed}"


def load_base(project_dir: str | Path, market: str, dataset: str = "real") -> pd.DataFrame:
    return pd.read_parquet(Path(project_dir) / "data" / f"{market}_{dataset}.parquet")
