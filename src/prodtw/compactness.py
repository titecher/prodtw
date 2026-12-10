"""Dictionary compactness: coverage and reconstruction error as a function of dictionary size K.

For every Test candidate window the nearest prototype (by the method's own distance) is
mapped back to the window in ORIGINAL units (cumulative log return), using only the
pose that the method itself allows:

  prodtw   : the fitted similarity transform (scale, rotation, translation, orientation)
             of Pro-DTW, read along the final DTW path
  zprodtw_inv : Pro-DTW on z-normalised curves, then mean + std of the window
  zdtw_inv : mean + std of the window (z-normalisation inverse), orientation, DTW path
  zeuclid_inv : as zdtw_inv with band radius 0 (identity correspondence)
  zsbd_inv : mean + std of the window, orientation, and the SBD lag (uniform shift, zero padding)

DTW-based methods use the same Sakoe-Chiba band and path penalty (radius 0 for zeuclid_inv);
zsbd_inv uses its own shift, so each method keeps its own point correspondence. ``recon="affine"`` gives every method the same least-squares a*p+b map along
its own path (checks that the gain is not only a richer pose but a better dictionary).

Coverage uses a COMMON acceptance rule for all methods: a window is accepted when its
normalised reconstruction error NRMSE = RMSE / range(window) <= eps.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numba import njit, prange

from .core import (METHODS, DistanceEngine, MethodSpec, _band_dtw, coverage_mask,
                         split_bar_range, weighted_interval_schedule, znormalize)
from .grammar import TIMEFRAME_ORDER, tile_layer

# Variant: amplitude normalisation first, then regularised Procrustes-DTW on the z-curves.
# Registered into the shared METHODS table so pc.run_dictionary(..., "zprodtw_inv", ...) works.
METHODS.setdefault("zprodtw_inv", MethodSpec("zprodtw_inv", "prodtw", znorm=True,
                   description="Variant: Pro-DTW on z-normalised curves + inversion"))


# ---------------------------------------------------------------------------
# 1. Reconstruction of one window from its matched prototype
# ---------------------------------------------------------------------------
@njit(cache=True)
def _recon_one(shape, proto, kind, o, rho, phi, bx, by, radius, lam_pi, affine, out):
    """kind 0 = prodtw, 1 = dtw (raw), 2 = zdtw, 3 = prodtw on z-normalised curves,
    4 = SBD on z-normalised curves (rho carries the lag). Writes the reconstruction (len L) into out."""
    L = shape.shape[0]
    ox = np.empty(L)
    for t in range(L):
        ox[t] = t / (L - 1)
    oy = shape.astype(np.float64)
    dp = np.empty((L + 1, L + 1))
    parent = np.empty((L + 1, L + 1), np.int8)
    pi = np.empty(2 * L, np.int64)
    pj = np.empty(2 * L, np.int64)
    tx = np.empty(L)
    ty = np.empty(L)
    mu = 0.0
    sd = 1.0
    pm = 0.0
    ps = 1.0
    cnt = 0
    if kind >= 2:
        for t in range(L):
            mu += oy[t]
        mu /= L
        v = 0.0
        for t in range(L):
            v += (oy[t] - mu) ** 2
        sd = max(math.sqrt(v / L), 1e-8)
        pm = 0.0
        for t in range(L):
            pm += proto[t]
        pm /= L
        pv = 0.0
        for t in range(L):
            pv += (proto[t] - pm) ** 2
        ps = max(math.sqrt(pv / L), 1e-8)
        zy = np.empty(L)
        for t in range(L):
            zy[t] = (oy[t] - mu) / sd
        if kind == 2:
            for t in range(L):
                tx[t] = ox[t]
                ty[t] = o * (proto[t] - pm) / ps
        elif kind == 3:
            c = math.cos(phi)
            s = math.sin(phi)
            for t in range(L):
                py = o * (proto[t] - pm) / ps
                tx[t] = rho * (ox[t] * c - py * s) + bx
                ty[t] = rho * (ox[t] * s + py * c) + by
        if kind != 4:
            cnt = _band_dtw(ox, zy, tx, ty, radius, lam_pi, dp, parent, pi, pj)
    elif kind == 0:
        c = math.cos(phi)
        s = math.sin(phi)
        for t in range(L):
            py = o * proto[t]
            tx[t] = rho * (ox[t] * c - py * s) + bx
            ty[t] = rho * (ox[t] * s + py * c) + by
        cnt = _band_dtw(ox, oy, tx, ty, radius, lam_pi, dp, parent, pi, pj)
    else:
        for t in range(L):
            tx[t] = ox[t]
            ty[t] = o * proto[t]
        cnt = _band_dtw(ox, oy, tx, ty, radius, lam_pi, dp, parent, pi, pj)
    g = np.empty(L)
    if kind == 4:
        # uniform shift by the SBD lag (window[t] ~ o * prototype[t - lag]); zero padding as in k-Shape
        lag = int(round(rho))
        for t in range(L):
            q = t - lag
            if 0 <= q < L:
                g[t] = o * (proto[q] - pm) / ps
            else:
                g[t] = 0.0
    else:
        # average the matched prototype values per window index
        acc = np.zeros(L)
        num = np.zeros(L)
        for q in range(cnt):
            acc[pi[q]] += ty[pj[q]]
            num[pi[q]] += 1.0
        for t in range(L):
            g[t] = acc[t] / max(num[t], 1.0)
    if affine:
        if kind >= 2:
            for t in range(L):
                g[t] = mu + sd * g[t]
        gm = 0.0
        ym = 0.0
        for t in range(L):
            gm += g[t]
            ym += oy[t]
        gm /= L
        ym /= L
        sxy = 0.0
        sxx = 0.0
        for t in range(L):
            sxy += (g[t] - gm) * (oy[t] - ym)
            sxx += (g[t] - gm) ** 2
        a = sxy / max(sxx, 1e-18)
        for t in range(L):
            out[t] = ym + a * (g[t] - gm)
        return
    if kind == 0:
        for t in range(L):
            out[t] = g[t]
    elif kind >= 2:
        for t in range(L):
            out[t] = mu + sd * g[t]
    else:  # raw DTW: shapes start at 0; allow one constant offset
        off = 0.0
        for t in range(L):
            off += oy[t] - g[t]
        off /= L
        for t in range(L):
            out[t] = g[t] + off


@njit(cache=True, parallel=True)
def _recon_batch(X, P, kind, params, radius, lam_pi, affine):
    n, L = X.shape
    R = np.empty((n, L))
    for k in prange(n):
        _recon_one(X[k], P[k], kind, params[k, 0], params[k, 1], params[k, 2], params[k, 3],
                   params[k, 4], radius, lam_pi, affine, R[k])
    return R


def reconstruct(method: str, cfg, shapes: np.ndarray, prototypes: np.ndarray,
                pattern_id: np.ndarray, recon: str = "own") -> np.ndarray:
    """Reconstruct every window in ORIGINAL units from its matched prototype."""
    spec = METHODS[method]
    eng = DistanceEngine(spec, cfg)
    X = np.ascontiguousarray(shapes, dtype=np.float64)
    P = np.ascontiguousarray(prototypes[pattern_id], dtype=np.float64)
    # re-run the method's own matcher on the matched pair to get the full pose
    R8 = eng.pairs(eng.prepare(shapes.astype(np.float32)), eng.prepare(prototypes[pattern_id].astype(np.float32)))
    params = np.zeros((len(X), 5))
    params[:, 0] = R8[:, 1]                       # orientation
    if spec.kernel == "prodtw":
        kind = 3 if spec.znorm else 0
        params[:, 1:5] = R8[:, [2, 3, 4, 5]]      # rho, phi, bx, by
    elif spec.kernel == "sbd":
        kind = 4
        params[:, 1] = R8[:, 4]                   # lag of the best cross-correlation
    elif spec.znorm:
        kind = 2
    else:
        kind = 1
    radius = eng.radius
    lam_pi = cfg.path_penalty if spec.regularize else 0.0
    return _recon_batch(X, P, kind, params, radius, lam_pi, recon == "affine")


def window_errors(shapes: np.ndarray, rec: np.ndarray) -> pd.DataFrame:
    err = shapes - rec
    sse = (err ** 2).sum(1)
    sst = ((shapes - shapes.mean(1, keepdims=True)) ** 2).sum(1)
    rng = shapes.max(1) - shapes.min(1)
    rmse = np.sqrt(sse / shapes.shape[1])
    return pd.DataFrame({"sse": sse, "sst": sst, "rmse": rmse,
                         "nrmse": rmse / np.maximum(rng, 1e-12),
                         "r2": 1 - sse / np.maximum(sst, 1e-18)})


# ---------------------------------------------------------------------------
# 2. Summaries: reconstruction and common-threshold coverage
# ---------------------------------------------------------------------------
def reconstruction_summary(meta: pd.DataFrame, err: pd.DataFrame) -> pd.DataFrame:
    """Per timeframe and overall: pooled R^2 (original units), median window R^2, median NRMSE."""
    d = pd.concat([meta[["timeframe"]].reset_index(drop=True), err], axis=1)
    rows = []
    for tf, g in [("all", d)] + list(d.groupby("timeframe", sort=False)):
        rows.append({"timeframe": tf, "n_windows": len(g),
                     "pooled_r2": 1 - g.sse.sum() / max(g.sst.sum(), 1e-18),
                     "median_r2": g.r2.median(), "mean_r2": g.r2.clip(lower=-1).mean(),
                     "median_nrmse": g.nrmse.median()})
    return pd.DataFrame(rows)


def common_coverage(meta: pd.DataFrame, err: pd.DataFrame, pattern_id: np.ndarray,
                    orientation: np.ndarray, base: pd.DataFrame, eps: float,
                    split: str = "test", return_tiles: bool = False):
    """Per-timeframe tiling coverage when a window is accepted iff NRMSE <= eps (same rule for all)."""
    lo, hi = split_bar_range(base, split)
    occ = meta.reset_index(drop=True).copy()
    occ["pattern_id"] = pattern_id
    occ["orientation"] = orientation
    occ["distance"] = err["nrmse"].to_numpy()
    occ["accepted"] = occ["distance"] <= eps
    occ["row"] = np.arange(len(occ))
    rows, tiles = [], {}
    for tf in [t for t in TIMEFRAME_ORDER if t in set(occ["timeframe"])]:
        tok = tile_layer(occ[occ["timeframe"] == tf], lo, hi, eps, mode="quality")
        tiles[tf] = tok
        rows.append({"timeframe": tf, "eps": eps,
                     "tiling_coverage": coverage_mask(tok, lo, hi).mean() if len(tok) else 0.0,
                     "accept_rate": occ.loc[occ["timeframe"] == tf, "accepted"].mean(),
                     "tokens": len(tok)})
    return (pd.DataFrame(rows), tiles) if return_tiles else pd.DataFrame(rows)


def k_needed(df: pd.DataFrame, x: str, y: str, target: float) -> float:
    """Smallest K (linear interpolation between grid points) at which y reaches target; inf if never."""
    d = df.sort_values(x)
    xs, ys = d[x].to_numpy(float), d[y].to_numpy(float)
    if len(ys) == 0 or np.nanmax(ys) < target:
        return float("inf")
    i = int(np.argmax(ys >= target))
    if i == 0:
        return float(xs[0])
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return float(x0 + (target - y0) * (x1 - x0) / max(y1 - y0, 1e-12))


# ---------------------------------------------------------------------------
# 3. Series-level reconstruction for the figure (raw base bars, one lane)
# ---------------------------------------------------------------------------
def lane_reconstruction(tiles: pd.DataFrame, rec_by_row: dict, base: pd.DataFrame,
                        lo: int, hi: int) -> np.ndarray:
    """Reconstructed log price over base bars [lo, hi] (NaN where no tile).

    Each tile is anchored at the actual log price just before its first bar, and its
    64-point reconstruction is stretched over the tile's base bars.
    """
    lp = base["log_price"].to_numpy()
    out = np.full(hi - lo + 1, np.nan)
    for row in tiles.itertuples():
        r = rec_by_row[int(row.row)]
        s, e = int(row.base_start_bar), int(row.base_end_bar)
        n = e - s + 1
        anchor = lp[s - 1] if s > 0 else 0.0
        u = np.arange(1, n + 1) / n * (len(r) - 1)
        out[s - lo:e - lo + 1] = anchor + np.interp(u, np.arange(len(r)), r)
    return out


# ---------------------------------------------------------------------------
# 4. Full tiling without a threshold (whole Test period, one score per lane)
# ---------------------------------------------------------------------------
def linear_sse(shapes: np.ndarray) -> np.ndarray:
    """SSE of the straight line between a window's first and last point (the 'no pattern' fill)."""
    t = np.linspace(0.0, 1.0, shapes.shape[1])[None, :]
    line = shapes[:, :1] + (shapes[:, -1:] - shapes[:, :1]) * t
    return ((shapes - line) ** 2).sum(1)


def _fill_lane(tiles: pd.DataFrame, rec: dict, lp: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Log price over [lo, hi] rebuilt from tiles. A bar no tile covers is filled with the straight
    line from the actual price just before the gap to the actual price at the gap's last bar
    (the same kind of anchor every tile gets)."""
    y = lane_reconstruction(tiles, rec, pd.DataFrame({"log_price": lp}), lo, hi)
    miss = ~np.isfinite(y)
    if not miss.any():
        return y
    d = np.diff(np.concatenate([[0], miss.astype(int), [0]]))
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1):
        left = lp[lo + a - 1] if lo + a > 0 else lp[lo + a]
        right = lp[lo + b]
        n = b - a + 1
        y[a:b + 1] = left + (right - left) * np.arange(1, n + 1) / n
    return y


def full_tiling(meta: pd.DataFrame, shapes: np.ndarray, err: pd.DataFrame, pattern_id: np.ndarray,
                orientation: np.ndarray, method: str, cfg, prototypes: np.ndarray, base: pd.DataFrame,
                recon: str = "own", split: str = "test"):
    """Tile every lane of the split with NO acceptance threshold and score the whole period.

    Tile choice: a window is worth using when its pattern reconstruction beats the straight-line
    fill of the same span; weight = (SSE_line - SSE_tile) x (bars / 64). The max-weight set of
    non-overlapping windows (weighted interval scheduling) is the tiling. Same rule for all methods.

    Score on the RAW log price of every bar of the split (tiles anchored at the actual price just
    before them; uncovered bars filled with straight lines):
      skill = 1 - SSE(tiling) / SSE(straight lines through actual prices on a regular grid with the
      same number of pieces). 1 = perfect, 0 = no better than straight segments, < 0 = worse.
    Returns (per-lane table, tiles dict, reconstructed price dict).
    """
    lo, hi = split_bar_range(base, split)
    lp = base["log_price"].to_numpy()
    occ = meta.reset_index(drop=True).copy()
    occ["row"] = np.arange(len(occ))
    occ["pattern_id"], occ["orientation"] = pattern_id, orientation
    nbars = (occ["base_end_bar"] - occ["base_start_bar"] + 1).to_numpy(float)
    gain = (linear_sse(shapes) - err["sse"].to_numpy()) * nbars / shapes.shape[1]
    rows, tiles, yhat = [], {}, {}
    y = lp[lo:hi + 1]
    for tf in [t for t in TIMEFRAME_ORDER if t in set(occ["timeframe"])]:
        m = (occ["timeframe"] == tf).to_numpy() & (gain > 0) \
            & (occ["base_start_bar"] >= lo).to_numpy() & (occ["base_end_bar"] <= hi).to_numpy()
        sub = occ[m]
        sel = weighted_interval_schedule(sub["base_start_bar"].to_numpy(), sub["base_end_bar"].to_numpy(),
                                         gain[m]) if m.any() else np.array([], int)
        tok = sub.iloc[sel].sort_values("base_start_bar").reset_index(drop=True)
        rec = {}
        if len(tok):
            r = tok["row"].to_numpy()
            R = reconstruct(method, cfg, shapes[r], prototypes, tok["pattern_id"].to_numpy(), recon=recon)
            rec = {int(k): R[i] for i, k in enumerate(r)}
        yh = _fill_lane(tok, rec, lp, lo, hi)
        # baseline: straight lines through the actual prices on a regular grid with the SAME number
        # of pieces (it gets one more actual-price anchor than the tiling, so it is conservative)
        n_piece = max(len(tok), 1)
        knots = np.unique(np.concatenate([[lo - 1 if lo > 0 else lo],
                                          np.linspace(lo, hi, n_piece + 1).astype(int)[1:]]))
        y_line = np.interp(np.arange(lo, hi + 1), knots, lp[knots])
        sse = float(((y - yh) ** 2).sum())
        sse_line = float(((y - y_line) ** 2).sum())
        cov = coverage_mask(tok, lo, hi).mean() if len(tok) else 0.0
        rows.append({"timeframe": tf, "recon": recon, "tiles": len(tok), "tiles_per_1440": len(tok) / len(y) * 1440,
                     "tile_share": cov, "skill": 1 - sse / max(sse_line, 1e-18),
                     "rmse_full": np.sqrt(sse / len(y)), "rmse_line": np.sqrt(sse_line / len(y))})
        tiles[tf], yhat[tf] = tok, yh
    return pd.DataFrame(rows), tiles, yhat


# ---------------------------------------------------------------------------
# 5. Coverage-error trade-off and dictionary redundancy
# ---------------------------------------------------------------------------
def coverage_error_curve(meta: pd.DataFrame, err: pd.DataFrame, pattern_id: np.ndarray,
                         orientation: np.ndarray, base: pd.DataFrame, eps_grid, split: str = "test") -> pd.DataFrame:
    """For each NRMSE threshold eps: lane-mean tiling coverage and the pooled R^2 of the tiles used."""
    rows = []
    sse, sst = err["sse"].to_numpy(), err["sst"].to_numpy()
    for eps in eps_grid:
        cv, tiles = common_coverage(meta, err, pattern_id, orientation, base, eps, split, return_tiles=True)
        parts = [t["row"].to_numpy() for t in tiles.values() if len(t)]
        used = np.concatenate(parts) if parts else np.array([], int)
        r2 = 1 - sse[used].sum() / max(sst[used].sum(), 1e-18) if len(used) else np.nan
        rows.append({"eps": eps, "coverage": cv["tiling_coverage"].mean(), "r2_covered": r2})
    return pd.DataFrame(rows)


def dictionary_redundancy(prototypes: np.ndarray, cfg) -> dict:
    """How alike the prototypes are, judged by ONE neutral matcher for every method
    (z-normalised DTW with inversion, same band): nearest-neighbour distance inside the dictionary,
    share of near-duplicate pairs (|corr| > 0.9), mean |corr|, and the effective rank of the
    z-normalised prototypes (exp of the spectral entropy; a linear 'basis size')."""
    P = np.asarray(prototypes, float)
    K = len(P)
    Z = znormalize(P).astype(float)
    C = np.abs(Z @ Z.T) / Z.shape[1]
    i, j = np.triu_indices(K, 1)
    eng = DistanceEngine(METHODS["zdtw_inv"], cfg)
    D = eng.pairs(eng.prepare(P[i].astype(np.float32)), eng.prepare(P[j].astype(np.float32)))[:, 0]
    M = np.full((K, K), np.inf)
    M[i, j] = D
    M[j, i] = D
    sv = np.linalg.svd(Z, compute_uv=False)
    p = sv ** 2 / np.sum(sv ** 2)
    return {"nn_distance_median": float(np.median(M.min(1))), "near_duplicate_share": float((C[i, j] > 0.9).mean()),
            "mean_abs_corr": float(C[i, j].mean()), "effective_rank": float(np.exp(-(p * np.log(p + 1e-300)).sum()))}


# ---------------------------------------------------------------------------
# 6. One call per run (used by notebook 05)
# ---------------------------------------------------------------------------
def evaluate_run(method: str, cfg, shapes: np.ndarray, meta: pd.DataFrame, pattern_id: np.ndarray,
                 orientation: np.ndarray, prototypes: np.ndarray, base: pd.DataFrame, eps_grid,
                 split: str = "test"):
    """All 05 metrics for one dictionary. Returns (summary dict, per-lane table, trade-off curve)."""
    out, lanes_all, curve = {}, [], None
    for mode in ["own", "affine"]:
        e = window_errors(shapes, reconstruct(method, cfg, shapes, prototypes, pattern_id, recon=mode))
        out[f"window_r2_{mode}"] = 1 - e["sse"].sum() / max(e["sst"].sum(), 1e-18)
        lanes, _, _ = full_tiling(meta, shapes, e, pattern_id, orientation, method, cfg, prototypes, base,
                                  recon=mode, split=split)
        out[f"skill_{mode}"] = lanes["skill"].mean()
        lanes_all.append(lanes)
        if mode == "own":
            out["tiles_per_1440"] = lanes["tiles_per_1440"].mean()
            out["tile_share"] = lanes["tile_share"].mean()
            curve = coverage_error_curve(meta, e, pattern_id, orientation, base, eps_grid, split)
    out.update(dictionary_redundancy(prototypes, cfg))
    return out, pd.concat(lanes_all, ignore_index=True), curve
