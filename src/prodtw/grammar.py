"""Per-timeframe tiling ("one sentence per timeframe"), coarse-to-fine layers, and
statistics of how patterns follow each other (within a timeframe) and nest (across timeframes).

Uses the occurrence tables written by prodtw_core.run_dictionary.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import coverage_mask, flip_description, split_bar_range, weighted_interval_schedule
# ---------------------------------------------------------------------------
# Per-timeframe tiling, hierarchical layers, and pattern "grammar" statistics
# ---------------------------------------------------------------------------
TIMEFRAME_ORDER = ("1m", "5m", "15m", "30m", "1h", "4h", "1D")


def _prefix_covered(mask: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(mask.astype(np.int64))])


def tile_layer(occ: pd.DataFrame, lo: int, hi: int, delta: float, mode: str = "quality",
               blocked: np.ndarray | None = None) -> pd.DataFrame:
    """Non-overlapping max-weight tiling of [lo, hi] using only the given occurrences.

    blocked : optional boolean mask over [lo, hi]; occurrences touching a blocked bar are dropped
              (used to fill only the gaps left by another layer).
    """
    sub = occ[occ["accepted"] & (occ["base_start_bar"] >= lo) & (occ["base_end_bar"] <= hi)]
    if blocked is not None and len(sub):
        pre = _prefix_covered(blocked)
        s = sub["base_start_bar"].to_numpy() - lo
        e = sub["base_end_bar"].to_numpy() - lo
        sub = sub[(pre[e + 1] - pre[s]) == 0]
    if sub.empty:
        return sub.copy()
    length = (sub["base_end_bar"] - sub["base_start_bar"] + 1).to_numpy(float)
    w = length if mode == "coverage" else length * np.clip(1 - sub["distance"].to_numpy() / delta, 0.05, 1)
    sel = weighted_interval_schedule(sub["base_start_bar"].to_numpy(), sub["base_end_bar"].to_numpy(), w)
    return sub.iloc[sel].sort_values("base_start_bar").reset_index(drop=True)


def per_timeframe_layers(occ: pd.DataFrame, base: pd.DataFrame, delta: float, split: str = "test",
                         mode: str = "quality") -> tuple[dict, pd.DataFrame]:
    """Tile the whole split separately with each timeframe's own patterns (one 'sentence' per timeframe)."""
    lo, hi = split_bar_range(base, split)
    occ = occ[occ["data_split"] == split]
    layers, rows = {}, []
    for tf in [t for t in TIMEFRAME_ORDER if t in set(occ["timeframe"])]:
        tok = tile_layer(occ[occ["timeframe"] == tf], lo, hi, delta, mode)
        layers[tf] = tok
        cov = coverage_mask(tok, lo, hi).mean() if len(tok) else 0.0
        union = coverage_mask(occ[(occ["timeframe"] == tf) & occ["accepted"]], lo, hi).mean()
        L = (tok["base_end_bar"] - tok["base_start_bar"] + 1) if len(tok) else pd.Series(dtype=float)
        gaps = (tok["base_start_bar"].to_numpy()[1:] - tok["base_end_bar"].to_numpy()[:-1] - 1) if len(tok) > 1 else np.array([])
        rows.append({"timeframe": tf, "tokens": len(tok), "tiling_coverage": cov, "union_coverage": union,
                     "median_token_bars": float(L.median()) if len(L) else np.nan,
                     "median_gap_bars": float(np.median(gaps)) if len(gaps) else np.nan,
                     "distinct_patterns": int(tok["pattern_id"].nunique()) if len(tok) else 0})
    return layers, pd.DataFrame(rows)


def hierarchical_layers(occ: pd.DataFrame, base: pd.DataFrame, delta: float, split: str = "test",
                        order: tuple = ("1D", "4h", "1h", "30m", "15m", "5m", "1m"),
                        mode: str = "quality") -> tuple[dict, pd.DataFrame]:
    """Coarse-to-fine: each finer timeframe only fills the bars not yet covered by coarser ones."""
    lo, hi = split_bar_range(base, split)
    occ = occ[occ["data_split"] == split]
    covered = np.zeros(hi - lo + 1, bool)
    layers, rows = {}, []
    for tf in [t for t in order if t in set(occ["timeframe"])]:
        tok = tile_layer(occ[occ["timeframe"] == tf], lo, hi, delta, mode, blocked=covered)
        layers[tf] = tok
        add = coverage_mask(tok, lo, hi) if len(tok) else np.zeros_like(covered)
        covered |= add
        rows.append({"timeframe": tf, "tokens_added": len(tok), "bars_added_share": add.mean(),
                     "cumulative_coverage": covered.mean()})
    return layers, pd.DataFrame(rows)


def token_symbols(tok: pd.DataFrame) -> np.ndarray:
    """Signed symbol: 2*pattern_id + (orientation > 0). Mirror images are distinct symbols."""
    return (2 * tok["pattern_id"].to_numpy() + (tok["orientation"].to_numpy() > 0)).astype(int)


def symbol_label(sym: int, descriptions: list[str] | None = None) -> str:
    pid, up = divmod(int(sym), 2)
    sign = "+" if up else "-"
    if descriptions is None:
        return f"P{pid}{sign}"
    d = descriptions[pid] if up else flip_description(descriptions[pid])
    return f"P{pid}{sign}[{d}]"


def adjacent_runs(tok: pd.DataFrame, max_gap_frac: float = 0.5) -> list[np.ndarray]:
    """Split a layer into runs of consecutive tokens (gap <= max_gap_frac x shorter token)."""
    if len(tok) == 0:
        return []
    s = tok["base_start_bar"].to_numpy()
    e = tok["base_end_bar"].to_numpy()
    L = e - s + 1
    gap = s[1:] - e[:-1] - 1
    ok = gap <= max_gap_frac * np.minimum(L[1:], L[:-1])
    sym = token_symbols(tok)
    runs, cur = [], [sym[0]]
    for k, adj in enumerate(ok):
        if adj:
            cur.append(sym[k + 1])
        else:
            runs.append(np.array(cur)); cur = [sym[k + 1]]
    runs.append(np.array(cur))
    return runs


def _pairs(runs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a = [r[:-1] for r in runs if len(r) > 1]
    b = [r[1:] for r in runs if len(r) > 1]
    if not a:
        return np.array([], int), np.array([], int)
    return np.concatenate(a), np.concatenate(b)


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Plug-in MI in bits between two discrete arrays."""
    if len(x) == 0:
        return np.nan
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    C = np.zeros((xi.max() + 1, yi.max() + 1))
    np.add.at(C, (xi, yi), 1)
    P = C / C.sum()
    px, py = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
    nz = P > 0
    return float((P[nz] * np.log2(P[nz] / (px @ py)[nz])).sum())


def _shuffle_runs(runs, rng):
    return [rng.permutation(r) for r in runs]


def transition_statistics(runs: list[np.ndarray], n_perm: int = 500, seed: int = 0) -> dict:
    """Dependence between consecutive tokens vs a within-run permutation null
    (keeps each run's composition, destroys order)."""
    rng = np.random.default_rng(seed)
    a, b = _pairs(runs)
    if len(a) < 20:
        return {"pairs": len(a)}
    mi = mutual_information(a, b)
    persist = float(((a % 2) == (b % 2)).mean())          # same direction (orientation) in a row
    repeat = float((a == b).mean())                          # same signed symbol in a row
    null_mi, null_p, null_r = [], [], []
    for _ in range(n_perm):
        a0, b0 = _pairs(_shuffle_runs(runs, rng))
        null_mi.append(mutual_information(a0, b0))
        null_p.append(((a0 % 2) == (b0 % 2)).mean())
        null_r.append((a0 == b0).mean())
    def z(v, nv):
        nv = np.asarray(nv); return float((v - nv.mean()) / max(nv.std(), 1e-12)), float((np.sum(nv >= v) + 1) / (len(nv) + 1))
    zmi, pmi = z(mi, null_mi)
    return {"pairs": len(a), "MI_bits": mi, "MI_null_mean": float(np.mean(null_mi)), "MI_z": zmi, "MI_p": pmi,
            "same_direction": persist, "same_direction_null": float(np.mean(null_p)),
            "same_direction_z": z(persist, null_p)[0],
            "repeat_symbol": repeat, "repeat_symbol_null": float(np.mean(null_r)),
            "repeat_symbol_z": z(repeat, null_r)[0]}


def bigram_predictive_gain(train_runs, test_runs, n_symbols: int, n_perm: int = 200, seed: int = 0) -> dict:
    """Out-of-sample bits/token gained by a Train bigram over a Train unigram on Test transitions.
    Bigram is smoothed towards the unigram (Dirichlet prior, strength = n_symbols)."""
    rng = np.random.default_rng(seed)
    a, b = _pairs(train_runs)
    allsym = np.concatenate([r for r in train_runs]) if train_runs else np.array([], int)
    uni = np.bincount(allsym, minlength=n_symbols) + 0.5
    uni = uni / uni.sum()
    C = np.zeros((n_symbols, n_symbols))
    np.add.at(C, (a, b), 1)
    beta = float(n_symbols)
    P = (C + beta * uni[None, :]) / (C.sum(1, keepdims=True) + beta)

    def gain(runs):
        x, y = _pairs(runs)
        if len(x) == 0:
            return np.nan, 0
        return float(np.mean(np.log2(P[x, y]) - np.log2(uni[y]))), len(x)

    g, n = gain(test_runs)
    null = [gain(_shuffle_runs(test_runs, rng))[0] for _ in range(n_perm)]
    return {"test_pairs": n, "gain_bits_per_token": g, "gain_null_mean": float(np.mean(null)),
            "gain_null_sd": float(np.std(null)), "gain_z": float((g - np.mean(null)) / max(np.std(null), 1e-12)),
            "gain_p": float((np.sum(np.asarray(null) >= g) + 1) / (len(null) + 1)),
            "unigram_entropy_bits": float(-(uni * np.log2(uni)).sum())}


def top_transitions(runs, descriptions=None, min_count: int = 5, q: float = 0.05, top: int = 15) -> pd.DataFrame:
    """Over-represented consecutive pairs (Poisson upper tail vs independence, BH-adjusted)."""
    from scipy.stats import poisson
    a, b = _pairs(runs)
    if len(a) == 0:
        return pd.DataFrame()
    df = pd.DataFrame({"a": a, "b": b})
    n = len(df)
    ca, cb = df.a.value_counts(), df.b.value_counts()
    obs = df.value_counts(["a", "b"]).rename("count").reset_index()
    obs["expected"] = obs.a.map(ca) * obs.b.map(cb) / n
    obs["lift"] = obs["count"] / obs["expected"]
    obs["p"] = poisson.sf(obs["count"] - 1, obs["expected"])
    obs = obs.sort_values("p").reset_index(drop=True)
    m = len(obs)
    obs["q"] = np.minimum.accumulate((obs["p"] * m / (np.arange(m) + 1))[::-1])[::-1].clip(upper=1)
    obs["from"] = [symbol_label(s, descriptions) for s in obs.a]
    obs["to"] = [symbol_label(s, descriptions) for s in obs.b]
    out = obs[(obs["count"] >= min_count) & (obs["q"] <= q)]
    return out[["from", "to", "count", "expected", "lift", "p", "q"]].head(top)


def cross_scale_nesting(coarse: pd.DataFrame, fine: pd.DataFrame, lo: int, hi: int,
                        n_perm: int = 300, seed: int = 0) -> dict:
    """Which fine tokens sit inside which coarse token. MI(coarse symbol, fine symbol) and
    direction agreement, against a circular-shift null of the fine layer (keeps both layers'
    internal structure, breaks their alignment)."""
    rng = np.random.default_rng(seed)
    n = hi - lo + 1
    cs, ce = coarse["base_start_bar"].to_numpy() - lo, coarse["base_end_bar"].to_numpy() - lo
    csym = token_symbols(coarse)
    owner = np.full(n, -1)
    for k, (s, e) in enumerate(zip(cs, ce)):
        owner[s:e + 1] = k
    fmid = ((fine["base_start_bar"].to_numpy() + fine["base_end_bar"].to_numpy()) // 2) - lo
    fsym = token_symbols(fine)

    def stats(mid):
        k = owner[mid % n]
        ok = k >= 0
        x, y = csym[k[ok]], fsym[ok]
        return mutual_information(x, y), float(((x % 2) == (y % 2)).mean()) if ok.any() else np.nan, int(ok.sum())

    mi, agree, m = stats(fmid)
    null = [stats(fmid + rng.integers(n)) for _ in range(n_perm)]
    nmi, nag = np.array([v[0] for v in null]), np.array([v[1] for v in null])
    return {"nested_pairs": m, "MI_bits": mi, "MI_null_mean": float(nmi.mean()),
            "MI_z": float((mi - nmi.mean()) / max(nmi.std(), 1e-12)),
            "same_direction": agree, "same_direction_null": float(nag.mean()),
            "same_direction_z": float((agree - nag.mean()) / max(nag.std(), 1e-12))}


def cluster_mean_shapes(occ: pd.DataFrame, shapes_all: np.ndarray, K: int, top: int = 200) -> np.ndarray:
    """Oriented mean of the best-matching accepted Train occurrences of each pattern
    (a stand-in for the prototype when only the occurrence table is at hand)."""
    out = np.zeros((K, shapes_all.shape[1]))
    for k in range(K):
        idx = occ.index[(occ["pattern_id"] == k) & occ["accepted"] & (occ["data_split"] == "train")]
        idx = occ.loc[idx].nsmallest(top, "distance").index.to_numpy()
        if len(idx):
            S = shapes_all[idx] * occ.loc[idx, "orientation"].to_numpy()[:, None]
            out[k] = (S / np.maximum(np.abs(S).max(1, keepdims=True), 1e-9)).mean(0)
    return out


UP_COLOR, DOWN_COLOR = "#2a78d6", "#e34948"   # "+" = prototype as stored (canonical), "-" = mirrored


def plot_layers(base: pd.DataFrame, layers: dict, a: int, b: int, title: str = "",
                min_label_frac: float = 0.025, fname=None):
    """Price on top; one lane per timeframe below, each lane tiled only by that timeframe's patterns.
    Box colour = orientation (+ blue / - red); label = pattern id with sign."""
    import matplotlib.pyplot as plt
    tfs = [t for t in TIMEFRAME_ORDER if t in layers]
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 1.6 + 0.42 * len(tfs)), sharex=True,
                                  height_ratios=[1.6, 0.42 * len(tfs)])
    lp = base["log_price"].to_numpy()
    ax.plot(np.arange(a, b + 1), lp[a:b + 1], color="#3a3a38", lw=0.8)
    ax.set_ylabel("cum. return", fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False); ax2.spines[sp].set_visible(False)
    span = b - a + 1
    for i, tf in enumerate(tfs):
        y = len(tfs) - 1 - i
        tok = layers[tf]
        tok = tok[(tok["base_end_bar"] >= a) & (tok["base_start_bar"] <= b)]
        for _, o in tok.iterrows():
            s, e = max(int(o.base_start_bar), a), min(int(o.base_end_bar), b)
            col = UP_COLOR if o.orientation > 0 else DOWN_COLOR
            ax2.add_patch(plt.Rectangle((s + 1, y - 0.36), max(e - s - 2, 1), 0.72, color=col, alpha=0.85, lw=0))
            if (e - s) / span >= min_label_frac:
                ax2.text((s + e) / 2, y, f"{o.pattern_id}{'+' if o.orientation > 0 else '−'}",
                         ha="center", va="center", fontsize=6, color="white")
    ax2.set_yticks(range(len(tfs))); ax2.set_yticklabels(tfs[::-1], fontsize=7)
    ax2.set_ylim(-0.6, len(tfs) - 0.4); ax2.set_xlim(a, b)
    ax2.set_xlabel("1-minute row index", fontsize=8)
    ax2.tick_params(labelsize=7); ax.tick_params(labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=UP_COLOR), plt.Rectangle((0, 0), 1, 1, color=DOWN_COLOR)]
    ax2.legend(handles, ["+ pattern as stored", "− mirrored pattern"], fontsize=6, ncol=2,
               loc="upper right", bbox_to_anchor=(1, 1.18), frameon=False)
    fig.tight_layout()
    if fname:
        fig.savefig(fname, dpi=200)
    return fig


# ---------------------------------------------------------------------------
# Additions: vocabulary statistics, n-gram gains, parent-child composition, one-call summary
# ---------------------------------------------------------------------------
def delta_from_occ(occ: pd.DataFrame, quantile: float = 0.95) -> float:
    """Validation-quantile threshold, identical to prodtw_core.apply_threshold."""
    return float(np.quantile(occ.loc[occ["data_split"] == "validation", "distance"], quantile))


def layer_vocabulary_stats(layers: dict, lo: int, hi: int, rows_per_day: int = 1440) -> pd.DataFrame:
    """Token-level description of each lane: how many tokens per 'day', how many distinct
    signed symbols, how evenly they are used, and how many 1-minute rows one token stands for."""
    out = []
    n_days = (hi - lo + 1) / rows_per_day
    for tf, tok in layers.items():
        if len(tok) == 0:
            continue
        sym = token_symbols(tok)
        _, cnt = np.unique(sym, return_counts=True)
        p = cnt / cnt.sum()
        H = float(-(p * np.log2(p)).sum())
        L = (tok["base_end_bar"] - tok["base_start_bar"] + 1).to_numpy()
        out.append({"timeframe": tf, "tokens": len(tok), "tokens_per_day": len(tok) / n_days,
                    "distinct_symbols": len(cnt), "unigram_entropy_bits": H, "perplexity": 2 ** H,
                    "top1_share": float(p.max()), "plus_share": float((tok["orientation"] > 0).mean()),
                    "rows_per_token_median": float(np.median(L)), "rows_per_token_mean": float(L.mean())})
    return pd.DataFrame(out)


def _ngram_logprob(train_runs, test_runs, n_symbols: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-transition log2 probabilities on Test under an interpolated (Dirichlet back-off)
    n-gram of the given order fitted on Train. Returns (logp_order, logp_order_minus_1)."""
    allsym = np.concatenate(train_runs) if train_runs else np.array([], int)
    uni = np.bincount(allsym, minlength=n_symbols) + 0.5
    uni = uni / uni.sum()
    beta = float(n_symbols)
    # bigram
    C2 = np.zeros((n_symbols, n_symbols))
    for r in train_runs:
        if len(r) > 1:
            np.add.at(C2, (r[:-1], r[1:]), 1)
    P2 = (C2 + beta * uni[None, :]) / (C2.sum(1, keepdims=True) + beta)
    # trigram counts (sparse dict)
    C3 = {}
    for r in train_runs:
        for a, b, c in zip(r[:-2], r[1:-1], r[2:]):
            C3.setdefault((a, b), np.zeros(n_symbols))[c] += 1
    lp_hi, lp_lo = [], []
    for r in test_runs:
        for t in range(order - 1, len(r)):
            y = r[t]
            if order == 2:
                lp_hi.append(np.log2(P2[r[t - 1], y])); lp_lo.append(np.log2(uni[y]))
            else:
                ctx = (r[t - 2], r[t - 1])
                p2 = P2[r[t - 1]]
                c = C3.get(ctx)
                p3 = p2 if c is None else (c + beta * p2) / (c.sum() + beta)
                lp_hi.append(np.log2(p3[y])); lp_lo.append(np.log2(p2[y]))
    return np.asarray(lp_hi), np.asarray(lp_lo)


def ngram_gains(train_runs, test_runs, n_symbols: int, n_perm: int = 200, seed: int = 0) -> dict:
    """Out-of-sample bits/token: bigram over unigram and trigram over bigram, each with a
    within-run permutation null on Test."""
    rng = np.random.default_rng(seed)
    res = {}
    for order, name in [(2, "bigram_vs_unigram"), (3, "trigram_vs_bigram")]:
        hi_, lo_ = _ngram_logprob(train_runs, test_runs, n_symbols, order)
        if len(hi_) == 0:
            continue
        g = float(np.mean(hi_ - lo_))
        null = []
        for _ in range(n_perm):
            h0, l0 = _ngram_logprob(train_runs, _shuffle_runs(test_runs, rng), n_symbols, order)
            null.append(np.mean(h0 - l0))
        null = np.asarray(null)
        res.update({f"{name}_bits": g, f"{name}_null": float(null.mean()),
                    f"{name}_z": float((g - null.mean()) / max(null.std(), 1e-12)), f"{name}_n": len(hi_)})
    return res


def direction_runs(runs: list[np.ndarray]) -> list[np.ndarray]:
    """Collapse signed symbols to direction only (0 = '-', 1 = '+')."""
    return [r % 2 for r in runs]


def nesting_table(coarse: pd.DataFrame, fine: pd.DataFrame, lo: int, hi: int, shift: int = 0) -> pd.DataFrame:
    """One row per fine token whose midpoint falls inside a coarse token:
    parent index/symbol, child symbol and the child's relative position inside the parent."""
    n = hi - lo + 1
    cs, ce = coarse["base_start_bar"].to_numpy() - lo, coarse["base_end_bar"].to_numpy() - lo
    owner = np.full(n, -1)
    for k, (s, e) in enumerate(zip(cs, ce)):
        owner[s:e + 1] = k
    mid = (((fine["base_start_bar"].to_numpy() + fine["base_end_bar"].to_numpy()) // 2) - lo + shift) % n
    k = owner[mid]
    ok = k >= 0
    csym, fsym = token_symbols(coarse), token_symbols(fine)
    return pd.DataFrame({"parent": k[ok], "parent_sym": csym[k[ok]], "child_sym": fsym[ok],
                         "rel_pos": (mid[ok] - cs[k[ok]]) / np.maximum(ce[k[ok]] - cs[k[ok]], 1)})


def _bag(nest: pd.DataFrame, n_symbols: int) -> tuple[np.ndarray, np.ndarray]:
    """Per parent: count vector of child symbols (x) and the parent symbol (y)."""
    if nest.empty:
        return np.zeros((0, n_symbols)), np.zeros(0, int)
    g = nest.groupby("parent")
    y = g["parent_sym"].first().to_numpy()
    X = np.zeros((len(y), n_symbols))
    for i, (_, d) in enumerate(g):
        np.add.at(X[i], d["child_sym"].to_numpy(), 1)
    return X, y


def composition_prediction(train_nest: pd.DataFrame, test_nest: pd.DataFrame, n_symbols: int) -> dict:
    """Can the bag of child tokens predict the parent token (out of sample)?
    Multinomial naive Bayes (Laplace smoothing) on Train parents, scored on Test parents.
    Reported for the full signed symbol and for the parent direction only."""
    Xtr, ytr = _bag(train_nest, n_symbols)
    Xte, yte = _bag(test_nest, n_symbols)
    if len(ytr) < 5 or len(yte) < 3:
        return {"test_parents": len(yte)}
    out = {"train_parents": len(ytr), "test_parents": len(yte)}
    for name, ftr, fte in [("symbol", ytr, yte), ("direction", ytr % 2, yte % 2)]:
        classes = np.unique(ftr)
        prior = np.array([(ftr == c).mean() for c in classes])
        like = np.stack([Xtr[ftr == c].sum(0) + 1.0 for c in classes])
        like = like / like.sum(1, keepdims=True)
        score = np.log(prior)[None, :] + Xte @ np.log(like).T
        pred = classes[score.argmax(1)]
        maj = classes[prior.argmax()]
        out[f"{name}_acc"] = float((pred == fte).mean())
        out[f"{name}_majority"] = float((fte == maj).mean())
    return out


def grammar_summary(occ: pd.DataFrame, base: pd.DataFrame, delta: float | None = None,
                    lanes=("1m", "5m", "15m", "30m", "1h"),
                    pairs=(("1m", "5m"), ("5m", "15m"), ("15m", "30m"), ("30m", "1h")),
                    n_perm: int = 300, mode: str = "quality") -> pd.DataFrame:
    """All relation statistics for one occurrence table (one dataset), in one long table.
    Adjacency stats on Test lanes; n-gram and composition models trained on Train, scored on Test."""
    delta = delta_from_occ(occ) if delta is None else delta
    K = int(occ["pattern_id"].max()) + 1
    L = {s: per_timeframe_layers(occ, base, delta, s, mode)[0] for s in ("train", "test")}
    lo, hi = split_bar_range(base, "test")
    lo_tr, hi_tr = split_bar_range(base, "train")
    rows = []
    for tf in lanes:
        if tf not in L["test"] or tf not in L["train"]:
            continue
        rt, rr = adjacent_runs(L["test"][tf]), adjacent_runs(L["train"][tf])
        st = transition_statistics(rt, n_perm=n_perm)
        g_sym = ngram_gains(rr, rt, 2 * K, n_perm=max(50, n_perm // 3))
        g_dir = ngram_gains(direction_runs(rr), direction_runs(rt), 2, n_perm=max(50, n_perm // 3))
        rows.append({"relation": "adjacent", "lane": tf, "n": st.get("pairs"),
                     "MI_z": st.get("MI_z"), "same_direction": st.get("same_direction"),
                     "same_direction_z": st.get("same_direction_z"),
                     "bigram_gain_bits": g_sym.get("bigram_vs_unigram_bits"),
                     "bigram_gain_z": g_sym.get("bigram_vs_unigram_z"),
                     "trigram_gain_bits": g_sym.get("trigram_vs_bigram_bits"),
                     "trigram_gain_z": g_sym.get("trigram_vs_bigram_z"),
                     "dir_bigram_gain_bits": g_dir.get("bigram_vs_unigram_bits"),
                     "dir_bigram_gain_z": g_dir.get("bigram_vs_unigram_z")})
    for f, c in pairs:
        if not all(t in L[s] and len(L[s][t]) > 2 for t in (f, c) for s in ("train", "test")):
            continue
        cs = cross_scale_nesting(L["test"][c], L["test"][f], lo, hi, n_perm=n_perm)
        comp = composition_prediction(nesting_table(L["train"][c], L["train"][f], lo_tr, hi_tr),
                                      nesting_table(L["test"][c], L["test"][f], lo, hi), 2 * K)
        rows.append({"relation": "parent-child", "lane": f"{f} in {c}", "n": cs["nested_pairs"],
                     "MI_z": cs["MI_z"], "same_direction": cs["same_direction"],
                     "same_direction_z": cs["same_direction_z"],
                     "parent_symbol_acc": comp.get("symbol_acc"), "parent_symbol_majority": comp.get("symbol_majority"),
                     "parent_dir_acc": comp.get("direction_acc"), "parent_dir_majority": comp.get("direction_majority"),
                     "test_parents": comp.get("test_parents")})
    return pd.DataFrame(rows)


def plot_grammar_vs_surrogates(res: pd.DataFrame, title: str = "", fname=None):
    """Real vs surrogate for the four headline statistics. Real = dark filled marker;
    surrogates = grey hollow markers (one shape each). Dashed line = independence/chance level."""
    import matplotlib.pyplot as plt
    panels = [("adjacent", "same_direction", "Adjacent: same direction twice", 0.5),
              ("adjacent", "bigram_gain_bits", "Adjacent: bigram gain, bits/token", 0.0),
              ("parent-child", "same_direction", "Parent–child: same direction", 0.5),
              ("parent-child", "parent_dir_acc", "Parent direction from children", 0.5)]
    styles = {"real": dict(marker="o", color="#1c5cab", mfc="#1c5cab", ms=6, zorder=3),
              "shuffle": dict(marker="s", color="#8a8984", mfc="none", ms=5),
              "phase": dict(marker="^", color="#8a8984", mfc="none", ms=5),
              "gauss": dict(marker="D", color="#8a8984", mfc="none", ms=4.5)}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4))
    axes = axes.ravel()
    for ax, (rel, col, ttl, ref) in zip(axes, panels):
        d = res[res["relation"] == rel]
        lanes = list(dict.fromkeys(d["lane"]))
        x = {l: i for i, l in enumerate(lanes)}
        for k, (ds, st) in enumerate(styles.items()):
            dd = d[d["dataset"] == ds]
            if dd.empty:
                continue
            ax.plot([x[l] + (k - 1.5) * 0.12 for l in dd["lane"]], dd[col], ls="none", label=ds, **st)
        ax.axhline(ref, color="#b4b2a9", lw=0.8, ls="--", zorder=0)
        ax.set_xticks(range(len(lanes))); ax.set_xticklabels([l.replace(" in ", "→") for l in lanes], fontsize=7)
        ax.set_title(ttl, fontsize=8, loc="left"); ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, ncol=4, loc="upper right", bbox_to_anchor=(1, 1))
    if title:
        fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    if fname:
        fig.savefig(fname, dpi=200)
    return fig
