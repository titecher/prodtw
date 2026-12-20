"""Figures for a dictionary run: the learned dictionary and its assignment to a series."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .core import describe_prototypes, split_bar_range, tokenize_segment


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("plotting needs matplotlib: pip install matplotlib") from e
    return plt


def plot_dictionary(res: dict, ncol: int = 6, save: str | Path | None = None):
    """Grid of the K dictionary elements.

    Panel title: element number, up/down sequence, and number of accepted occurrences.
    Returns the matplotlib Figure.
    """
    plt = _plt()
    P = np.asarray(res["prototypes"])
    K = len(P)
    desc = describe_prototypes(P)
    occ = res["occurrences"]
    counts = np.bincount(occ.loc[occ["accepted"], "pattern_id"].to_numpy(), minlength=K)
    nrow = int(np.ceil(K / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.4 * ncol, 2.0 * nrow), squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= K:
            ax.axis("off")
            continue
        ax.plot(P[k], color="black", lw=1.8)
        ax.set_title(f"#{k}  {desc[k]}  ({counts[k]})", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Dictionary (K = {K}); title: number, shape, accepted occurrences")
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def plot_assignment(res: dict, base: pd.DataFrame, split: str = "test", start: int | None = None,
                    length: int = 1440, save: str | Path | None = None):
    """The series (top) and the dictionary elements assigned to it (bottom).

    One row per timeframe when there are several, otherwise one row per window length.
    Each row shows non-overlapping accepted occurrences; blue = as in the dictionary,
    red = flipped. ``start`` is a bar index (default: start of ``split``); ``length`` bars are shown.
    Returns the matplotlib Figure.
    """
    plt = _plt()
    occ = res["occurrences"]
    delta = res["metrics"]["delta"]
    lo_split, hi_split = split_bar_range(base, split)
    lo = lo_split if start is None else int(start)
    hi = min(hi_split, lo + int(length) - 1)

    sel = occ[occ["accepted"] & (occ["base_start_bar"] >= lo) & (occ["base_end_bar"] <= hi)]
    by_tf = occ["timeframe"].nunique() > 1
    key = "timeframe" if by_tf else "window_length_bars"
    rows = list(dict.fromkeys(occ[key])) if by_tf else sorted(occ[key].unique())
    labels = [str(r) if by_tf else f"L={r}" for r in rows]

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 2.2 + 0.55 * len(rows) + 2.2), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 0.55 * len(rows) + 0.6]})
    y = base["log_return"].iloc[lo:hi + 1].fillna(0.0).cumsum().to_numpy()
    x = np.arange(lo, hi + 1)
    a1.plot(x, y, color="black", lw=0.8)
    a1.set_ylabel("cumulative value")
    for i, r in enumerate(rows):
        tok = tokenize_segment(sel[sel[key] == r], lo, hi, delta, mode="quality")
        for _, t in tok.iterrows():
            a, b = int(t["base_start_bar"]), int(t["base_end_bar"])
            a2.barh(i, b - a + 1, left=a, height=0.8, edgecolor="white", lw=0.5,
                    color="#2f7fd1" if t["orientation"] > 0 else "#e05252")
            if (b - a + 1) >= 0.012 * (hi - lo + 1):
                a2.text((a + b + 1) / 2, i, str(int(t["pattern_id"])), ha="center", va="center",
                        color="white", fontsize=7)
    a2.set_yticks(range(len(rows)), labels)
    a2.invert_yaxis()
    a2.set_xlim(lo, hi + 1)
    if "timestamp" in base.columns:
        ticks = np.linspace(lo, hi, 6).astype(int)
        a2.set_xticks(ticks, pd.to_datetime(base["timestamp"].iloc[ticks]).dt.strftime("%m-%d %H:%M"))
    else:
        a2.set_xlabel("index")
    a2.set_title("number = dictionary element;  blue = as in dictionary,  red = flipped",
                 fontsize=9, loc="right")
    a1.set_title(f"Assignment to the {split} period (bars {lo}-{hi})")
    fig.tight_layout()
    if save is not None:
        fig.savefig(save, dpi=150, bbox_inches="tight")
    return fig


def _plot_run(res: dict, base: pd.DataFrame) -> None:
    """Called by run_dictionary(plot=True): save both figures in the run folder and show them."""
    try:
        import matplotlib
        plt = _plt()
    except ImportError:
        import warnings
        warnings.warn("matplotlib is not installed; skipping figures (pip install matplotlib)")
        return
    d = Path(res["dir"])
    figs = [plot_dictionary(res, save=d / "dictionary.png"),
            plot_assignment(res, base, save=d / "assignment.png")]
    backend = matplotlib.get_backend().lower()
    if "inline" in backend or ("agg" not in backend and "pdf" not in backend and "svg" not in backend):
        plt.show()
    else:
        for f in figs:
            plt.close(f)
