"""Pro-DTW: regularised Procrustes dynamic time warping for multiscale time-series pattern dictionaries."""
from .core import (
    METHODS,
    PAPER_TIMEFRAMES,
    PAPER_WINDOW_LENGTHS,
    PROFILES,
    DistanceEngine,
    MethodSpec,
    PatternConfig,
    apply_threshold,
    build_multiscale,
    coverage_by_topk,
    coverage_table,
    describe_prototypes,
    dictionary_metrics,
    flip_description,
    from_returns,
    load_market_data,
    load_run,
    make_config,
    make_surrogate,
    market_config,
    run_dictionary,
    split_bar_range,
    standardize_returns,
    tokenization_stats,
    tokenize_segment,
)
from .plotting import plot_assignment, plot_dictionary

__version__ = "0.2.0"
