import numpy as np
import pandas as pd
import pytest

import prodtw as pt

SMALL = dict(
    profile="debug", compute_backend="cpu", n_clusters=6, debug_assignment_cap=300,
    timeframe_factors={"1m": 1, "5m": 5},
    window_lengths={"1m": (30, 60), "5m": (12, 24)},
)


def _returns(n=6000, scale=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_t(5, n) * scale


def _cfg(**kw):
    return pt.make_config("test", "", **{**SMALL, **kw})


def test_from_returns_numpy_and_series():
    r = _returns()
    a = pt.from_returns(r, _cfg())
    idx = pd.date_range("2024-01-01", periods=len(r), freq="min")
    b = pt.from_returns(pd.Series(r, index=idx), _cfg())
    assert len(a) == len(r) and set(a["data_split"]) == {"train", "validation", "test"}
    assert "timestamp" in b.columns and b["timestamp"].iloc[0] == idx[0]


@pytest.mark.parametrize("mode", ["train", "all"])
def test_standardize(mode):
    base = pt.from_returns(_returns(), _cfg(standardize=mode))
    ref = base["data_split"] == "train" if mode == "train" else slice(None)
    assert base.loc[ref, "log_return"].std() == pytest.approx(1.0, rel=1e-6)
    assert base.attrs["standardization"]["mode"] == mode


def test_standardize_none_keeps_values():
    r = _returns()
    base = pt.from_returns(r, _cfg(standardize="none"))
    np.testing.assert_allclose(base["log_return"], r)


def test_standardize_bad_value():
    with pytest.raises(ValueError):
        pt.from_returns(_returns(), _cfg(standardize="zscore"))


def test_run_dictionary_outputs(tmp_path):
    cfg = _cfg(standardize="train")
    res = pt.run_dictionary(pt.from_returns(_returns(), cfg), cfg, "prodtw", seed=1,
                            out_dir=tmp_path, verbose=False)
    P, occ = res["prototypes"], res["occurrences"]
    assert P.shape == (6, cfg.normalized_length)
    for c in ("pattern_id", "distance", "margin", "orientation", "accepted"):
        assert c in occ.columns
    assert 0 <= res["metrics"]["A_te"] <= 1
    assert len(pt.describe_prototypes(P)) == 6


def test_distance_identity_and_inversion():
    cfg = _cfg()
    eng = pt.DistanceEngine(pt.METHODS["prodtw"], cfg)
    x = np.cumsum(np.random.default_rng(1).normal(size=(4, 64)), 1).astype(np.float32) * 0.1
    same = eng.pairs(x, x.copy())
    flip = eng.pairs(x, -x)
    assert np.all(same[:, 0] < 1e-3)
    assert np.all(flip[:, 0] < 1e-3) and np.all(flip[:, 1] == -1)


def test_normprodtw_registered(tmp_path):
    assert pt.METHODS["normprodtw"].znorm and pt.METHODS["normprodtw"].kernel == "prodtw"
    cfg = _cfg(standardize="train")
    res = pt.run_dictionary(pt.from_returns(_returns(), cfg), cfg, "normprodtw", seed=1,
                            out_dir=tmp_path, verbose=False)
    assert res["prototypes"].shape == (6, cfg.normalized_length)


def test_default_is_single_scale():
    cfg = pt.make_config("x")
    assert cfg.timeframe_factors == {"raw": 1}
    scales = pt.build_multiscale(pt.from_returns(_returns(), cfg), cfg)
    assert list(scales) == ["raw"]


def test_multiscale_option():
    cfg = pt.make_config("x", multiscale=True)
    assert cfg.timeframe_factors == pt.PAPER_TIMEFRAMES
    with pytest.raises(ValueError):
        pt.make_config("x", timeframe_factors={"raw": 1, "agg5": 5})   # no window lengths for agg5


def test_run_saves_figures(tmp_path):
    cfg = pt.make_config("x", profile="debug", compute_backend="cpu", n_clusters=6,
                         debug_assignment_cap=300, standardize="train")
    res = pt.run_dictionary(pt.from_returns(_returns(), cfg), cfg, "normprodtw", seed=1,
                            out_dir=tmp_path, verbose=False)
    assert (tmp_path / "dictionary.png").exists() and (tmp_path / "assignment.png").exists()
    assert set(res["occurrences"]["timeframe"]) == {"raw"}
