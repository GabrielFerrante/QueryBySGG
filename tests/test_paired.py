import numpy as np
import pytest

from sgal.plots import aggregate, aulc, paired_comparison


def test_aulc_trapezoid_normalized_and_nan():
    assert aulc([0, 1, 2], [0, 1, 1]) == pytest.approx(0.75)           # (0,5 + 1) / 2
    assert aulc([0, 1, 2, 3], [np.nan, 1, 1, 1]) == pytest.approx(1.0)  # o NaN do ciclo 0 sai
    assert aulc([5], [0.3]) == pytest.approx(0.3) and np.isnan(aulc([], []))


def _rows(variant, seed, ys, metric="cov_all"):
    return [{"variant": variant, "seed": float(seed), "cycle": float(c), "n_labeled": 100.0 * (c + 1), metric: y}
            for c, y in enumerate(ys)]


def test_paired_comparison_per_seed_deltas_wins_and_direction():
    rows = []
    for s, (p, q) in enumerate([(0.6, 0.5), (0.7, 0.5), (0.4, 0.5)]):
        rows += _rows("sg_soft_triple", s, [0.1, p]) + _rows("random", s, [0.1, q])
    t = {(r["metric"], r["stat"]): r for r in paired_comparison(rows, ("cov_all",))}
    fin = t[("cov_all", "final")]
    d = np.array([0.1, 0.2, -0.1])
    assert fin["delta_mean"] == pytest.approx(d.mean()) and fin["delta_std"] == pytest.approx(d.std(ddof=1))
    assert fin["wins"] == 2 and fin["n_seeds"] == 3 and fin["alternative"] == "random"
    assert t[("cov_all", "aulc")]["delta_mean"] == pytest.approx(d.mean() / 2)    # metade da área está no ciclo 1
    low = []
    for s in range(3):
        low += _rows("sg_soft_triple", s, [0.2, 0.1], "fill_frac") + _rows("sg_soft_static", s, [0.2, 0.3], "fill_frac")
    r = [x for x in paired_comparison(low, ("fill_frac",)) if x["stat"] == "final"][0]
    assert r["delta_mean"] == pytest.approx(-0.2) and r["wins"] == 3          # menor é melhor


def test_aggregate_uses_sample_std():
    rows = [r for s, y in enumerate([1.0, 2.0, 3.0]) for r in _rows("random", s, [y])]
    assert aggregate(rows, "cov_all")["random"]["std"][0] == pytest.approx(1.0)
