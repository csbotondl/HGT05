"""Statistical tests: hand calculations, agreement with statsmodels, size under the null."""

import numpy as np
import pytest
from scipy import stats as sps

from volproject.evaluation import stats


def test_long_run_variance_by_hand():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    assert stats.long_run_variance(x, 0) == pytest.approx(1.25)
    # gamma_0 = 1.25, gamma_1 = (0.75 - 0.25 + 0.75) / 4 = 0.3125, weight 1 - 1/2
    assert stats.long_run_variance(x, 1) == pytest.approx(1.25 + 2 * 0.5 * 0.3125)
    with pytest.raises(ValueError):
        stats.long_run_variance(x, 4)


def test_diebold_mariano_by_hand_and_edge_cases():
    d = np.array([1.0, 2.0, 3.0, 4.0])
    res = stats.diebold_mariano(d, lags=0, horizon=1)
    raw = 2.5 / np.sqrt(1.25 / 4)
    assert res.stat == pytest.approx(raw * np.sqrt(0.75))  # HLN: (4 + 1 - 2 + 0) / 4
    assert res.p_value == pytest.approx(2 * sps.t.sf(res.stat, df=3))
    assert (res.mean_diff, res.n, res.lags) == (2.5, 4, 0)
    assert stats.diebold_mariano(-d, 0, 1).stat == pytest.approx(-res.stat)
    zero = stats.diebold_mariano(np.zeros(10), 2, 5)
    assert (zero.stat, zero.p_value) == (0.0, 1.0)
    with pytest.raises(ValueError, match="zero variance"):
        stats.diebold_mariano(np.ones(10), 2, 5)
    with pytest.raises(ValueError, match="non-finite"):
        stats.diebold_mariano(np.array([1.0, np.nan, 2.0]), 0, 1)
    with pytest.raises(ValueError, match="HLN"):
        stats.diebold_mariano(d, 0, 5)


def test_diebold_mariano_size_under_overlapping_windows():
    """Mean-zero MA(4) differentials (what 5-day overlapping targets produce): about 5% rejections
    with a lag of 5, and clear over-rejection when the autocorrelation is ignored."""
    rng = np.random.default_rng(0)
    reject5, reject10, reject_naive = 0, 0, 0
    for _ in range(800):
        e = rng.normal(size=1004)
        d = np.convolve(e, np.ones(5) / 5, mode="valid")
        reject5 += stats.diebold_mariano(d, 5, 5).p_value < 0.05
        reject10 += stats.diebold_mariano(d, 10, 5).p_value < 0.05
        reject_naive += stats.diebold_mariano(d, 0, 1).p_value < 0.05
    assert 0.03 < reject10 / 800 < 0.085  # the primary lag: close to nominal
    assert reject10 <= reject5 < 0.12 * 800  # a lag of 5 under-weights the overlap autocovariances
    assert reject_naive / 800 > 0.25


def test_diebold_mariano_matches_a_constant_only_hac_regression():
    import statsmodels.api as sm

    rng = np.random.default_rng(5)
    d = 0.1 + np.convolve(rng.normal(size=404), np.ones(5) / 5, mode="valid")
    res = stats.diebold_mariano(d, 10, 5)
    ref = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": 10, "use_correction": False})
    hln = np.sqrt((400 + 1 - 10 + 20 / 400) / 400)
    assert res.stat == pytest.approx(float(ref.tvalues[0]) * hln, rel=1e-8)
    assert res.mean_diff == pytest.approx(float(ref.params[0]))


def test_holm_by_hand():
    np.testing.assert_allclose(stats.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    np.testing.assert_allclose(stats.holm(np.array([0.5, 0.9])), [1.0, 1.0])
    assert stats.holm(np.array([])).size == 0
    with pytest.raises(ValueError):
        stats.holm(np.array([0.2, 1.2]))


def _series(n: int, seed: int):
    rng = np.random.default_rng(seed)
    f = np.exp(rng.normal(-9, 0.5, n))
    u = np.convolve(rng.normal(size=n + 4), np.ones(5) / 5, mode="valid") * 2e-5
    return f, f + u


def test_mincer_zarnowitz_matches_statsmodels_hac_for_one_series():
    import statsmodels.api as sm

    f, y = _series(400, 1)
    res = stats.mincer_zarnowitz(y, f, np.arange(400), lags=10)
    ref = sm.OLS(y, sm.add_constant(f)).fit(cov_type="HAC", cov_kwds={"maxlags": 10, "use_correction": False})
    np.testing.assert_allclose([res.a, res.b], ref.params, rtol=1e-8)
    np.testing.assert_allclose([res.se_a, res.se_b], ref.bse, rtol=1e-6)
    assert res.r2 == pytest.approx(ref.rsquared) and (res.n, res.n_dates) == (400, 400)
    assert res.p_value > 0.01  # the forecast is calibrated by construction
    biased = stats.mincer_zarnowitz(y, 2.0 * f, np.arange(400), lags=10)
    assert biased.b == pytest.approx(res.b / 2) and biased.p_value < 1e-6


def test_driscoll_kraay_ignores_perfectly_correlated_copies():
    """Two identical tickers carry the information of one: the standard errors must not shrink."""
    f, y = _series(400, 2)
    one = stats.mincer_zarnowitz(y, f, np.arange(400), lags=10)
    two = stats.mincer_zarnowitz(np.tile(y, 2), np.tile(f, 2), np.tile(np.arange(400), 2), lags=10)
    np.testing.assert_allclose(
        [two.a, two.b, two.se_a, two.se_b], [one.a, one.b, one.se_a, one.se_b], rtol=1e-8
    )
    assert two.wald == pytest.approx(one.wald) and two.n == 800 and two.n_dates == 400
    with pytest.raises(ValueError, match="without gaps"):
        stats.mincer_zarnowitz(y, f, np.arange(400) * 2, lags=10)
    with pytest.raises(ValueError, match="too few dates"):
        stats.mincer_zarnowitz(y[:8], f[:8], np.arange(8), lags=10)
    with pytest.raises(ValueError, match="equal length"):
        stats.mincer_zarnowitz(y, f[:-1], np.arange(400), lags=2)
