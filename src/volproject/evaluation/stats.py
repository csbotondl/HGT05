r"""Statistical tests on loss series: Diebold-Mariano with HAC errors, Holm's correction,
Mincer-Zarnowitz regressions with Driscoll-Kraay errors. Pure functions on arrays.

Targets overlap ($h=5$ daily origins share days), so loss differentials are serially correlated by
construction; in a panel they are also correlated across tickers on a given day. All standard
errors here are therefore heteroskedasticity- and autocorrelation-consistent, and panel statistics
are computed from cross-sectional sums or means per date.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from volproject.mathutils import chi2_sf, normal_sf, t_sf

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def long_run_variance(x: FloatArray, lags: int) -> float:
    r"""Newey-West (Bartlett kernel) long-run variance of a scalar series:

    $$\hat\omega=\hat\gamma_0+2\sum_{k=1}^{L}\Bigl(1-\frac{k}{L+1}\Bigr)\hat\gamma_k,\qquad
    \hat\gamma_k=\frac1T\sum_{t=k+1}^{T}(x_t-\bar x)(x_{t-k}-\bar x).$$

    The Bartlett weights make $\hat\omega\ge0$. $\operatorname{Var}(\bar x)\approx\hat\omega/T$.
    """
    n = x.size
    if lags < 0 or n <= lags:
        raise ValueError(f"need more observations ({n}) than lags ({lags}) and lags >= 0")
    c = x - x.mean()
    omega = float(c @ c) / n
    for k in range(1, lags + 1):
        omega += 2.0 * (1.0 - k / (lags + 1.0)) * float(c[k:] @ c[:-k]) / n
    return omega


@dataclass(frozen=True)
class DMResult:
    """Diebold-Mariano test of equal expected loss. ``mean_diff`` < 0 favours the first model."""

    mean_diff: float
    stat: float
    p_value: float
    n: int
    lags: int


def diebold_mariano(diff: FloatArray, lags: int, horizon: int) -> DMResult:
    r"""DM test on a loss differential $d_t=L^A_t-L^B_t$ with a Newey-West variance.

    $$DM=\frac{\bar d}{\sqrt{\hat\omega/T}},\qquad
    DM^{*}=DM\cdot\sqrt{\frac{T+1-2h+h(h-1)/T}{T}}\ \sim\ t_{T-1}\ \text{under } H_0:E[d_t]=0 .$$

    $DM^{*}$ is the Harvey-Leybourne-Newbold small-sample correction for an $h$-step forecast;
    the two-sided p-value uses Student's $t$ with $T-1$ degrees of freedom. A differential that
    is identically zero returns statistic 0 and p-value 1.
    """
    d = np.asarray(diff, dtype=np.float64)
    n = d.size
    if not np.isfinite(d).all():
        raise ValueError("loss differential contains non-finite values")
    if horizon < 1 or n < 2:
        raise ValueError("need horizon >= 1 and at least two observations")
    mean = float(d.mean())
    omega = long_run_variance(d, lags)
    if omega <= 0.0:
        if mean == 0.0:
            return DMResult(0.0, 0.0, 1.0, n, lags)
        raise ValueError("loss differential has zero variance but a non-zero mean")
    correction = (n + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / n) / n
    if correction <= 0.0:
        raise ValueError(f"too few observations ({n}) for the HLN correction at horizon {horizon}")
    stat = mean / float(np.sqrt(omega / n)) * float(np.sqrt(correction))
    p = 2.0 * t_sf(abs(stat), n - 1)
    return DMResult(mean, stat, p, n, lags)


def holm(p_values: FloatArray) -> FloatArray:
    r"""Holm's step-down adjusted p-values, controlling the family-wise error rate:

    $$\tilde p_{(i)}=\max_{j\le i}\min\bigl(1,(m-j+1)\,p_{(j)}\bigr)$$

    for the ordered p-values $p_{(1)}\le\dots\le p_{(m)}$; returned in the input order.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.size == 0:
        return p.copy()
    if ((p < 0) | (p > 1)).any() or not np.isfinite(p).all():
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(p, kind="stable")
    m = p.size
    scaled = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adjusted = np.maximum.accumulate(scaled)
    out = np.empty(m, dtype=np.float64)
    out[order] = adjusted
    return out


@dataclass(frozen=True)
class MZResult:
    """Mincer-Zarnowitz regression $RV=a+b\\hat h+u$ and the Wald test of $a=0,\\ b=1$."""

    a: float
    b: float
    se_a: float
    se_b: float
    wald: float
    p_value: float
    r2: float
    n: int
    n_dates: int


def mincer_zarnowitz(realized: FloatArray, forecast: FloatArray, date_index: IntArray, lags: int) -> MZResult:
    r"""OLS of realised on forecast variance with Driscoll-Kraay standard errors.

    With $x_{it}=(1,\hat h_{it})'$, residuals $\hat u_{it}$ and the per-date moment sums
    $s_t=\sum_i x_{it}\hat u_{it}$,

    $$\hat V=(X'X)^{-1}\Bigl[\hat\Gamma_0+\sum_{k=1}^{L}\Bigl(1-\frac{k}{L+1}\Bigr)
    (\hat\Gamma_k+\hat\Gamma_k')\Bigr](X'X)^{-1},\qquad \hat\Gamma_k=\sum_{t}s_ts_{t-k}' .$$

    Summing within a date first makes $\hat V$ robust to any correlation across tickers on the
    same day; the kernel handles serial correlation from overlapping targets. With one ticker
    this is the Newey-West estimator. ``date_index`` holds each row's date as consecutive
    integers $0,\dots,T-1$. The Wald statistic
    $(\hat\beta-\beta_0)'\hat V^{-1}(\hat\beta-\beta_0)$ with $\beta_0=(0,1)'$ is $\chi^2_2$
    under the null of a calibrated forecast.
    """
    y = np.asarray(realized, dtype=np.float64)
    f = np.asarray(forecast, dtype=np.float64)
    idx = np.asarray(date_index, dtype=np.int64)
    if not (y.shape == f.shape == idx.shape) or y.ndim != 1:
        raise ValueError("realized, forecast and date_index must be 1-d and of equal length")
    n_dates = int(idx.max()) + 1 if idx.size else 0
    if idx.size == 0 or idx.min() < 0 or np.unique(idx).size != n_dates:
        raise ValueError("date_index must cover 0..T-1 without gaps")
    if n_dates <= lags + 2:
        raise ValueError("too few dates for the requested number of lags")
    x = np.column_stack([np.ones(y.size), f])
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    resid = y - x @ beta
    moments = np.zeros((n_dates, 2), dtype=np.float64)
    np.add.at(moments, idx, x * resid[:, None])
    meat = moments.T @ moments
    for k in range(1, lags + 1):
        gamma = moments[k:].T @ moments[:-k]
        meat += (1.0 - k / (lags + 1.0)) * (gamma + gamma.T)
    cov = xtx_inv @ meat @ xtx_inv
    delta = beta - np.array([0.0, 1.0])
    wald = float(delta @ np.linalg.solve(cov, delta))
    total = float(((y - y.mean()) ** 2).sum())
    return MZResult(
        a=float(beta[0]),
        b=float(beta[1]),
        se_a=float(np.sqrt(cov[0, 0])),
        se_b=float(np.sqrt(cov[1, 1])),
        wald=wald,
        p_value=chi2_sf(wald, 2),
        r2=1.0 - float(resid @ resid) / total,
        n=int(y.size),
        n_dates=n_dates,
    )


def hac_ols(x: FloatArray, y: FloatArray, lags: int) -> tuple[FloatArray, FloatArray]:
    r"""OLS coefficients of a time-series regression and their Newey-West covariance:

    $$\hat V=(X'X)^{-1}\Bigl[\hat\Gamma_0+\sum_{k=1}^{L}\Bigl(1-\frac{k}{L+1}\Bigr)
    (\hat\Gamma_k+\hat\Gamma_k')\Bigr](X'X)^{-1},\qquad
    \hat\Gamma_k=\sum_t x_t\hat u_t\,\hat u_{t-k}x_{t-k}' .$$

    Rows must be in time order without gaps.
    """
    if x.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] <= x.shape[1] + lags:
        raise ValueError(f"bad shapes for HAC regression: x {x.shape}, y {y.shape}, lags {lags}")
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ (x.T @ y)
    moments = x * (y - x @ beta)[:, None]
    meat = moments.T @ moments
    for k in range(1, lags + 1):
        gamma = moments[k:].T @ moments[:-k]
        meat += (1.0 - k / (lags + 1.0)) * (gamma + gamma.T)
    return beta, xtx_inv @ meat @ xtx_inv


def two_sided_t(t_stat: float, df: int) -> float:
    """Two-sided p-value of a t statistic with ``df`` degrees of freedom."""
    return 2.0 * t_sf(abs(t_stat), df)


def two_sided_normal(z: float) -> float:
    """Two-sided p-value of a standard normal statistic."""
    return 2.0 * normal_sf(abs(z))
