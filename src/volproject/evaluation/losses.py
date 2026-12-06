"""Loss functions on the variance scale. Pure functions on arrays."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def _check(realized: FloatArray, forecast: FloatArray) -> None:
    if realized.shape != forecast.shape:
        raise ValueError("realized and forecast must have the same shape")
    if not (np.isfinite(realized).all() and np.isfinite(forecast).all()):
        raise ValueError("losses need finite inputs")
    if (realized <= 0).any() or (forecast <= 0).any():
        raise ValueError("losses need strictly positive variances")


def qlike(realized: FloatArray, forecast: FloatArray) -> FloatArray:
    r"""QLIKE loss, robust to noise in the variance proxy (Patton, 2011).

    $$\text{QLIKE}(RV,\hat h)=\frac{RV}{\hat h}-\ln\frac{RV}{\hat h}-1 \;\ge 0,$$

    with equality iff $\hat h = RV$. It depends on the pair only through the ratio $RV/\hat h$.
    """
    _check(realized, forecast)
    ratio = realized / forecast
    return ratio - np.log(ratio) - 1.0


def mse(realized: FloatArray, forecast: FloatArray) -> FloatArray:
    r"""Squared error on the variance scale, $(RV-\hat h)^2$ (also proxy-robust; Patton, 2011)."""
    _check(realized, forecast)
    return (realized - forecast) ** 2


def mse_log(realized: FloatArray, forecast: FloatArray) -> FloatArray:
    r"""Squared error in logs, $(\ln RV-\ln\hat h)^2$. **Not** robust to proxy noise; for reference only."""
    _check(realized, forecast)
    return (np.log(realized) - np.log(forecast)) ** 2


LOSSES = {"qlike": qlike, "mse": mse, "mse_log": mse_log}


def r2_vs_benchmark(loss_model: FloatArray, loss_benchmark: FloatArray) -> float:
    r"""Out-of-sample $R^2$ relative to a benchmark: $1-\sum L^{\text{model}}/\sum L^{\text{bench}}$."""
    if loss_model.shape != loss_benchmark.shape:
        raise ValueError("loss arrays must be aligned")
    denom = float(loss_benchmark.sum())
    if not denom > 0:
        raise ValueError("benchmark loss sum must be positive")
    return 1.0 - float(loss_model.sum()) / denom
