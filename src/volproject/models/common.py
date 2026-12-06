"""Shared pieces for models: smearing, OLS, explicit row selection."""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
import pandas as pd

log = logging.getLogger("models")
FloatArray = npt.NDArray[np.float64]


def smearing_factor(residuals: FloatArray) -> float:
    r"""Duan's smearing estimator of $E[e^{\varepsilon}]$ from log-scale residuals.

    $$\hat s=\frac1n\sum_{i} e^{\hat e_i}, \qquad \widehat{RV}=\exp(\hat y)\,\hat s .$$

    Needed because $E[RV\mid\mathcal F_t]=e^{E[\ln RV\mid\mathcal F_t]}\,E[e^{\varepsilon}\mid\mathcal F_t]$
    and, by Jensen's inequality, $E[e^{\varepsilon}]\ge e^{E[\varepsilon]}=1$.
    """
    res = np.asarray(residuals, dtype=np.float64)
    if res.size == 0 or not np.isfinite(res).all():
        raise ValueError("smearing needs a non-empty array of finite residuals")
    return float(np.exp(res).mean())


def ols(x: FloatArray, y: FloatArray) -> FloatArray:
    r"""Least-squares $\hat\beta=\arg\min\lVert y-X\beta\rVert^2$ (``x`` includes the constant)."""
    if x.shape[0] != y.shape[0] or x.shape[0] < x.shape[1]:
        raise ValueError(f"OLS needs at least as many rows as columns, got {x.shape}")
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return beta


def design(frame: pd.DataFrame, columns: list[str]) -> FloatArray:
    """Design matrix with a leading constant column; raises if any regressor is missing."""
    x = frame[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"non-finite regressors in {columns}")
    return np.column_stack([np.ones(len(frame)), x])


def fit_rows(train: pd.DataFrame, columns: list[str], what: str) -> pd.DataFrame:
    """Rows usable for fitting: realised target and no missing regressor.

    Unrealised targets are excluded by rule; rows with missing regressors (window warm-up) are
    dropped explicitly and the count is logged.
    """
    has_target = train["y"].notna()
    complete = train[columns].notna().all(axis=1)
    dropped = int((has_target & ~complete).sum())
    if dropped:
        log.debug("%s: dropped %d training rows with missing regressors (warm-up)", what, dropped)
    return train.loc[has_target & complete]
