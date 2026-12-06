"""Typed wrappers around numpy ufuncs applied to pandas objects (numpy stubs lose the Series type)."""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR: float = 252.0


def ln(s: pd.Series) -> pd.Series:
    """Natural log of a Series, index preserved."""
    return cast(pd.Series, np.log(s))


def exp(s: pd.Series) -> pd.Series:
    """Exponential of a Series, index preserved."""
    return cast(pd.Series, np.exp(s))


def t_sf(x: float, df: float) -> float:
    """Upper tail probability of Student's t with ``df`` degrees of freedom."""
    from scipy import stats

    return float(stats.t.sf(x, df=df))


def chi2_sf(x: float, df: float) -> float:
    """Upper tail probability of the chi-squared distribution with ``df`` degrees of freedom."""
    from scipy import stats

    return float(stats.chi2.sf(x, df=df))


def normal_sf(x: float) -> float:
    """Upper tail probability of the standard normal distribution."""
    from scipy import stats

    return float(stats.norm.sf(x))
