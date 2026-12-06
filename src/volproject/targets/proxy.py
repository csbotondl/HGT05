"""Daily variance proxies. Pure functions; everything here is known at the close of day $t$."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volproject.mathutils import ln

GK_COEF: float = 2.0 * float(np.log(2.0)) - 1.0


def garman_klass(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    r"""Garman-Klass open-to-close variance.

    $$\hat\sigma^2_{GK,t} = \tfrac12(\ln H_t - \ln L_t)^2 - (2\ln 2 - 1)(\ln C_t - \ln O_t)^2 .$$

    Non-negative because $|\ln C_t/O_t| \le \ln H_t/L_t$ and $2\ln 2 - 1 < \tfrac12$.
    """
    hl = ln(high) - ln(low)
    co = ln(close) - ln(open_)
    return 0.5 * hl**2 - GK_COEF * co**2


def overnight_sq(open_: pd.Series, prev_close: pd.Series) -> pd.Series:
    r"""Squared overnight log return $(\ln O_t - \ln C_{t-1})^2$ (NaN where ``prev_close`` is NaN)."""
    return (ln(open_) - ln(prev_close)) ** 2


def daily_variance(prices: pd.DataFrame) -> pd.DataFrame:
    r"""Both daily variance proxies for a clean price panel (rows aligned with ``prices``).

    Primary proxy (overnight gap plus Garman-Klass):
    $$\hat\sigma^2_t = (\ln O_t - \ln C_{t-1})^2 + \hat\sigma^2_{GK,t}.$$

    Robustness proxy (squared close-to-close return): $\hat\sigma^2_t = r_t^2$,
    $r_t = \ln C_t - \ln C_{t-1}$.

    On rows flagged ``drop_overnight`` (spin-off ex-dates, where Yahoo's approximate adjustment
    leaves a spurious gap) the overnight term is set to zero in both proxies: the primary proxy is
    the GK term alone and the robustness proxy is $(\ln C_t - \ln O_t)^2$.

    Returns columns ``ret`` ($r_t$), ``ret_on`` (signed overnight return), ``var_on``, ``var_gk``,
    ``var`` (primary) and ``var_r2``. A ticker's first row has NaN in everything but ``var_gk``.
    """
    drop = prices["drop_overnight"].to_numpy(dtype=bool)
    ret_on = ln(prices["open"]) - ln(prices["prev_close"])
    ret_oc = ln(prices["close"]) - ln(prices["open"])
    ret_on = ret_on.mask(drop & ret_on.notna(), 0.0)
    out = pd.DataFrame(index=prices.index)
    out["ret"] = ret_on + ret_oc
    out["ret_on"] = ret_on
    out["var_on"] = ret_on**2
    out["var_gk"] = garman_klass(prices["open"], prices["high"], prices["low"], prices["close"])
    out["var"] = out["var_on"] + out["var_gk"]
    out["var_r2"] = out["ret"] ** 2
    return out


def fit_floor(values: pd.Series, quantile: float) -> float:
    """Floor for a variance proxy: the ``quantile`` of its strictly positive, finite values.

    Called on development-period rows only (leakage rule 4).
    """
    x = values.to_numpy(dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size == 0:
        raise ValueError("cannot fit a floor: no positive finite values")
    return float(np.quantile(x, quantile))


def apply_floor(values: pd.Series, floor: float) -> tuple[pd.Series, int]:
    """Replace values below ``floor`` by ``floor`` (NaN stays NaN); return the series and the hit count."""
    if not floor > 0:
        raise ValueError("floor must be positive")
    hits = values < floor
    return values.mask(hits, floor), int(hits.sum())
