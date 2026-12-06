"""Windowed means on a (ticker, date)-sorted panel: backward (features) and forward (target)."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]


def _window_mean(x: FloatArray, window: int) -> FloatArray:
    """Mean of each length-``window`` slice of ``x``; entry ``i`` covers ``x[i : i + window]``.

    Each mean is computed from its own slice (no running sum), so a value depends only on the
    numbers inside its window: no drift and no dependence on earlier or later rows.
    """
    if window < 1:
        raise ValueError("window must be >= 1")
    if x.size < window:
        return np.empty(0, dtype=np.float64)
    view = np.lib.stride_tricks.sliding_window_view(x, window)
    return view.mean(axis=1)


def backward_mean(x: FloatArray, window: int) -> FloatArray:
    r"""Trailing mean $\frac1w\sum_{i=0}^{w-1} x_{t-i}$.

    NaN for the first $w-1$ rows and wherever a term is NaN.
    """
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.size >= window:
        out[window - 1 :] = _window_mean(x, window)
    return out


def backward_sum(x: FloatArray, window: int) -> FloatArray:
    r"""Trailing sum $\sum_{i=0}^{w-1} x_{t-i}$ (NaN like ``backward_mean``)."""
    return backward_mean(x, window) * window


def forward_mean(x: FloatArray, horizon: int) -> FloatArray:
    r"""Forward mean $\frac1h\sum_{j=1}^{h} x_{t+j}$; NaN for the last $h$ rows or if any term is NaN.

    The window starts at $t+1$: the value at $t$ itself is never included.
    """
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if x.size > horizon:
        out[: x.size - horizon] = _window_mean(x[1:], horizon)
    return out


def by_ticker(values: pd.Series, tickers: pd.Series, fn: str, window: int) -> pd.Series:
    """Apply ``backward_mean``, ``backward_sum`` or ``forward_mean`` within each ticker.

    The panel must be sorted by (ticker, date); windows never cross a ticker boundary.
    """
    funcs = {"backward_mean": backward_mean, "backward_sum": backward_sum, "forward_mean": forward_mean}
    if fn not in funcs:
        raise ValueError(f"unknown window function: {fn}")
    arr = values.to_numpy(dtype=np.float64)
    codes = tickers.to_numpy()
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    change = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    bounds = np.concatenate(([0], change, [arr.size]))
    for lo, hi in pairwise(bounds):
        out[lo:hi] = funcs[fn](arr[lo:hi], window)
    return pd.Series(out, index=values.index, name=values.name)
