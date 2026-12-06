"""Data contracts checked at stage boundaries (pandera)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa

_POS = pa.Check.gt(0)

RAW_PRICES = pa.DataFrameSchema(
    {
        "date": pa.Column("datetime64[ns]", coerce=True),
        "ticker": pa.Column(str),
        "open": pa.Column(float, _POS),
        "high": pa.Column(float, _POS),
        "low": pa.Column(float, _POS),
        "close": pa.Column(float, _POS),
        "adj_close": pa.Column(float, _POS),
        "volume": pa.Column("int64", pa.Check.ge(0), coerce=True),
    },
    unique=["ticker", "date"],
    strict=True,
)

CLEAN_PRICES = pa.DataFrameSchema(
    {
        "date": pa.Column("datetime64[ns]", coerce=True),
        "ticker": pa.Column(str),
        "open": pa.Column(float, _POS),
        "high": pa.Column(float, _POS),
        "low": pa.Column(float, _POS),
        "close": pa.Column(float, _POS),
        "prev_close": pa.Column(float, _POS, nullable=True),
        "close_unadj": pa.Column(float, _POS),
        "volume": pa.Column("int64", pa.Check.ge(0), coerce=True),
        "dollar_volume": pa.Column(float, pa.Check.ge(0)),
        "half_day": pa.Column(bool),
        "drop_overnight": pa.Column(bool),
    },
    checks=[
        pa.Check(lambda d: d["high"] >= d["low"], error="high < low"),
        pa.Check(
            lambda d: (d["close"] <= d["high"] * (1 + 1e-9)) & (d["close"] >= d["low"] * (1 - 1e-9)),
            error="close outside [low, high]",
        ),
        pa.Check(
            lambda d: (d["open"] <= d["high"] * (1 + 1e-9)) & (d["open"] >= d["low"] * (1 - 1e-9)),
            error="open outside [low, high]",
        ),
    ],
    unique=["ticker", "date"],
    strict=True,
)

CLEAN_VIX = pa.DataFrameSchema(
    {
        "date": pa.Column("datetime64[ns]", coerce=True, unique=True),
        "vix": pa.Column(float, _POS),
        "vix_filled": pa.Column(bool),
    },
    strict=True,
)


FORECASTS = pa.DataFrameSchema(
    {
        "date": pa.Column("datetime64[ns]", nullable=False),
        "ticker": pa.Column(str, nullable=False),
        "model": pa.Column(str, nullable=False),
        "target_proxy": pa.Column(str, pa.Check.isin(["gk", "r2"]), nullable=False),
        "forecast_var": pa.Column(float, _POS, nullable=False),
        "realized_var": pa.Column(float, _POS, nullable=False),
        "refit_id": pa.Column(str, nullable=False),
    },
    unique=["date", "ticker", "model", "target_proxy"],
    strict=True,
    ordered=True,
)


def assert_sorted_panel(df: pd.DataFrame) -> None:
    """Raise unless ``df`` is sorted by (ticker, date) with dates strictly increasing per ticker."""
    same = df["ticker"].to_numpy()[1:] == df["ticker"].to_numpy()[:-1]
    inc = df["date"].to_numpy()[1:] > df["date"].to_numpy()[:-1]
    if not bool((inc | ~same).all()):
        raise ValueError("panel is not sorted by (ticker, date) with strictly increasing dates")
    if not df["ticker"].is_monotonic_increasing:
        raise ValueError("panel tickers are not grouped in sorted order")


def assert_no_session_gaps(df: pd.DataFrame) -> None:
    """Raise unless every ticker has a row on every session between its first and last date.

    Sessions are the union of all dates in ``df``. Row-based windows (``t+5`` is five rows ahead)
    equal calendar-based ones only under this condition. ``df`` must be sorted by (ticker, date).
    """
    sessions = np.sort(df["date"].unique())
    pos = np.searchsorted(sessions, df["date"].to_numpy())
    same = df["ticker"].to_numpy()[1:] == df["ticker"].to_numpy()[:-1]
    gaps = same & (np.diff(pos) != 1)
    if gaps.any():
        bad = sorted(set(df["ticker"].to_numpy()[1:][gaps]))
        raise ValueError(f"tickers with missing sessions inside their date range: {bad}")


def _finite(s: pd.Series) -> pd.Series:
    return ~s.isin([np.inf, -np.inf])


def dataset_schema(
    features: list[str], not_null: tuple[str, ...] = ("dow", "half_day")
) -> pa.DataFrameSchema:
    """Contract for a model dataset: keys, daily variance, ``features``, and the two target columns.

    Unique ``(date, ticker)``, no extra columns, no infinities, positive variances. Features may be
    NaN (window warm-up) except those in ``not_null``; targets are NaN on each ticker's last rows.
    """
    finite = pa.Check(_finite, error="infinite value")
    return pa.DataFrameSchema(
        {
            "date": pa.Column("datetime64[ns]", nullable=False),
            "ticker": pa.Column(str, nullable=False),
            "var_d": pa.Column(float, [_POS, finite], nullable=True),
            **{c: pa.Column(nullable=c not in not_null, checks=finite) for c in features},
            "rv_fwd": pa.Column(float, [_POS, finite], nullable=True),
            "y": pa.Column(float, finite, nullable=True),
        },
        unique=["date", "ticker"],
        strict=True,
        ordered=True,
    )
