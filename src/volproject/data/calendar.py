"""NYSE trading calendar: the master date index for every join."""

from __future__ import annotations

import datetime as dt

import pandas as pd


def nyse_sessions(start: dt.date, end: dt.date) -> pd.DataFrame:
    """Return one row per NYSE session in ``[start, end]``: ``date`` and a ``half_day`` flag.

    A half day is a session that closes before the regular 16:00 New York close.
    """
    import pandas_market_calendars as mcal

    cal = mcal.get_calendar("NYSE")
    sched = cal.schedule(start_date=str(start), end_date=str(end))
    if sched.empty:
        raise ValueError(f"no NYSE sessions between {start} and {end}")
    early = cal.early_closes(sched).index
    out = pd.DataFrame({"date": pd.DatetimeIndex(sched.index).tz_localize(None).normalize()})
    out["half_day"] = out["date"].isin(pd.DatetimeIndex(early).tz_localize(None).normalize())
    return out
