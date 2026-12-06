r"""Time splits for the walk-forward engine. Pure functions.

Vocabulary: an *origin* $t$ is the session at whose close a forecast is made; its target covers
$t+1,\dots,t+h$. A *block* is a run of consecutive origins forecast by one fitted model. The model
of a block is fitted with the information available at ``fit_end`` $=T$, the session just before
the block's first origin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

Freq = Literal["monthly", "annual"]
TARGET_COLUMNS = ("rv_fwd", "y")


@dataclass(frozen=True)
class Block:
    refit_id: str
    fit_end: pd.Timestamp
    first_origin: pd.Timestamp
    last_origin: pd.Timestamp


def positions(calendar: pd.DatetimeIndex, dates: pd.Series) -> np.ndarray:
    """Integer position of each date in the session calendar (raises on a non-session date)."""
    pos = calendar.get_indexer(pd.DatetimeIndex(dates))
    if (pos < 0).any():
        raise ValueError("date not in the session calendar")
    return pos


def position(calendar: pd.DatetimeIndex, date: pd.Timestamp) -> int:
    """Integer position of one session date in the calendar."""
    pos = int(calendar.get_indexer(pd.DatetimeIndex([date]))[0])
    if pos < 0:
        raise ValueError(f"{date} is not a session")
    return pos


def make_blocks(
    calendar: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp, freq: Freq
) -> list[Block]:
    """Blocks covering the origins in ``[start, end]``; a new block starts at the first session of
    each month (``monthly``) or year (``annual``), and at ``start``."""
    if not calendar.is_monotonic_increasing or not calendar.is_unique:
        raise ValueError("calendar must be strictly increasing")
    origins = calendar[(calendar >= start) & (calendar <= end)]
    if len(origins) == 0:
        raise ValueError("no sessions in the forecast range")
    first_pos = position(calendar, origins[0])
    if first_pos == 0:
        raise ValueError("the forecast range starts at the first session: nothing to fit on")
    period = origins.to_period("M" if freq == "monthly" else "Y")
    blocks: list[Block] = []
    for per in period.unique():
        days = origins[period == per]
        fit_end = calendar[position(calendar, days[0]) - 1]
        refit_id = (
            str(per) if days[0] != origins[0] or freq == "annual" or days[0].day <= 7 else f"{per}-partial"
        )
        blocks.append(Block(refit_id, fit_end, days[0], days[-1]))
    return blocks


def training_view(
    data: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    fit_end: pd.Timestamp,
    horizon: int,
    rolling_window: int | None = None,
) -> pd.DataFrame:
    r"""Everything a model may see when it is fitted at $T$ = ``fit_end``.

    Rows with date $\le T$ (optionally only the last ``rolling_window`` sessions). Target columns
    are set to NaN on rows whose target is not fully realised by $T$, i.e. unless
    $\mathrm{pos}(t) + h \le \mathrm{pos}(T)$ (leakage rule 2). Features up to $T$ stay visible:
    they are known at $T$ (a GARCH filter, for example, uses returns up to $T$).
    """
    pos = positions(calendar, data["date"])
    t_pos = position(calendar, fit_end)
    keep = pos <= t_pos
    if rolling_window is not None:
        keep &= pos > t_pos - rolling_window
    view = data.loc[keep].copy()
    unrealised = pos[keep] + horizon > t_pos
    for col in TARGET_COLUMNS:
        if col in view:
            view.loc[unrealised, col] = np.nan
    return view


def realised(train: pd.DataFrame) -> pd.DataFrame:
    """Training rows whose target is realised (non-NaN ``y``)."""
    return train.loc[train["y"].notna()]


def inner_split(
    train: pd.DataFrame, calendar: pd.DatetimeIndex, val_start: pd.Timestamp, embargo: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r"""Split realised training rows into an inner training block and a validation block.

    Validation: origins at or after ``val_start``. Inner training: origins $t$ with
    $\mathrm{pos}(t) + \text{embargo} < \mathrm{pos}(\text{val\_start})$, so at least ``embargo``
    sessions lie strictly between the last training origin and the first validation origin
    (leakage rule 3) and no training target overlaps a validation target when embargo $\ge h$.
    """
    rows = realised(train)
    pos = positions(calendar, rows["date"])
    start = int(calendar.searchsorted(val_start, side="left"))
    val = rows.loc[pos >= start]
    inner = rows.loc[pos + embargo < start]
    if inner.empty or val.empty:
        raise ValueError("inner split produced an empty training or validation block")
    return inner, val
