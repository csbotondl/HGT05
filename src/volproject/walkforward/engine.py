"""The single walk-forward engine: every model is driven by ``walk_forward``. Pure (no I/O)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from volproject.models.base import Forecaster
from volproject.walkforward.splits import TARGET_COLUMNS, Block, training_view

log = logging.getLogger("walkforward")

STORE_COLUMNS = ["date", "ticker", "model", "target_proxy", "forecast_var", "realized_var", "refit_id"]


@dataclass(frozen=True)
class FitRecord:
    """What was passed to one ``fit`` call; checked by the train-only test (leakage rule 4)."""

    model: str
    refit_id: str
    fit_end: pd.Timestamp
    n_rows: int
    min_date: pd.Timestamp
    max_date: pd.Timestamp
    max_target_origin: pd.Timestamp
    first_origin: pd.Timestamp


def forecast_block(
    model: Forecaster,
    data: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    block: Block,
    horizon: int,
    target_proxy: str,
    rolling_window: int | None = None,
) -> tuple[pd.DataFrame, FitRecord]:
    """Fit ``model`` with the information at ``block.fit_end`` and forecast the block's origins.

    The model never receives target columns for the block, nor any row after ``fit_end`` when it
    is fitted. Forecasts must be finite and positive.
    """
    train = training_view(data, calendar, block.fit_end, horizon, rolling_window)
    with_target = train.loc[train["y"].notna(), "date"]
    if with_target.empty:
        raise ValueError(
            f"{model.name} {block.refit_id}: no realised training targets at {block.fit_end.date()}"
        )
    record = FitRecord(
        model=model.name,
        refit_id=block.refit_id,
        fit_end=block.fit_end,
        n_rows=len(train),
        min_date=train["date"].min(),
        max_date=train["date"].max(),
        max_target_origin=with_target.max(),
        first_origin=block.first_origin,
    )
    model.fit(train)
    in_block = (data["date"] >= block.first_origin) & (data["date"] <= block.last_origin)
    x = data.loc[in_block].drop(columns=[c for c in TARGET_COLUMNS if c in data.columns])
    pred = model.predict(x)
    if not pred.index.equals(x.index):
        raise ValueError(f"{model.name}: predict must return a Series indexed like X")
    values = pred.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{model.name} {block.refit_id}: non-finite or non-positive variance forecast")
    out = pd.DataFrame(
        {
            "date": x["date"].to_numpy(),
            "ticker": x["ticker"].to_numpy(),
            "model": model.name,
            "target_proxy": target_proxy,
            "forecast_var": values,
            "realized_var": data.loc[in_block, "rv_fwd"].to_numpy(),
            "refit_id": block.refit_id,
        }
    )
    return out[STORE_COLUMNS], record


def walk_forward(
    factory: Callable[[], Forecaster],
    data: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    blocks: Iterable[Block],
    horizon: int,
    target_proxy: str,
    rolling_window: int | None = None,
    done: Callable[[Block], bool] | None = None,
    on_block: Callable[[Block, pd.DataFrame, FitRecord], None] | None = None,
) -> list[tuple[pd.DataFrame, FitRecord]]:
    """Run one model over all blocks. A fresh model comes from ``factory`` for every block.

    ``done(block)`` lets the caller skip blocks whose output already exists (resumability);
    ``on_block`` is called after each block (the I/O shell stores the part file there).
    """
    results: list[tuple[pd.DataFrame, FitRecord]] = []
    for block in blocks:
        if done is not None and done(block):
            continue
        fc, rec = forecast_block(factory(), data, calendar, block, horizon, target_proxy, rolling_window)
        log.info("%s %s: fit to %s, %d forecasts", rec.model, block.refit_id, block.fit_end.date(), len(fc))
        if on_block is not None:
            on_block(block, fc, rec)
        results.append((fc, rec))
    return results
