"""Shared builders for tests (synthetic data is allowed only here and in test files)."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
import pandas as pd

from volproject import paths, smoke
from volproject.data import calendar, clean
from volproject.features import build
from volproject.targets.proxy import daily_variance


def fixture_inputs():
    """Config, clean prices, clean VIX and floors for the committed smoke fixture."""
    cfg = smoke.smoke_config()
    raw, cboe = smoke.load_fixture()
    sessions = calendar.nyse_sessions(cfg.sample.start, raw["date"].max().date())
    prices = clean.build_prices(raw, sessions, clean.load_events(paths.CORPORATE_EVENTS))
    vix, _ = clean.build_vix(cboe, sessions, cfg.data.vix_max_ffill_days)
    floors = build.fit_floors(
        daily_variance(prices), prices["date"], pd.Timestamp(cfg.sample.dev_end), cfg.target
    )
    return cfg, prices, vix, floors


def fixture_dataset(proxy: str = "gk"):
    cfg, prices, vix, floors = fixture_inputs()
    ds, _ = build.build_dataset(prices, vix, floors, cfg.target, cfg.universe.etf, proxy)  # type: ignore[arg-type]
    return cfg, ds


class RecordingModel:
    """A Forecaster that records exactly what it is shown and predicts the monthly HAR component."""

    def __init__(self, name: str = "recorder") -> None:
        self.name = name
        self.config: dict[str, Any] = {}
        self.fits: list[pd.DataFrame] = []
        self.predicts: list[pd.DataFrame] = []

    def fit(self, train: pd.DataFrame) -> Self:
        self.fits.append(train.copy())
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        self.predicts.append(X.copy())
        return pd.Series(np.exp(X["log_rv_m"].to_numpy()), index=X.index)
