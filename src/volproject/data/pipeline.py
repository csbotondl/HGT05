"""The ``data`` stage: raw snapshot (or the smoke fixture) -> clean panel, clean VIX, quality report."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from volproject import paths
from volproject.config import Config
from volproject.data import calendar, clean, schemas
from volproject.data.download import MANIFEST_NAME, latest_snapshot
from volproject.data.io import is_up_to_date, write_parquet_atomic
from volproject.reporting.data_quality import QualityInputs, write_report

log = logging.getLogger("data")


def prices_path() -> Path:
    return paths.INTERIM / "prices.parquet"


def vix_path() -> Path:
    return paths.INTERIM / "vix.parquet"


def load_legacy_raw(tickers: list[str]) -> pd.DataFrame | None:
    """The owner's 2026-10-17 CSV snapshot in the raw-price schema, or None if it is not on disk."""
    files = {t: sorted(paths.LEGACY_RAW_YAHOO.glob(f"{t}_20*.csv")) for t in tickers}
    files = {t: [f for f in fs if "actions" not in f.name] for t, fs in files.items()}
    if not all(files.values()):
        return None
    frames = []
    for t, fs in files.items():
        df = pd.read_csv(fs[-1])
        df["date"] = pd.to_datetime(df["Date"].str[:10])
        df = df.rename(
            columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Adj Close": "adj_close",
                "Volume": "volume",
            }
        )
        df["ticker"] = t
        frames.append(df[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]])
    return schemas.RAW_PRICES.validate(pd.concat(frames, ignore_index=True))


def run_from_frames(
    cfg: Config,
    inp_raw: pd.DataFrame,
    cboe: pd.DataFrame,
    snapshot_name: str,
    *,
    actions: pd.DataFrame | None = None,
    index_close: pd.Series | None = None,
    yahoo_vix_close: pd.Series | None = None,
    legacy_raw: pd.DataFrame | None = None,
) -> None:
    """Clean ``inp_raw``/``cboe`` and write interim files plus the quality report."""
    raw = inp_raw[inp_raw["ticker"].isin(cfg.universe.tickers)].reset_index(drop=True)
    sessions = calendar.nyse_sessions(cfg.sample.start, raw["date"].max().date())
    events = clean.load_events(paths.CORPORATE_EVENTS)
    prices = clean.build_prices(raw, sessions, events)
    vix, counts = clean.build_vix(cboe, sessions, cfg.data.vix_max_ffill_days)
    write_parquet_atomic(prices, prices_path())
    write_parquet_atomic(vix, vix_path())
    log.info("clean panel: %d rows, %d sessions", len(prices), len(sessions))
    inp = QualityInputs(
        snapshot_name=snapshot_name,
        raw=inp_raw,
        sessions=sessions,
        events=events,
        prices=prices,
        cboe=cboe,
        vix_counts=counts,
        actions=actions,
        index_close=index_close,
        yahoo_vix_close=yahoo_vix_close,
        legacy_raw=legacy_raw,
    )
    write_report(cfg, inp)


def run(cfg: Config, force: bool = False) -> None:
    """Full-data entry point: read the latest raw snapshot. Skips if outputs are newer than inputs."""
    snap = latest_snapshot()
    inputs = [snap / MANIFEST_NAME, paths.CORPORATE_EVENTS, paths.DEFAULT_CONFIG]
    outputs = [prices_path(), vix_path(), paths.DATA_QUALITY_REPORT]
    if not force and is_up_to_date(outputs, inputs):
        log.info("up to date; skipping")
        return
    raw = clean.load_raw_prices(snap, [*cfg.universe.tickers, *cfg.universe.cross_check])
    wide = {t: raw[raw["ticker"] == t].set_index("date")["adj_close"] for t in cfg.universe.cross_check}
    run_from_frames(
        cfg,
        raw,
        clean.load_raw_vix(snap),
        snap.name,
        actions=clean.load_raw_actions(snap, cfg.universe.tickers),
        index_close=wide.get("^GSPC"),
        yahoo_vix_close=wide.get("^VIX"),
        legacy_raw=load_legacy_raw(cfg.universe.tickers),
    )
