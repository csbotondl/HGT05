"""Download raw data into an immutable dated snapshot ``data/raw/<YYYY-MM-DD>/``.

Yahoo Finance (``yfinance``, ``auto_adjust=False``) for daily OHLCV and corporate actions; Cboe for
the official VIX history. A snapshot is never overwritten and nothing is re-downloaded silently:
Yahoo revises history, so each snapshot carries a manifest with fetch time, library versions, row
counts and SHA-256 hashes. No cleaning happens here.
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import platform
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd

from volproject import paths
from volproject.config import Config
from volproject.data.io import sha256_file, write_bytes_atomic, write_json_atomic, write_parquet_atomic

log = logging.getLogger("download")

PRICE_COLUMNS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}
MANIFEST_NAME = "manifest.json"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (research data download)"}


def with_retry[T](fn: Callable[[], T], what: str, attempts: int, backoff: float) -> T:
    """Call ``fn``; on failure wait ``backoff * 2**k`` seconds and retry, ``attempts`` times in total."""
    for k in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if k == attempts - 1:
                raise RuntimeError(f"{what}: failed after {attempts} attempts: {exc}") from exc
            wait = backoff * 2**k
            log.warning("%s: attempt %d failed (%s); retrying in %.0fs", what, k + 1, exc, wait)
            time.sleep(wait)
    raise AssertionError("unreachable")


def safe_name(ticker: str) -> str:
    """File-system name of a ticker (``^GSPC`` -> ``_GSPC``)."""
    return ticker.replace("^", "_")


def snapshots() -> list[Path]:
    """All complete snapshot directories (those with a manifest), oldest first."""
    if not paths.RAW.exists():
        return []
    return sorted(p for p in paths.RAW.iterdir() if p.is_dir() and (p / MANIFEST_NAME).exists())


def latest_snapshot() -> Path:
    snaps = snapshots()
    if not snaps:
        raise FileNotFoundError(f"no raw snapshot under {paths.RAW}; run `make download`")
    return snaps[-1]


def _fetch_prices(ticker: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.Ticker(ticker).history(start=str(start), end=str(end), auto_adjust=False, actions=False)
    if raw.empty:
        raise ValueError(f"{ticker}: empty price history")
    missing = set(PRICE_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"{ticker}: missing columns {sorted(missing)}")
    out = raw[list(PRICE_COLUMNS)].rename(columns=PRICE_COLUMNS).reset_index()
    out["date"] = pd.to_datetime(out["Date"].dt.strftime("%Y-%m-%d"))
    return out[["date", *PRICE_COLUMNS.values()]]


def _fetch_actions(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    act = yf.Ticker(ticker).actions
    if act is None or act.empty:
        return pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "dividends": [], "stock_splits": []})
    act = act.reset_index()
    act["date"] = pd.to_datetime(act["Date"].dt.strftime("%Y-%m-%d"))
    cols = {"Dividends": "dividends", "Stock Splits": "stock_splits"}
    return act.rename(columns=cols)[["date", *[c for c in cols.values() if c in act.rename(columns=cols)]]]


def _fetch_cboe(url: str) -> bytes:
    import requests

    resp = requests.get(url, headers=HTTP_HEADERS, timeout=60)
    resp.raise_for_status()
    if b"DATE" not in resp.content[:200]:
        raise ValueError("Cboe VIX file does not start with the expected header")
    return resp.content


def parse_cboe(content: bytes) -> pd.DataFrame:
    """Parse Cboe's ``VIX_History.csv`` (``DATE,OPEN,HIGH,LOW,CLOSE``; dates ``MM/DD/YYYY``)."""
    raw = pd.read_csv(io.BytesIO(content))
    raw.columns = [c.strip().lower() for c in raw.columns]
    expected = ["date", "open", "high", "low", "close"]
    if list(raw.columns) != expected:
        raise ValueError(f"unexpected Cboe columns: {list(raw.columns)}")
    raw["date"] = pd.to_datetime(raw["date"], format="%m/%d/%Y")
    return raw


def _versions() -> dict[str, str]:
    import pyarrow
    import yfinance

    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "pyarrow": pyarrow.__version__,
        "yfinance": yfinance.__version__,
    }


def _entry(path: Path, root: Path, source: str, df: pd.DataFrame) -> dict[str, Any]:
    return {
        "file": str(path.relative_to(root)),
        "source": source,
        "rows": len(df),
        "first_date": str(df["date"].min().date()) if len(df) else None,
        "last_date": str(df["date"].max().date()) if len(df) else None,
        "sha256": sha256_file(path),
    }


def download_snapshot(cfg: Config, *, today: dt.date | None = None, new: bool = False) -> Path:
    """Create a snapshot if none exists (or if ``new``); otherwise return the latest one untouched.

    ``end`` is today's date and exclusive, so a possibly incomplete bar for today is never stored.
    """
    existing = snapshots()
    if existing and not new:
        log.info(
            "raw snapshot %s exists; not re-downloading (pass --new-snapshot to fetch again)",
            existing[-1].name,
        )
        return existing[-1]
    today = today or dt.date.today()
    final = paths.RAW / today.isoformat()
    if (final / MANIFEST_NAME).exists():
        raise FileExistsError(f"snapshot {final} already exists and snapshots are immutable")
    work = paths.RAW / f".{today.isoformat()}.partial"
    retry = {"attempts": cfg.data.max_retries, "backoff": cfg.data.backoff_seconds}
    entries: list[dict[str, Any]] = []
    for ticker in [*cfg.universe.tickers, *cfg.universe.cross_check]:
        p_path = work / "yahoo" / f"{safe_name(ticker)}.parquet"
        if not p_path.exists():
            df = with_retry(
                lambda t=ticker: _fetch_prices(t, cfg.sample.start, today), f"{ticker} prices", **retry
            )
            write_parquet_atomic(df, p_path)
            time.sleep(0.5)
        entries.append(
            _entry(p_path, work, f"yfinance history auto_adjust=False [{ticker}]", pd.read_parquet(p_path))
        )
        if ticker.startswith("^"):
            continue
        a_path = work / "yahoo" / f"{safe_name(ticker)}_actions.parquet"
        if not a_path.exists():
            act = with_retry(lambda t=ticker: _fetch_actions(t), f"{ticker} actions", **retry)
            write_parquet_atomic(act, a_path)
            time.sleep(0.5)
        entries.append(_entry(a_path, work, f"yfinance actions [{ticker}]", pd.read_parquet(a_path)))
        log.info("%s: %d rows", ticker, entries[-2]["rows"])
    csv_path = work / "cboe" / "VIX_History.csv"
    if not csv_path.exists():
        content = with_retry(lambda: _fetch_cboe(cfg.data.vix_url), "Cboe VIX", **retry)
        write_bytes_atomic(content, csv_path)
    vix = parse_cboe(csv_path.read_bytes())
    entries.append(_entry(csv_path, work, cfg.data.vix_url, vix))
    manifest = {
        "fetched_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "end_exclusive": today.isoformat(),
        "versions": _versions(),
        "files": entries,
    }
    write_json_atomic(manifest, work / MANIFEST_NAME)
    work.rename(final)
    log.info("snapshot written: %s (%d files)", final, len(entries))
    return final
