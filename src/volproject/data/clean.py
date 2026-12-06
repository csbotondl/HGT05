"""Raw snapshot -> clean panel. Pure transformations plus thin loaders.

Cleaning decisions (DECISIONS.md): prices are put on one split- and dividend-adjusted basis with
the factor ``adj_close / close``; the NYSE calendar is the master index; nothing is imputed for
equities; VIX may be forward-filled across at most ``vix_max_ffill_days`` sessions; spin-off
ex-dates are flagged so that the overnight term is dropped there.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from volproject.data import schemas
from volproject.data.download import parse_cboe, safe_name

log = logging.getLogger("clean")

OHLC = ["open", "high", "low", "close"]


def load_raw_prices(snapshot: Path, tickers: list[str]) -> pd.DataFrame:
    """Read the per-ticker raw files of a snapshot into one long frame (validated, not modified)."""
    frames = []
    for t in tickers:
        df = pd.read_parquet(snapshot / "yahoo" / f"{safe_name(t)}.parquet")
        df.insert(1, "ticker", t)
        frames.append(df)
    return schemas.RAW_PRICES.validate(pd.concat(frames, ignore_index=True))


def load_raw_actions(snapshot: Path, tickers: list[str]) -> pd.DataFrame:
    """Read corporate actions; tickers without splits have no ``stock_splits`` column in the raw file."""
    frames = []
    for t in tickers:
        df = pd.read_parquet(snapshot / "yahoo" / f"{safe_name(t)}_actions.parquet")
        for col in ("dividends", "stock_splits"):
            if col not in df:
                df[col] = 0.0
        df.insert(1, "ticker", t)
        frames.append(df[["date", "ticker", "dividends", "stock_splits"]])
    return pd.concat(frames, ignore_index=True)


def load_raw_vix(snapshot: Path) -> pd.DataFrame:
    return parse_cboe((snapshot / "cboe" / "VIX_History.csv").read_bytes())


def load_events(path: Path) -> pd.DataFrame:
    """Load ``configs/corporate_events.yaml``: ticker, date, type, treatment, note, yahoo_split."""
    raw: dict[str, Any] = yaml.safe_load(path.read_text())
    ev = pd.DataFrame(raw["events"])
    ev["date"] = pd.to_datetime(ev["date"])
    if "yahoo_split" not in ev:
        ev["yahoo_split"] = float("nan")
    allowed_types, allowed_treat = {"spinoff", "split", "news"}, {"drop_overnight", "none"}
    if not set(ev["type"]) <= allowed_types or not set(ev["treatment"]) <= allowed_treat:
        raise ValueError("corporate_events.yaml: unknown type or treatment")
    if ev.duplicated(["ticker", "date"]).any():
        raise ValueError("corporate_events.yaml: duplicate (ticker, date)")
    return ev[["ticker", "date", "type", "treatment", "note", "yahoo_split"]]


def adjust_prices(raw: pd.DataFrame) -> pd.DataFrame:
    r"""Put OHLC on the dividend- and split-adjusted basis.

    $$P^{adj}_t = P_t \cdot \frac{\text{AdjClose}_t}{\text{Close}_t}, \quad P \in \{O, H, L, C\}.$$

    Yahoo's ``close`` is already split-adjusted, so the factor only removes dividends (and Yahoo's
    spin-off adjustments). ``close_unadj`` keeps the split-only close; ``dollar_volume`` is
    ``close_unadj * volume``, which is invariant to splits because both are split-adjusted.
    """
    out = raw[["date", "ticker"]].copy()
    factor = raw["adj_close"] / raw["close"]
    for col in OHLC:
        out[col] = raw[col] * factor
    out["close_unadj"] = raw["close"]
    out["volume"] = raw["volume"]
    out["dollar_volume"] = raw["close"] * raw["volume"].astype(float)
    return out


def build_prices(raw: pd.DataFrame, sessions: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Clean equity panel on the NYSE calendar, sorted by (ticker, date).

    Fails loudly if any ticker is missing a session or has a date that is not a session: equities
    are never imputed. Adds ``prev_close`` (adjusted close of the previous session, NaN on a
    ticker's first row), ``half_day`` and ``drop_overnight`` (spin-off ex-dates).
    """
    raw = raw.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    sess = pd.DatetimeIndex(sessions["date"])
    for ticker, grp in raw.groupby("ticker", sort=False):
        dates = pd.DatetimeIndex(grp["date"])
        missing, extra = sess.difference(dates), dates.difference(sess)
        if len(missing) or len(extra):
            first = [*missing[:3], *extra[:3]]
            raise ValueError(
                f"{ticker}: {len(missing)} missing sessions, {len(extra)} non-session dates (first: {first})"
            )
    out = adjust_prices(raw)
    out["prev_close"] = out.groupby("ticker", sort=False)["close"].shift(1)
    out = out.merge(sessions, on="date", how="left", validate="many_to_one")
    drops = events.loc[events["treatment"] == "drop_overnight", ["ticker", "date"]].assign(
        drop_overnight=True
    )
    out = out.merge(drops, on=["ticker", "date"], how="left", validate="one_to_one")
    out["drop_overnight"] = out["drop_overnight"].eq(True)
    in_panel = drops["ticker"].isin(out["ticker"]) & drops["date"].between(
        out["date"].min(), out["date"].max()
    )
    if int(out["drop_overnight"].sum()) != int(in_panel.sum()):
        raise ValueError("a drop_overnight event does not match any (ticker, session) row: check its date")
    out["half_day"] = out["half_day"].astype(bool)
    cols = [
        "date",
        "ticker",
        *OHLC,
        "prev_close",
        "close_unadj",
        "volume",
        "dollar_volume",
        "half_day",
        "drop_overnight",
    ]
    out = schemas.CLEAN_PRICES.validate(out[cols])
    schemas.assert_sorted_panel(out)
    return out


def build_vix(
    cboe: pd.DataFrame, sessions: pd.DataFrame, max_ffill: int
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Align the Cboe VIX close to the NYSE sessions.

    Rows on non-session days are dropped; a missing session is forward-filled across at most
    ``max_ffill`` sessions and flagged in ``vix_filled``. Anything still missing raises. Returns the
    clean frame and counts for the log (``dropped_non_session``, ``filled``).
    """
    if cboe["date"].duplicated().any():
        raise ValueError("Cboe VIX has duplicate dates")
    sess = pd.DatetimeIndex(sessions["date"])
    close = cboe.set_index("date")["close"].astype(float).sort_index()
    in_range = close.loc[sess.min() : sess.max()]
    counts = {"dropped_non_session": int((~in_range.index.isin(sess)).sum())}
    # sessions only: a fill can only come from an earlier session, never from a non-session row
    aligned = close.reindex(sess)
    filled = aligned.ffill(limit=max_ffill) if max_ffill > 0 else aligned
    if filled.isna().any():
        bad = filled.index[filled.isna()]
        raise ValueError(
            f"VIX missing on {len(bad)} sessions after forward-filling {max_ffill} day(s): {list(bad[:5])}"
        )
    counts["filled"] = int(aligned.isna().sum())
    out = pd.DataFrame({"date": sess, "vix": filled.to_numpy(), "vix_filled": aligned.isna().to_numpy()})
    return schemas.CLEAN_VIX.validate(out), counts
