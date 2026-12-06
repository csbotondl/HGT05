# pyright: basic
# (table plumbing on pandas frames; the statistics in stats.py, losses.py, summary.py stay strict)
"""The ``evaluate`` stage: every table of losses, tests and breakdowns for one scope.

Reads the forecast store, plus the per-date VIX regime labels written by the ``features`` stage
(a classification of dates, not a forecast). Out-of-sample evaluation is refused before the freeze.
"""

from __future__ import annotations

import logging

import pandas as pd

from volproject import paths
from volproject.config import Config
from volproject.data.io import write_csv_atomic
from volproject.evaluation import tables
from volproject.evaluation.summary import leakage_alarms, loss_table
from volproject.features.pipeline import regimes_path
from volproject.reporting import figures

log = logging.getLogger("evaluate")

REGIME_CONTRAST = ("high", "low")  # label names written by ``regime_labels``
SHAP_MODEL = "lgbm_log"  # the model whose SHAP values are drawn


def scope_store(cfg: Config, scope: str) -> pd.DataFrame:
    """Forecasts of one scope: the validation window (``dev``) or everything from ``oos_start``."""
    store = pd.read_parquet(paths.FORECAST_STORE)
    if scope == "dev":
        start, end = pd.Timestamp(cfg.sample.val_start), pd.Timestamp(cfg.sample.val_end)
        return store.loc[(store["date"] >= start) & (store["date"] <= end)]
    if scope != "oos":
        raise ValueError(f"unknown scope {scope!r}")
    from volproject.walkforward.freeze import require_frozen

    require_frozen(cfg)
    out = store.loc[store["date"] >= pd.Timestamp(cfg.sample.oos_start)]
    if out.empty:
        raise ValueError("the forecast store has no out-of-sample forecasts")
    return out


def period_labels(cfg: Config, scope: str, dates: pd.DatetimeIndex) -> pd.Series:
    """Sub-period of each date: the configured out-of-sample sub-periods, or calendar years for
    the development scope."""
    if scope == "dev":
        return pd.Series(dates.year.astype(str), index=dates)
    labels = pd.Series(pd.NA, index=dates, dtype="object")
    for name, (start, end) in cfg.evaluation.subperiods.items():
        labels[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))] = name
    return labels


def regime_labels(dates: pd.DatetimeIndex) -> pd.Series:
    """``high`` / ``low``: VIX at the origin above or below the median of earlier calendar years."""
    regimes = pd.read_parquet(regimes_path()).set_index("date").reindex(dates)
    labels = pd.Series(pd.NA, index=dates, dtype="object")
    known = regimes["train_median"].notna().to_numpy()
    high = (regimes["vix"] > regimes["train_median"]).to_numpy(dtype=bool)
    labels[known & high] = "high"
    labels[known & ~high] = "low"
    if not known.all():
        log.warning(
            "%d dates have no VIX regime (no earlier year to take a median from)", int((~known).sum())
        )
    return labels


def _write(table: pd.DataFrame, scope: str, name: str) -> None:
    write_csv_atomic(table, paths.TABLES / f"{scope}_{name}.csv", float_format="%.6g")


def draw_figures(cfg: Config, scope: str, store: pd.DataFrame) -> None:
    """Forecast against realised, cumulative loss differential, SHAP importance and
    Mincer-Zarnowitz scatter for the primary proxy, under ``reports/figures/<scope>_*.png``."""
    e = cfg.evaluation
    primary = store.loc[store["target_proxy"] == e.primary_proxy]
    models = [m for m in e.figure_models if m in set(primary["model"])]
    out = paths.FIGURES
    window = primary
    if scope == "oos":
        start, end = (pd.Timestamp(d) for d in e.figure_window)
        window = primary.loc[(primary["date"] >= start) & (primary["date"] <= end)]
    tickers = [t for t in e.figure_tickers if t in set(window["ticker"])]
    if models and tickers:
        figures.forecast_vs_realized(window, tickers, models, out / f"{scope}_forecast_vs_realized.png")
    others = [m for m in models if m != e.reference]
    if others and e.reference in set(primary["model"]):
        daily = tables.daily_mean(tables.loss_panel(primary, "qlike"))
        figures.cumulative_loss_differential(
            daily, e.reference, others, out / f"{scope}_cumulative_qlike.png"
        )
    if models:
        figures.mz_scatter(primary, models, out / f"{scope}_mz_scatter.png", seed=cfg.seed)
    shap_path = paths.TABLES / f"lgbm_shap_{scope}.csv"
    if shap_path.exists():
        shap = pd.read_csv(shap_path)
        shap = shap.loc[shap["target_proxy"] == e.primary_proxy]
        if SHAP_MODEL in set(shap["model"]):
            figures.shap_importance(shap, SHAP_MODEL, out / f"{scope}_shap_importance.png")


def run(cfg: Config, scope: str = "dev") -> pd.DataFrame:
    """Write every evaluation table of ``scope`` under ``reports/tables/<scope>_*.csv``; return the
    loss table."""
    e, horizon = cfg.evaluation, cfg.target.horizon
    store = scope_store(cfg, scope)
    models = sorted(store["model"].unique())
    main = [m for m in e.main_models if m in models]
    wanted = set(e.main_models) | {m for pair in e.dm_pairs for m in pair} | {e.reference, e.naive}
    missing = sorted(wanted - set(models))
    if missing and scope == "oos":
        raise ValueError(
            f"out-of-sample evaluation needs forecasts of every configured model; missing: {missing}"
        )
    if missing:
        log.warning("configured models without forecasts in this scope, left out of the tests: %s", missing)
    pairs = [(m, e.reference) for m in models if m != e.reference]
    pairs += [(a, b) for a, b in e.dm_pairs if a in models and b in models and (a, b) not in pairs]
    dates = pd.DatetimeIndex(sorted(store["date"].unique()))

    losses = loss_table(store, e.naive)
    _write(losses, scope, "losses")
    _write(tables.dm_panel_table(store, pairs, e.dm_lags, horizon), scope, "dm_panel")
    by_ticker = tables.dm_ticker_table(store, main, e.reference, e.primary_dm_lag, horizon)
    _write(by_ticker, scope, "dm_ticker")
    _write(tables.winloss_table(by_ticker, e.holm_alpha), scope, "winloss")
    _write(tables.mcs_table(store, main, e.mcs_alpha, e.mcs_block, e.mcs_reps, cfg.seed), scope, "mcs")
    _write(tables.mz_table(store, main, e.mz_lags), scope, "mz")

    periods, regimes = period_labels(cfg, scope, dates), regime_labels(dates)
    _write(tables.group_losses(store, periods, e.naive), scope, "subperiod_losses")
    _write(tables.group_dm_table(store, periods, pairs, e.primary_dm_lag), scope, "subperiod_dm")
    _write(tables.group_losses(store, regimes, e.naive), scope, "regime_losses")
    _write(
        tables.group_dm_table(store, regimes, pairs, e.primary_dm_lag, REGIME_CONTRAST), scope, "regime_dm"
    )

    sparse = tables.every_kth_origin(store, horizon)
    _write(loss_table(sparse, e.naive), scope, "nonoverlap_losses")
    _write(tables.dm_panel_table(sparse, pairs, [e.nonoverlap_dm_lag], 1), scope, "nonoverlap_dm")
    if scope == "oos":
        from volproject.walkforward.freeze import changes_since_freeze

        write_csv_atomic(changes_since_freeze(), paths.TABLES / "changes_since_freeze.csv")

    draw_figures(cfg, scope, store)
    for alarm in leakage_alarms(losses, e.alarm_r2_log, e.alarm_qlike_gain, e.reference, e.naive):
        log.warning("leakage alarm (rules 5-6), investigate before reporting: %s", alarm)
    log.info(
        "%s: %d models, %d dates, %s to %s", scope, len(models), len(dates), dates[0].date(), dates[-1].date()
    )
    return losses
