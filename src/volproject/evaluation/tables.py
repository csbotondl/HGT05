# pyright: basic
# (table plumbing on pandas frames; the statistics in stats.py, losses.py, summary.py stay strict)
r"""Evaluation tables built from the forecast store: tests, model confidence sets, calibration,
breakdowns. Pure functions: a store frame in, a table out.

Conventions. A *panel* is a frame of per-forecast losses indexed by (date, ticker) with one
column per model; every model of a proxy must cover the same rows. Panel-level tests work on the
cross-sectional mean per date, $\bar d_t=\frac1N\sum_i d_{i,t}$, so correlation across tickers
on a day is absorbed before any variance is estimated.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from volproject.evaluation import stats
from volproject.evaluation.losses import LOSSES, r2_vs_benchmark

FloatArray = npt.NDArray[np.float64]
ROBUST_LOSSES = ("qlike", "mse")
Row = dict[str, Any]


def loss_panel(group: pd.DataFrame, loss: str) -> pd.DataFrame:
    """Per-forecast losses of one proxy: index (date, ticker), one column per model.

    Raises if the models do not cover identical rows with identical realised values.
    """
    frames: dict[str, pd.Series] = {}
    base: pd.DataFrame | None = None
    for model, g in group.groupby("model", sort=True):
        g = g.set_index(["date", "ticker"]).sort_index()
        if base is None:
            base = g
        elif not g.index.equals(base.index) or not np.array_equal(
            g["realized_var"].to_numpy(dtype=np.float64), base["realized_var"].to_numpy(dtype=np.float64)
        ):
            raise ValueError(f"model {model} does not cover the same rows and realised values as the others")
        values = LOSSES[loss](
            g["realized_var"].to_numpy(dtype=np.float64), g["forecast_var"].to_numpy(dtype=np.float64)
        )
        frames[str(model)] = pd.Series(values, index=g.index)
    if base is None:
        raise ValueError("no forecasts")
    return pd.DataFrame(frames)


def daily_mean(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional mean loss per date (index: date, sorted)."""
    return panel.groupby(level="date").mean().sort_index()


def _proxies(store: pd.DataFrame) -> Iterable[tuple[str, pd.DataFrame]]:
    for proxy, group in store.groupby("target_proxy", sort=True):
        yield str(proxy), group


def _present(models: Sequence[str], panel: pd.DataFrame) -> list[str]:
    return [m for m in models if m in panel.columns]


def dm_panel_table(
    store: pd.DataFrame, pairs: Sequence[tuple[str, str]], lags: Sequence[int], horizon: int
) -> pd.DataFrame:
    """Panel Diebold-Mariano tests for each (model, other) pair, loss and lag.

    ``mean_diff`` is the mean of $L^{model}-L^{other}$: negative favours ``model``.
    """
    rows: list[Row] = []
    for proxy, group in _proxies(store):
        for loss in ROBUST_LOSSES:
            daily = daily_mean(loss_panel(group, loss))
            for a, b in pairs:
                if a not in daily.columns or b not in daily.columns:
                    continue
                diff = (daily[a] - daily[b]).to_numpy(dtype=np.float64)
                for lag in lags:
                    res = stats.diebold_mariano(diff, lag, horizon)
                    rows.append(
                        {
                            "target_proxy": proxy,
                            "loss": loss,
                            "model": a,
                            "other": b,
                            "lag": lag,
                            "mean_diff": res.mean_diff,
                            "rel_diff": res.mean_diff / float(daily[b].mean()),
                            "dm_stat": res.stat,
                            "p_value": res.p_value,
                            "n_dates": res.n,
                        }
                    )
    return pd.DataFrame(rows)


def dm_ticker_table(
    store: pd.DataFrame, models: Sequence[str], reference: str, lag: int, horizon: int
) -> pd.DataFrame:
    """Per-ticker DM tests of each model against ``reference`` (QLIKE and MSE), with Holm-adjusted
    p-values across the tickers of one (proxy, loss, model)."""
    rows: list[Row] = []
    for proxy, group in _proxies(store):
        for loss in ROBUST_LOSSES:
            panel = loss_panel(group, loss)
            if reference not in panel.columns:
                raise ValueError(f"reference model {reference!r} is missing for proxy {proxy}")
            for model in _present(models, panel):
                if model == reference:
                    continue
                diff = (panel[model] - panel[reference]).unstack("ticker").sort_index()
                family: list[Row] = []
                for ticker in diff.columns:
                    res = stats.diebold_mariano(diff[ticker].to_numpy(dtype=np.float64), lag, horizon)
                    family.append(
                        {
                            "target_proxy": proxy,
                            "loss": loss,
                            "model": model,
                            "reference": reference,
                            "ticker": str(ticker),
                            "mean_diff": res.mean_diff,
                            "dm_stat": res.stat,
                            "p_value": res.p_value,
                        }
                    )
                adjusted = stats.holm(np.array([r["p_value"] for r in family], dtype=np.float64))
                for r, p in zip(family, adjusted, strict=True):
                    r["p_holm"] = float(p)
                rows += family
    return pd.DataFrame(rows)


def winloss_table(dm_ticker: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Per (proxy, loss, model): tickers where the model has lower mean loss than the reference
    (wins) or higher (losses), and how many of each are significant after Holm at ``alpha``."""
    rows: list[Row] = []
    keys = ["target_proxy", "loss", "model", "reference"]
    for key, g in dm_ticker.groupby(keys, sort=True):
        diff = g["mean_diff"].to_numpy(dtype=np.float64)
        win, loss = diff < 0, diff > 0
        sig = g["p_holm"].to_numpy(dtype=np.float64) < alpha
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "tickers": len(g),
                "wins": int(win.sum()),
                "losses": int(loss.sum()),
                "ties": int((~win & ~loss).sum()),
                "significant_wins": int((win & sig).sum()),
                "significant_losses": int((loss & sig).sum()),
            }
        )
    return pd.DataFrame(rows)


def _mcs(losses: pd.DataFrame, alpha: float, block: int, reps: int, seed: int) -> tuple[pd.Series, set[str]]:
    """MCS p-values by model and the models in the set (Hansen, Lunde and Nason, 2011), from
    ``arch.bootstrap.MCS`` with its range statistic and a moving-block bootstrap."""
    from arch.bootstrap import MCS

    mcs: Any = MCS(losses, size=alpha, reps=reps, block_size=block, bootstrap="moving block", seed=seed)
    mcs.compute()
    pvalues: pd.Series = mcs.pvalues["Pvalue"]
    return pvalues, {str(m) for m in mcs.included}


def mcs_table(
    store: pd.DataFrame, models: Sequence[str], alpha: float, block: int, reps: int, seed: int
) -> pd.DataFrame:
    """Model confidence set on the panel (daily mean losses) and per ticker.

    One row per (proxy, loss, model): the panel p-value, whether the model is in the panel set at
    level ``alpha``, and the number of tickers whose own set contains it.
    """
    rows: list[Row] = []
    for proxy, group in _proxies(store):
        for loss in ROBUST_LOSSES:
            panel = loss_panel(group, loss)
            cols = _present(models, panel)
            if len(cols) < 2:
                raise ValueError("the model confidence set needs at least two models")
            panel_p, panel_set = _mcs(daily_mean(panel[cols]), alpha, block, reps, seed)
            in_ticker_sets = dict.fromkeys(cols, 0)
            tickers = panel.index.get_level_values("ticker").unique()
            for i, ticker in enumerate(tickers, start=1):  # a different bootstrap per ticker
                one = panel.loc[panel.index.get_level_values("ticker") == ticker, cols].sort_index()
                _, included = _mcs(one.reset_index(drop=True), alpha, block, reps, seed + i)
                for model in included:
                    in_ticker_sets[model] += 1
            for model in cols:
                rows.append(
                    {
                        "target_proxy": proxy,
                        "loss": loss,
                        "model": model,
                        "mean_loss": float(panel[model].mean()),
                        "mcs_p_value": float(panel_p[model]),
                        "in_panel_set": model in panel_set,
                        "tickers_in_set": in_ticker_sets[model],
                        "tickers": len(tickers),
                    }
                )
    return pd.DataFrame(rows)


def mz_table(store: pd.DataFrame, models: Sequence[str], lags: int) -> pd.DataFrame:
    r"""Mincer-Zarnowitz regressions per (proxy, model): pooled over tickers (ticker ``ALL``,
    Driscoll-Kraay errors) and for each ticker (Newey-West errors), on two scales.

    ``level``: $RV=a+b\hat h+u$, with the Wald test of $a=0,b=1$ (``p_value``). On the variance
    scale the fit is dominated by the most volatile names and days. ``log``:
    $\ln RV=a+b\ln\hat h+u$; a forecast of the mean has $a<0$ here by Jensen's inequality, so only
    the slope is tested. ``p_slope`` is the two-sided normal p-value of $b=1$ on either scale.
    """
    rows: list[Row] = []
    for proxy, group in _proxies(store):
        for model, g in group.groupby("model", sort=True):
            if str(model) not in models:
                continue
            g = g.sort_values(["date", "ticker"])
            dates = np.sort(g["date"].unique())
            slices: list[tuple[str, pd.DataFrame]] = [("ALL", g)]
            slices += [(str(t), gt) for t, gt in g.groupby("ticker", sort=True)]
            for (ticker, part), scale in itertools.product(slices, ("level", "log")):
                idx = np.searchsorted(dates, part["date"].to_numpy()).astype(np.int64)
                rv = part["realized_var"].to_numpy(dtype=np.float64)
                fc = part["forecast_var"].to_numpy(dtype=np.float64)
                if scale == "log":
                    rv, fc = np.log(rv), np.log(fc)
                res = stats.mincer_zarnowitz(rv, fc, idx, lags)
                rows.append(
                    {
                        "target_proxy": proxy,
                        "model": str(model),
                        "ticker": ticker,
                        "scale": scale,
                        "p_slope": stats.two_sided_normal((res.b - 1.0) / res.se_b),
                        "a": res.a,
                        "b": res.b,
                        "se_a": res.se_a,
                        "se_b": res.se_b,
                        "wald": res.wald if scale == "level" else float("nan"),
                        "p_value": res.p_value if scale == "level" else float("nan"),
                        "r2": res.r2,
                        "n": res.n,
                    }
                )
    return pd.DataFrame(rows)


def _label_array(labels: pd.Series, dates: pd.Index) -> tuple[npt.NDArray[np.str_], list[str]]:
    """Each date's group as a string ("" where it has none) and the group names in order of
    first appearance."""
    raw = labels.reindex(dates)
    arr = np.where(raw.isna().to_numpy(), "", raw.astype(str).to_numpy()).astype(str)
    names = [str(n) for n in pd.unique(arr) if n != ""]
    return arr, names


def group_losses(store: pd.DataFrame, labels: pd.Series, benchmark: str) -> pd.DataFrame:
    r"""Mean QLIKE and MSE per (proxy, group, model), with $R^2$ against ``benchmark`` on QLIKE.

    ``labels`` maps each date to its group (a sub-period or a regime); dates without a label are
    left out.
    """
    rows: list[Row] = []
    for proxy, group in _proxies(store):
        panels = {loss: loss_panel(group, loss) for loss in ROBUST_LOSSES}
        dates = panels["qlike"].index.get_level_values("date")
        row_labels, names = _label_array(labels, dates)
        for name in names:
            keep = row_labels == name
            q, m = panels["qlike"].loc[keep], panels["mse"].loc[keep]
            if benchmark not in q.columns:
                raise ValueError(f"benchmark {benchmark!r} is missing for proxy {proxy}")
            bench = q[benchmark].to_numpy(dtype=np.float64)
            for model in q.columns:
                rows.append(
                    {
                        "target_proxy": proxy,
                        "group": str(name),
                        "model": str(model),
                        "n": int(keep.sum()),
                        "n_dates": int(dates[keep].nunique()),
                        "qlike": float(q[model].mean()),
                        "mse": float(m[model].mean()),
                        f"r2_qlike_vs_{benchmark}": r2_vs_benchmark(
                            q[model].to_numpy(dtype=np.float64), bench
                        ),
                    }
                )
    return pd.DataFrame(rows)


def group_dm_table(
    store: pd.DataFrame,
    labels: pd.Series,
    pairs: Sequence[tuple[str, str]],
    lag: int,
    contrast: tuple[str, str] | None = None,
) -> pd.DataFrame:
    r"""Mean loss differential of each pair within each group of dates, with HAC inference.

    The daily differential $\bar d_t$ of the whole period is regressed on group dummies,
    $\bar d_t=\sum_g\mu_g\mathbf 1[t\in g]+e_t$, with a Newey-West covariance over the full,
    contiguous series; the groups themselves need not be contiguous (a volatility regime is not).
    ``contrast=(g1, g2)`` adds a row for $\mu_{g1}-\mu_{g2}$. Dates without a label are left out
    of the estimate but stay in the series (their dummies are all zero), so lags are true lags.
    """
    rows: list[Row] = []
    for proxy, group in _proxies(store):
        for loss in ROBUST_LOSSES:
            daily = daily_mean(loss_panel(group, loss))
            lab, names = _label_array(labels, daily.index)
            dummies = np.column_stack([(lab == n).astype(np.float64) for n in names])
            labelled = dummies.sum(axis=1) > 0
            for a, b in pairs:
                if a not in daily.columns or b not in daily.columns:
                    continue
                diff = (daily[a] - daily[b]).to_numpy(dtype=np.float64)
                beta, cov = stats.hac_ols(dummies, np.where(labelled, diff, 0.0), lag)
                estimates: list[tuple[str, float, float, int]] = [
                    (n, float(beta[i]), float(np.sqrt(cov[i, i])), int(dummies[:, i].sum()))
                    for i, n in enumerate(names)
                ]
                if contrast is not None:
                    if not set(contrast) <= set(names):
                        raise ValueError(f"contrast groups {contrast} are not both present: {names}")
                    i, j = names.index(contrast[0]), names.index(contrast[1])
                    var = float(cov[i, i] + cov[j, j] - 2.0 * cov[i, j])
                    estimates.append(
                        (
                            f"{contrast[0]}-minus-{contrast[1]}",
                            float(beta[i] - beta[j]),
                            float(np.sqrt(var)),
                            int(labelled.sum()),
                        )
                    )
                for name, mean, se, n in estimates:
                    t = mean / se if se > 0 else 0.0
                    rows.append(
                        {
                            "target_proxy": proxy,
                            "loss": loss,
                            "model": a,
                            "other": b,
                            "group": name,
                            "mean_diff": mean,
                            "se": se,
                            "t_stat": t,
                            "p_value": stats.two_sided_t(t, len(diff) - len(names)),
                            "n_dates": n,
                        }
                    )
    return pd.DataFrame(rows)


def every_kth_origin(store: pd.DataFrame, step: int) -> pd.DataFrame:
    """Keep every ``step``-th forecast date (non-overlapping targets when ``step`` is the horizon)."""
    dates = np.sort(store["date"].unique())
    return store.loc[store["date"].isin(dates[::step])]
