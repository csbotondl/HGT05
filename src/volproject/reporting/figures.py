"""All figures. Plotting only: every function takes prepared frames and a path."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from volproject.mathutils import TRADING_DAYS_PER_YEAR
from volproject.reporting import style


def _save(fig: object, path: Path) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.part{path.suffix}")
    try:
        fig.savefig(tmp)  # type: ignore[attr-defined]
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
        plt.close(fig)  # type: ignore[arg-type]


def feature_histograms(ds: pd.DataFrame, features: list[str], path: Path, title: str) -> None:
    """Small multiples: one histogram per feature (pooled over tickers and dates)."""
    import matplotlib.pyplot as plt

    style.apply()
    ncol = 5
    nrow = int(np.ceil(len(features) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.1 * nrow))
    for ax, name in zip(axes.ravel(), features, strict=False):
        x = ds[name].dropna().to_numpy(dtype=float)
        lo, hi = np.quantile(x, [0.001, 0.999])
        bins = (
            np.arange(-0.5, 5.5)
            if name == "dow"
            else (np.array([-0.5, 0.5, 1.5]) if name == "half_day" else 60)
        )
        ax.hist(np.clip(x, lo, hi), bins=bins, color=style.SEQUENTIAL, linewidth=0)
        ax.set_title(name, fontsize=9)
        ax.set_yticks([])
        ax.grid(False)
    for ax in axes.ravel()[len(features) :]:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def target_overview(gk: pd.DataFrame, r2: pd.DataFrame, etf: str, path: Path) -> None:
    """Target distribution for both proxies, and annualised 5-day volatility over time."""
    import matplotlib.pyplot as plt

    style.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 3.8), gridspec_kw={"width_ratios": [1, 1.6]})
    bins = np.linspace(-13, -3, 90)
    for ds, label, color in [
        (gk, "Garman-Klass + overnight (primary)", style.SERIES[0]),
        (r2, "squared return", style.SERIES[1]),
    ]:
        ax1.hist(
            ds["y"].dropna(),
            bins=bins,
            histtype="step",
            linewidth=1.6,
            color=color,
            label=label,
            density=True,
        )
    ax1.set_title("Distribution of the target, by proxy")
    ax1.set_xlabel(r"$y_t=\ln RV^{(5)}_t$")
    ax1.set_ylabel("density")
    ax1.legend(loc="upper left")
    wide = gk.assign(v=gk["rv_fwd"] * TRADING_DAYS_PER_YEAR).pivot(index="date", columns="ticker", values="v")
    vol: pd.DataFrame = wide.pow(0.5) * 100
    ax2.plot(
        vol.index,
        vol.drop(columns=etf).median(axis=1),
        color=style.SERIES[0],
        label="median stock",
        linewidth=0.9,
    )
    ax2.plot(vol.index, vol[etf], color=style.SERIES[1], label=etf, linewidth=0.9)
    ax2.set_yscale("log")
    ax2.set_yticks([5, 10, 20, 40, 80, 160], labels=["5", "10", "20", "40", "80", "160"])
    ax2.set_title("Realised 5-day volatility")
    ax2.set_ylabel("annualised 5-day volatility, % (log scale)")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, path)


def _ann_vol(variance: pd.Series) -> pd.Series:
    """Daily variance to annualised volatility in percent."""
    return (variance * TRADING_DAYS_PER_YEAR).pow(0.5) * 100


def forecast_vs_realized(store: pd.DataFrame, tickers: list[str], models: list[str], path: Path) -> None:
    """One panel per ticker: realised 5-day volatility and each model's forecast, by origin date."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    style.apply()
    fig, axes = plt.subplots(len(tickers), 1, figsize=(11, 2.8 * len(tickers)), sharex=True, squeeze=False)
    for ax, ticker in zip(axes[:, 0], tickers, strict=True):
        one = store[store["ticker"] == ticker]
        realised = one[one["model"] == models[0]].set_index("date")["realized_var"]
        ax.plot(realised.index, _ann_vol(realised), color=style.AXIS, linewidth=2.2, label="realised")
        for model, color in zip(models, style.SERIES, strict=False):
            f = one[one["model"] == model].set_index("date")["forecast_var"]
            ax.plot(f.index, _ann_vol(f), color=color, linewidth=1.0, label=model)
        ax.set_yscale("log")
        for axis_ticks in (ax.yaxis.set_major_formatter, ax.yaxis.set_minor_formatter):
            axis_ticks(FuncFormatter(lambda v, _pos: f"{v:g}"))
        ax.set_title(ticker)
        ax.set_ylabel("annualised vol, % (log scale)")
    axes[0, 0].legend(loc="upper right", ncol=len(models) + 1)
    fig.tight_layout()
    _save(fig, path)


def cumulative_loss_differential(daily: pd.DataFrame, reference: str, models: list[str], path: Path) -> None:
    """Cumulative sum over time of the daily mean QLIKE differential, model minus ``reference``.

    A falling line means the model is gaining on the reference; a flat stretch means no difference.
    """
    import matplotlib.pyplot as plt

    style.apply()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    for model, color in zip(models, style.SERIES, strict=False):
        ax.plot(daily.index, (daily[model] - daily[reference]).cumsum(), color=color, label=model)
    ax.axhline(0.0, color=style.MUTED, linewidth=0.8)
    ax.set_title(f"Cumulative QLIKE differential against {reference} (below zero: better than {reference})")
    ax.set_ylabel("cumulative daily mean QLIKE difference")
    ax.legend(loc="lower left")
    fig.tight_layout()
    _save(fig, path)


def shap_importance(shap: pd.DataFrame, model: str, path: Path, top: int = 15) -> None:
    """Mean absolute SHAP value per feature, averaged over refits (largest ``top`` features)."""
    import matplotlib.pyplot as plt

    style.apply()
    values = shap[shap["model"] == model].groupby("feature")["mean_abs_shap"].mean().nlargest(top)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(values) + 1.2))
    ax.barh(values.index, values.to_numpy(), color=style.SEQUENTIAL, height=0.7)
    ax.set_title(f"{model}: mean |SHAP| on the refits' validation blocks")
    ax.set_xlabel("mean absolute contribution to the forecast of ln RV")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path)


def mz_scatter(store: pd.DataFrame, models: list[str], path: Path, sample: int = 6000, seed: int = 0) -> None:
    """Realised against forecast variance per model on log axes, with the 45-degree line.

    A random sample of ``sample`` forecasts per model is drawn to keep the figure readable.
    """
    import matplotlib.pyplot as plt

    style.apply()
    fig, axes = plt.subplots(
        1, len(models), figsize=(3.6 * len(models), 3.8), sharex=True, sharey=True, squeeze=False
    )
    lo = float(min(store["realized_var"].min(), store["forecast_var"].min()))
    hi = float(max(store["realized_var"].max(), store["forecast_var"].max()))
    for ax, model in zip(axes[0], models, strict=True):
        one = store[store["model"] == model]
        one = one.sample(min(sample, len(one)), random_state=seed)
        ax.scatter(
            one["forecast_var"], one["realized_var"], s=3, alpha=0.25, color=style.SEQUENTIAL, linewidths=0
        )
        ax.plot([lo, hi], [lo, hi], color=style.INK_SECONDARY, linewidth=0.9)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(model)
        ax.set_xlabel("forecast variance")
    axes[0, 0].set_ylabel("realised variance")
    fig.tight_layout()
    _save(fig, path)
