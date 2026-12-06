"""The ``features`` stage: clean panel -> ``data/processed/dataset_<proxy>[_vixlag1].parquet``."""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from volproject import paths
from volproject.config import Config
from volproject.data.io import is_up_to_date, write_csv_atomic, write_json_atomic, write_parquet_atomic
from volproject.data.pipeline import prices_path, vix_path
from volproject.data.schemas import dataset_schema
from volproject.features import build
from volproject.reporting import figures
from volproject.targets.proxy import daily_variance

log = logging.getLogger("features")

VARIANTS: list[tuple[build.Proxy, int]] = [("gk", 0), ("r2", 0), ("gk", 1)]


def dataset_path(proxy: str, vix_lag: int = 0) -> Path:
    suffix = f"_vixlag{vix_lag}" if vix_lag else ""
    return paths.PROCESSED / f"dataset_{proxy}{suffix}.parquet"


def floors_path() -> Path:
    return paths.PROCESSED / "floors.json"


def regimes_path() -> Path:
    return paths.PROCESSED / "regimes.parquet"


def vix_regimes(vix: pd.DataFrame) -> pd.DataFrame:
    """Per session: VIX and its expanding median over all sessions of **earlier calendar years**.

    ``high_vix`` is True when VIX at the origin is above that median, i.e. above the median of the
    training window of the annual refit that produced the forecast. First-year rows are NaN/False.
    """
    v = vix.sort_values("date").reset_index(drop=True)
    years = v["date"].dt.year.to_numpy()
    values = v["vix"].to_numpy(dtype=float)
    median = np.full(values.shape, np.nan)
    for year in np.unique(years):
        earlier = values[years < year]
        if earlier.size:
            median[years == year] = float(np.median(earlier))
    out = v[["date", "vix"]].copy()
    out["train_median"] = median
    out["high_vix"] = values > median
    return out


def feature_summary(gk: pd.DataFrame, r2: pd.DataFrame) -> pd.DataFrame:
    """Per column: count, missing, moments, extremes and correlation with the target, for both proxies.

    The caller passes **development-period rows only**: a correlation with the target on later rows
    would be a look at out-of-sample data before the freeze.
    """
    rows: list[dict[str, str | int | float]] = []
    for proxy, ds in (("gk", gk), ("r2", r2)):
        for col in [*build.ALL_FEATURES, "y"]:
            x = ds[col]
            rows.append(
                {
                    "proxy": proxy,
                    "column": col,
                    "n": int(x.notna().sum()),
                    "missing": int(x.isna().sum()),
                    "mean": float(x.mean()),
                    "sd": float(x.std()),
                    "skew": float(pd.to_numeric(x.skew())),
                    "min": float(x.min()),
                    "p01": float(x.quantile(0.01)),
                    "p99": float(x.quantile(0.99)),
                    "max": float(x.max()),
                    "corr_with_y": float(x.corr(ds["y"])),
                }
            )
    return pd.DataFrame(rows)


def run(cfg: Config, force: bool = False) -> None:
    inputs = [prices_path(), vix_path(), paths.DEFAULT_CONFIG]
    outputs = [*(dataset_path(p, lag) for p, lag in VARIANTS), floors_path(), regimes_path()]
    outputs += [paths.FIGURES / "target_overview.png", paths.TABLES / "feature_summary.csv"]
    outputs += [paths.FIGURES / "features_hist_gk.png", paths.TABLES / "floor_hits.csv"]
    if not force and is_up_to_date(outputs, inputs):
        log.info("up to date; skipping")
        return
    prices, vix = pd.read_parquet(prices_path()), pd.read_parquet(vix_path())
    daily = daily_variance(prices)
    floors = build.fit_floors(daily, prices["date"], pd.Timestamp(cfg.sample.dev_end), cfg.target)
    write_json_atomic(asdict(floors), floors_path())
    hits_rows: list[dict[str, str | int | float]] = []
    for proxy, lag in VARIANTS:
        ds, hits = build.build_dataset(prices, vix, floors, cfg.target, cfg.universe.etf, proxy, lag)
        write_parquet_atomic(dataset_schema(build.ALL_FEATURES).validate(ds), dataset_path(proxy, lag))
        complete = int(ds[[*build.ALL_FEATURES, "y"]].notna().all(axis=1).sum())
        log.info("dataset %s lag %d: %d rows, %d complete", proxy, lag, len(ds), complete)
        if (proxy, lag) == ("gk", 0):
            n = daily.notna().sum()
            hits_rows = [
                {
                    "series": k,
                    "floor": getattr(floors, k),
                    "hits": h,
                    "non_missing": int(n[k]),
                    "share": h / int(n[k]),
                }
                for k, h in hits.items()
            ]
    write_csv_atomic(pd.DataFrame(hits_rows), paths.TABLES / "floor_hits.csv", float_format="%.6g")
    dev_end = pd.Timestamp(cfg.sample.dev_end)
    full = [pd.read_parquet(dataset_path(p)) for p in ("gk", "r2")]
    gk, r2 = (ds.loc[ds["date"] <= dev_end] for ds in full)
    log.info("summary table and figures use the development period only (%d rows)", len(gk))
    write_csv_atomic(feature_summary(gk, r2), paths.TABLES / "feature_summary.csv", float_format="%.5g")
    figures.feature_histograms(
        gk,
        build.ALL_FEATURES,
        paths.FIGURES / "features_hist_gk.png",
        "Feature distributions (primary proxy, pooled, development period)",
    )
    figures.target_overview(gk, r2, cfg.universe.etf, paths.FIGURES / "target_overview.png")
    write_parquet_atomic(vix_regimes(vix), regimes_path())
