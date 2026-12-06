"""The ``forecast`` stage: run models through the walk-forward engine and write the forecast store."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from volproject import paths
from volproject.config import Config, spec_hash
from volproject.data.io import sha256_file, write_csv_atomic, write_json_atomic
from volproject.evaluation.losses import qlike
from volproject.features import build
from volproject.features.pipeline import dataset_path
from volproject.models import tuning
from volproject.models.base import Forecaster
from volproject.models.lgbm import inner_val_start
from volproject.models.registry import (
    ARCH_KEYS,
    LGBM_VARIANTS,
    ModelSpec,
    benchmark_specs,
    lgbm_specs,
    lstm_model,
    lstm_specs,
)
from volproject.walkforward import store
from volproject.walkforward.engine import FitRecord, walk_forward
from volproject.walkforward.splits import Block, inner_split, make_blocks, realised, training_view

log = logging.getLogger("forecast")

Scope = Literal["dev", "oos"]
PROXIES = ("gk", "r2")
COUNTERS = ("floored", "not_converged", "estimated")
GROUPS = ("benchmarks", "lgbm", "lstm")
TUNING_PROXY = "gk"  # hyperparameters are tuned on the primary proxy and reused for the other


def scope_range(
    cfg: Config, scope: Scope, data: pd.DataFrame, calendar: pd.DatetimeIndex
) -> tuple[pd.Timestamp, pd.Timestamp]:
    r"""Forecast origins of a scope.

    ``dev``: from ``val_start`` to the last origin $t$ whose target window $t+1,\dots,t+h$ ends
    at or before ``val_end``, so no validation target contains an out-of-sample day (D-022).
    ``oos``: from ``oos_start`` to the last session on which every ticker has a realised target;
    refused until ``configs/frozen.yaml`` exists.
    """
    if scope == "dev":
        last = int(calendar.searchsorted(pd.Timestamp(cfg.sample.val_end), side="right")) - 1
        return pd.Timestamp(cfg.sample.val_start), calendar[last - cfg.target.horizon]
    if not paths.FROZEN_CONFIG.exists():
        raise RuntimeError("out-of-sample forecasts are refused until configs/frozen.yaml exists")
    realised = data.groupby("date")["rv_fwd"].agg(lambda s: bool(s.notna().all()))
    return pd.Timestamp(cfg.sample.oos_start), pd.Timestamp(realised[realised].index.max())


@dataclass(frozen=True)
class Job:
    """One (proxy, model) walk-forward run and the hash that identifies its inputs."""

    proxy: str
    vix_lag: int
    spec: ModelSpec
    blocks: list[Block]
    run_hash: str


def garch_cache(cfg: Config, data: pd.DataFrame) -> store.JsonDirCache:
    """Parameter cache named by everything the estimates depend on besides the window itself:
    the return series, the return scale and the ``arch`` version."""
    from importlib.metadata import version

    returns = hashlib.sha256(data["ret"].to_numpy(dtype=np.float64).tobytes()).hexdigest()
    ident = {"returns": returns, "scale": cfg.benchmarks.garch_scale, "arch": version("arch")}
    return store.JsonDirCache(paths.ARTIFACTS / "garch" / spec_hash(ident)[:16])


def tuned_path(objective: str, fit_end: pd.Timestamp | None = None) -> Path:
    """Tuning result of the first window, or of the later window whose refit date is ``fit_end``."""
    suffix = "" if fit_end is None else f"_{fit_end:%Y%m%d}"
    return paths.ARTIFACTS / "lgbm" / f"tuned_{objective}{suffix}.json"


def tuning_window(cfg: Config, calendar: pd.DatetimeIndex) -> pd.Timestamp:
    """The refit date of the first tuning window: the last session before ``oos_start``."""
    first_oos = int(calendar.searchsorted(pd.Timestamp(cfg.sample.oos_start), side="left"))
    if first_oos < 1:
        raise ValueError("no session before oos_start: nothing to tune on")
    return calendar[first_oos - 1]


def retune_windows(cfg: Config, calendar: pd.DatetimeIndex) -> list[pd.Timestamp]:
    """Refit dates of the later tuning windows: the last session before each retune year
    (years that begin after the data ends are skipped)."""
    out: list[pd.Timestamp] = []
    for year in sorted(cfg.lgbm.retune_years):
        first = int(calendar.searchsorted(pd.Timestamp(year=year, month=1, day=1), side="left"))
        if 1 <= first < len(calendar):
            out.append(calendar[first - 1])
    return out


def search_id(cfg: Config, fit_end: pd.Timestamp) -> str:
    """Hash of everything a tuning result depends on: data, search settings, window and features."""
    path = dataset_path(TUNING_PROXY)
    ident = {
        "data": sha256_file(path),
        "lgbm": cfg.lgbm.model_dump(mode="json"),
        "seed": cfg.seed,
        "fit_end": str(fit_end.date()),
        "embargo": cfg.evaluation.embargo,
        "horizon": cfg.target.horizon,
        "features": build.ALL_FEATURES,
        "metric": "mean",
    }
    return spec_hash(ident)[:12]


def _tuning_calendar() -> pd.DatetimeIndex:
    dates = pd.read_parquet(dataset_path(TUNING_PROXY), columns=["date"])["date"]
    return pd.DatetimeIndex(np.sort(dates.unique()))


def _load_tuned_file(
    cfg: Config, objective: str, fit_end: pd.Timestamp, first: bool
) -> dict[str, Any] | None:
    path = tuned_path(objective, None if first else fit_end)
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved.get("search") != search_id(cfg, fit_end):
        log.warning(
            "tuned %s parameters in %s belong to another search; run the tune stage", objective, path.name
        )
        return None
    return saved


def load_tuned(cfg: Config) -> dict[str, dict[str, float]]:
    """Tuned LightGBM hyperparameters of the first window, by objective.

    Only results of the current search (same data, settings and window) are returned; a file left
    by another search is reported and ignored, so the forecast stage asks for a new tune run.
    """
    fit_end = tuning_window(cfg, _tuning_calendar())
    found = {o: _load_tuned_file(cfg, o, fit_end, first=True) for o in LGBM_VARIANTS}
    return {o: saved["params"] for o, saved in found.items() if saved is not None}


def load_retuned(cfg: Config) -> dict[str, dict[str, dict[str, float]]] | None:
    """Hyperparameters of the later tuning windows, by objective and refit date (ISO).

    ``None`` unless every window of every objective has a current result.
    """
    out: dict[str, dict[str, dict[str, float]]] = {o: {} for o in LGBM_VARIANTS}
    for fit_end in retune_windows(cfg, _tuning_calendar()):
        for objective in LGBM_VARIANTS:
            saved = _load_tuned_file(cfg, objective, fit_end, first=False)
            if saved is None:
                return None
            out[objective][str(fit_end.date())] = saved["params"]
    return out


def lstm_arch_path() -> Path:
    return paths.ARTIFACTS / "lstm" / "arch.json"


def lstm_search_id(cfg: Config) -> str:
    """Hash of everything the architecture choice depends on."""
    ident = {
        "data": sha256_file(dataset_path(TUNING_PROXY)),
        "lstm": cfg.lstm.model_dump(mode="json"),
        "seed": cfg.seed,
        "oos_start": str(cfg.sample.oos_start),
        "embargo": cfg.evaluation.embargo,
        "horizon": cfg.target.horizon,
        "inner_val_sessions": cfg.lgbm.inner_val_sessions,
        "features": build.ALL_FEATURES,
    }
    return spec_hash(ident)[:12]


def load_lstm_arch(cfg: Config) -> dict[str, float] | None:
    """The selected LSTM architecture, if the current search has produced one."""
    if not lstm_arch_path().exists():
        return None
    saved = json.loads(lstm_arch_path().read_text())
    if saved.get("search") != lstm_search_id(cfg):
        log.warning("the selected LSTM architecture belongs to another search; run the tune stage")
        return None
    return saved["arch"]


def lstm_checkpoints(data: pd.DataFrame) -> store.PickleDirCache:
    """Checkpoint cache named by the dataset's features and targets (model settings are in the keys)."""
    ident = hashlib.sha256(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes()).hexdigest()
    return store.PickleDirCache(paths.ARTIFACTS / "lstm" / "checkpoints" / ident[:16])


def tune_lstm(cfg: Config) -> pd.DataFrame:
    """Choose the LSTM architecture on the tuning window (the one LightGBM is tuned on).

    Every combination of sequence length, hidden size, layer count and dropout in the config is
    trained once (first seed) on the inner block with early stopping on the validation block; the
    combination with the lowest validation MSE of $y$ is selected. Finished combinations are
    cached, so an interrupted search resumes.
    """
    data = pd.read_parquet(dataset_path(TUNING_PROXY))
    calendar = pd.DatetimeIndex(np.sort(data["date"].unique()))
    train = training_view(data, calendar, tuning_window(cfg, calendar), cfg.target.horizon)
    search = lstm_search_id(cfg)
    cache = store.JsonDirCache(paths.ARTIFACTS / "lstm" / f"search_{search}")
    c = cfg.lstm
    rows: list[dict[str, Any]] = []
    for seq_len, hidden, layers, dropout in itertools.product(
        c.seq_lens, c.hidden_sizes, c.num_layers, c.dropouts
    ):
        arch = {"seq_len": seq_len, "hidden": hidden, "layers": layers, "dropout": dropout}
        key = "_".join(f"{k}{arch[k]}" for k in ARCH_KEYS)
        if key not in cache:
            epochs, score = lstm_model(cfg, "lstm_search", arch, n_seeds=1).validation_score(train)
            cache[key] = {**arch, "epochs": epochs, "val_mse": score}
        rows.append(cache[key])
        log.info("lstm %s: validation MSE %.5f at %d epochs", key, rows[-1]["val_mse"], rows[-1]["epochs"])
    table = pd.DataFrame(rows).sort_values("val_mse", ignore_index=True)
    best = {k: float(table[k].to_numpy(dtype=float)[0]) for k in ARCH_KEYS}
    write_json_atomic({"arch": best, "search": search}, lstm_arch_path())
    write_csv_atomic(table, paths.TABLES / "lstm_tuning.csv", float_format="%.6g")
    return table


def group_specs(cfg: Config, group: str, data: pd.DataFrame, scope: Scope = "dev") -> list[ModelSpec]:
    """Registered models of a group. Raises ``ValueError`` if a prerequisite (tuning) is missing.

    Out-of-sample LightGBM models carry the hyperparameters of the later tuning windows; the
    development-period models use the first window only.
    """
    if group == "benchmarks":
        return benchmark_specs(cfg, garch_cache(cfg, data))
    if group == "lgbm":
        retuned = None
        if scope == "oos":
            retuned = load_retuned(cfg)
            if retuned is None:
                raise ValueError("LightGBM retunes are missing: run the tune stage with --scope oos")
        return lgbm_specs(cfg, load_tuned(cfg), retuned)
    if group == "lstm":
        return lstm_specs(cfg, load_lstm_arch(cfg), lstm_checkpoints(data))
    raise NotImplementedError(f"model group {group!r} is not built yet")


def _tune_window(
    cfg: Config, data: pd.DataFrame, calendar: pd.DatetimeIndex, fit_end: pd.Timestamp, first: bool
) -> list[dict[str, Any]]:
    """Tune both objectives on the window that ends at ``fit_end``; write and return the results."""
    train = training_view(data, calendar, fit_end, cfg.target.horizon)
    val_start = inner_val_start(train, cfg.lgbm.inner_val_sessions)
    inner, val = inner_split(realised(train), calendar, val_start, cfg.evaluation.embargo)
    log.info(
        "tuning window: train to %s, validation %s to %s",
        inner["date"].max().date(),
        val_start.date(),
        val["date"].max().date(),
    )
    search = search_id(cfg, fit_end)
    rows: list[dict[str, Any]] = []
    for objective in LGBM_VARIANTS:
        study = f"lgbm_{objective}_{search}"
        best = tuning.tune(
            inner,
            val,
            objective,
            build.ALL_FEATURES,
            cfg.lgbm,
            cfg.seed,
            study,
            f"sqlite:///{paths.OPTUNA_DB}",
        )
        saved = {**best, "study": study, "search": search, "fit_end": str(fit_end.date())}
        write_json_atomic(saved, tuned_path(objective, None if first else fit_end))
        rows.append(
            {
                "fit_end": str(fit_end.date()),
                "val_start": str(val_start.date()),
                "objective": objective,
                **best["params"],
                **{k: best[k] for k in ("val_metric", "rounds", "n_trials")},
            }
        )
        log.info(
            "%s: best validation metric %.6f after %d trials", objective, best["val_metric"], best["n_trials"]
        )
    return rows


def tune_lgbm(cfg: Config, scope: Scope = "dev") -> pd.DataFrame:
    r"""Tune both LightGBM variants and write the results.

    ``dev``: the first window, everything known at the last session before ``oos_start``; its
    validation block is the last ``inner_val_sessions`` sessions (2013-2014 in the default
    config), after the embargo. ``oos``: also the windows ending before each retune year, each
    using only data known at its own refit date; refused until ``configs/frozen.yaml`` exists,
    because those windows contain out-of-sample targets. Trials are stored in
    ``artifacts/optuna.db`` and resumed.
    """
    if scope == "oos":  # those windows contain out-of-sample targets
        from volproject.walkforward.freeze import require_frozen

        require_frozen(cfg)
    data = pd.read_parquet(dataset_path(TUNING_PROXY))
    calendar = pd.DatetimeIndex(np.sort(data["date"].unique()))
    paths.OPTUNA_DB.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if scope == "dev":
        rows = _tune_window(cfg, data, calendar, tuning_window(cfg, calendar), first=True)
    else:  # the first window's result is a frozen input and is never recomputed here
        for fit_end in retune_windows(cfg, calendar):
            rows += _tune_window(cfg, data, calendar, fit_end, first=False)
    table = pd.DataFrame(rows)
    name = "lgbm_tuning.csv" if scope == "dev" else "lgbm_tuning_oos.csv"
    write_csv_atomic(table, paths.TABLES / name, float_format="%.6g")
    return table


def group_ready(cfg: Config, group: str, scope: Scope) -> bool:
    """Whether a group's prerequisites exist (tuned parameters, selected architecture, retunes)."""
    if group == "lgbm":
        tuned = len(load_tuned(cfg)) == len(LGBM_VARIANTS)
        return tuned and (scope == "dev" or load_retuned(cfg) is not None)
    if group == "lstm":
        return load_lstm_arch(cfg) is not None
    return True


def plan(
    cfg: Config, scope: Scope, groups: tuple[str, ...] = GROUPS
) -> tuple[dict[tuple[str, int], pd.DataFrame], list[Job]]:
    """Datasets by (proxy, VIX lag) and one job per (proxy, registered model of ``groups``).

    A group is planned only once its prerequisites exist. Models with ``vix_lag`` 1 run on the
    primary proxy's dataset with lagged VIX features; all others on both proxies' datasets.
    """
    groups = tuple(g for g in groups if group_ready(cfg, g, scope))
    datasets: dict[tuple[str, int], pd.DataFrame] = {}
    jobs: list[Job] = []
    for proxy, lag in [*((p, 0) for p in PROXIES), (TUNING_PROXY, 1)]:
        path = dataset_path(proxy, lag)
        data = pd.read_parquet(path)
        calendar = pd.DatetimeIndex(np.sort(data["date"].unique()))
        start, end = scope_range(cfg, scope, data, calendar)
        data_hash = sha256_file(path)
        datasets[(proxy, lag)] = data
        for spec in (s for g in groups for s in group_specs(cfg, g, data, scope) if s.vix_lag == lag):
            identity = {
                "model": spec.build().config,
                "refit": spec.refit,
                "rolling_window": spec.rolling_window,
                "data": data_hash,
                "horizon": cfg.target.horizon,
                "range": [str(start.date()), str(end.date())],
            }
            blocks = make_blocks(calendar, start, end, spec.refit)
            jobs.append(Job(proxy, lag, spec, blocks, spec_hash(identity)))
    return datasets, jobs


def _run_model(
    spec: ModelSpec,
    data: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    blocks: list[Block],
    horizon: int,
    proxy: str,
    directory: Any,
) -> int:
    built: list[Forecaster] = []

    def factory() -> Forecaster:
        built.append(spec.build())
        return built[-1]

    def on_block(block: Block, forecasts: pd.DataFrame, record: FitRecord) -> None:
        diagnostics: dict[str, Any] = getattr(built[-1], "diagnostics", {})
        info = {k: int(diagnostics.get(k, 0)) for k in COUNTERS}
        info |= {"n_forecasts": len(forecasts), "n_train_rows": record.n_rows}
        info |= {"fit_end": str(record.fit_end.date()), "train_start": str(record.min_date.date())}
        info["extra"] = diagnostics.get("extra", {})
        if "seed_forecasts" in diagnostics:
            seeds: pd.DataFrame = diagnostics["seed_forecasts"]
            keyed = forecasts[["date", "ticker", "realized_var"]].reset_index(drop=True)
            keyed[[f"seed_{c}" for c in seeds.columns]] = seeds.to_numpy()
            store.write_seed_forecasts(directory, block.refit_id, keyed)
        store.write_part(directory, block.refit_id, forecasts, info)

    def done(block: Block) -> bool:
        return store.part_path(directory, block.refit_id).exists()

    results = walk_forward(
        factory, data, calendar, blocks, horizon, proxy, spec.rolling_window, done, on_block
    )
    return len(results)


def diagnostics_table(scope: Scope, keep: set[tuple[str, str]]) -> pd.DataFrame:
    """Per (proxy, model) in ``keep``: blocks, forecasts, floored forecasts, non-converged and new
    estimations."""
    infos = store.read_infos(scope)
    infos = infos.loc[[(p, m) in keep for p, m in zip(infos["target_proxy"], infos["model"], strict=True)]]
    cols = ["n_forecasts", *COUNTERS]
    out = infos.groupby(["target_proxy", "model"], as_index=False)[cols].sum()
    out.insert(2, "n_blocks", infos.groupby(["target_proxy", "model"]).size().to_numpy())
    return out


def valid_parts(cfg: Config) -> dict[tuple[str, str, str], str]:
    """Run hash of every (scope, proxy, model) the current config, data and registry define.

    Out-of-sample parts are valid only once the frozen config exists.
    """
    scopes: list[Scope] = ["dev", "oos"] if paths.FROZEN_CONFIG.exists() else ["dev"]
    return {(sc, j.proxy, j.spec.name): j.run_hash for sc in scopes for j in plan(cfg, sc)[1]}


def run(
    cfg: Config,
    scope: Scope = "dev",
    group: str = "benchmarks",
    models: list[str] | None = None,
    force: bool = False,
) -> None:
    if group not in GROUPS:
        raise NotImplementedError(f"model group {group!r} is not built yet")
    if scope == "oos":
        from volproject.walkforward.freeze import require_frozen

        require_frozen(cfg)
    if not group_ready(cfg, group, scope):
        group_specs(cfg, group, pd.DataFrame(), scope)  # raises with the missing prerequisite
    datasets, jobs = plan(cfg, scope, (group,))
    unknown = set(models or []) - {j.spec.name for j in jobs}
    if unknown:
        raise ValueError(f"unknown models: {sorted(unknown)}")
    if force and group == "benchmarks":
        for data in datasets.values():
            garch_cache(cfg, data).clear()
    if force and group == "lstm":
        for data in datasets.values():
            lstm_checkpoints(data).clear()
    for job in jobs:
        if models and job.spec.name not in models:
            continue
        data = datasets[(job.proxy, job.vix_lag)]
        calendar = pd.DatetimeIndex(np.sort(data["date"].unique()))
        directory = store.model_dir(scope, job.proxy, job.spec.name)
        store.prepare_model_dir(directory, job.run_hash, force)
        n = _run_model(job.spec, data, calendar, job.blocks, cfg.target.horizon, job.proxy, directory)
        log.info("%s %s %s: %d of %d blocks computed", scope, job.proxy, job.spec.name, n, len(job.blocks))
    _, included = store.combine(valid_parts(cfg))
    current = {(p, m) for (sc, p, m) in included if sc == scope}
    names = {j.spec.name for j in jobs}
    if group == "benchmarks":
        table = diagnostics_table(scope, {(p, m) for p, m in current if m in names})
        write_csv_atomic(table, paths.TABLES / f"benchmark_diagnostics_{scope}.csv")
    elif group == "lgbm":
        refits, shap = refit_tables(scope, {(p, m) for p, m in current if m in names})
        write_csv_atomic(refits, paths.TABLES / f"lgbm_refits_{scope}.csv", float_format="%.6g")
        write_csv_atomic(shap, paths.TABLES / f"lgbm_shap_{scope}.csv", float_format="%.6g")
    else:
        keep = sorted((p, m) for p, m in current if m in names)
        write_csv_atomic(lstm_refits(scope, set(keep)), paths.TABLES / f"lstm_refits_{scope}.csv")
        write_csv_atomic(
            seed_spread(scope, keep), paths.TABLES / f"lstm_seeds_{scope}.csv", float_format="%.6g"
        )


def lstm_refits(scope: Scope, keep: set[tuple[str, str]]) -> pd.DataFrame:
    """Per refit of the LSTM models in ``keep``: sample sizes, rows left out for lack of a full
    window, the ensemble smearing factor, and each seed's epoch count and validation MSE."""
    infos = store.read_infos(scope)
    infos = infos.loc[[(p, m) in keep for p, m in zip(infos["target_proxy"], infos["model"], strict=True)]]
    rows: list[dict[str, Any]] = []
    for row in infos.to_dict("records"):
        extra = dict(row["extra"])
        rows.append(
            {
                **{k: row[k] for k in ("target_proxy", "model", "refit_id", "fit_end")},
                **{k: extra[k] for k in ("val_start", "n_inner", "n_val", "n_train")},
                "dropped_incomplete_window": extra["dropped_incomplete_window"],
                "smear": round(float(extra["smear"]), 6),
                "epochs": " ".join(str(e) for e in extra["epochs"]),
                "val_mse": " ".join(f"{v:.5f}" for v in extra["val_mse"]),
            }
        )
    return pd.DataFrame(rows)


def seed_spread(scope: Scope, keep: list[tuple[str, str]]) -> pd.DataFrame:
    """Per (proxy, model): QLIKE of every single-seed forecast and of the seed ensemble, with the
    spread across seeds (minimum, maximum, standard deviation)."""
    rows: list[dict[str, Any]] = []
    for proxy, model in keep:
        directory = store.model_dir(scope, proxy, model)
        seeds = store.read_seed_forecasts(directory)
        if seeds.empty:
            raise FileNotFoundError(f"{proxy}/{model}: no per-seed forecasts under {directory}")
        parts = pd.concat(
            [pd.read_parquet(f) for f in sorted(directory.glob("*.parquet"))], ignore_index=True
        )
        both = seeds.merge(
            parts[["date", "ticker", "forecast_var"]], on=["date", "ticker"], validate="one_to_one"
        )
        if len(both) != len(parts):
            raise ValueError(f"{proxy}/{model}: seed forecasts do not cover the stored forecasts")
        rv = both["realized_var"].to_numpy(dtype=float)
        per_seed = {
            str(c): float(qlike(rv, both[c].to_numpy(dtype=float)).mean())
            for c in both.columns
            if str(c).startswith("seed_")
        }
        values = np.array(list(per_seed.values()))
        rows.append(
            {
                "target_proxy": proxy,
                "model": model,
                "n": len(both),
                "qlike_ensemble": float(qlike(rv, both["forecast_var"].to_numpy(dtype=float)).mean()),
                "qlike_seed_mean": float(values.mean()),
                "qlike_seed_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "qlike_seed_min": float(values.min()),
                "qlike_seed_max": float(values.max()),
                **{f"qlike_{k}": v for k, v in per_seed.items()},
            }
        )
    return pd.DataFrame(rows)


def refit_tables(scope: Scope, keep: set[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per refit of the models in ``keep``: rounds, validation metric and smearing factor; and the
    mean absolute SHAP value of every feature on the refit's validation block."""
    infos = store.read_infos(scope)
    infos = infos.loc[[(p, m) in keep for p, m in zip(infos["target_proxy"], infos["model"], strict=True)]]
    refits: list[dict[str, Any]] = []
    shap: list[dict[str, Any]] = []
    for row in infos.to_dict("records"):
        key = {k: row[k] for k in ("target_proxy", "model", "refit_id")}
        extra = dict(row["extra"])
        for feature, value in extra.pop("shap").items():
            shap.append({**key, "feature": feature, "mean_abs_shap": value})
        refits.append({**key, "fit_end": row["fit_end"], "n_train_rows": row["n_train_rows"], **extra})
    return pd.DataFrame(refits), pd.DataFrame(shap)
