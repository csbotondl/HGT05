"""Hyperparameter search for LightGBM with Optuna (TPE, fixed seed, resumable SQLite storage)."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from volproject.config import LgbmCfg
from volproject.models.lgbm import Objective, early_stopped_rounds

log = logging.getLogger("tune")

LOG_SCALE = ("learning_rate", "lambda_l2")
INTEGER = ("num_leaves", "min_data_in_leaf")


def suggest(trial: Any, space: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Draw one point of the search space (log scale and integer parameters as in the brief)."""
    out: dict[str, float] = {}
    for name, (low, high) in space.items():
        if name in INTEGER:
            out[name] = float(trial.suggest_int(name, int(low), int(high)))
        else:
            out[name] = float(trial.suggest_float(name, low, high, log=name in LOG_SCALE))
    return out


def tune(
    inner: pd.DataFrame,
    val: pd.DataFrame,
    objective: Objective,
    features: list[str],
    cfg: LgbmCfg,
    seed: int,
    study_name: str,
    storage: str | None,
) -> dict[str, Any]:
    """Minimise the early-stopped validation metric over ``cfg.n_trials`` trials in total.

    Trials already in ``storage`` under ``study_name`` count, so an interrupted search resumes.
    Returns the best parameters, their validation metric and round count, and the trial count.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )

    def objective_fn(trial: Any) -> float:
        params = suggest(trial, cfg.search_space)
        rounds, score, _ = early_stopped_rounds(
            inner,
            val,
            objective,
            params,
            features,
            None,
            cfg.max_rounds,
            cfg.early_stopping_rounds,
            seed,
            cfg.threads,
        )
        trial.set_user_attr("rounds", rounds)
        log.info("%s trial %d: %.6f at %d rounds", study_name, trial.number, score, rounds)
        return score

    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    remaining = cfg.n_trials - len(complete)
    if remaining > 0:
        study.optimize(objective_fn, n_trials=remaining)
    best = study.best_trial
    if best.value is None:
        raise ValueError(f"{study_name}: the best trial has no value")
    return {
        "params": {k: float(v) for k, v in best.params.items()},
        "val_metric": float(best.value),
        "rounds": int(best.user_attrs["rounds"]),
        "n_trials": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
    }
