r"""Pooled LightGBM forecasters. ``lightgbm`` is imported lazily and never together with torch (D-007).

Two objectives:

* ``log``: L2 on $y_t=\ln RV^{(h)}_t$; the forecast is $e^{\hat y_t}\hat s$ with Duan's smearing
  factor $\hat s$ from the training residuals of the final model.
* ``gamma``: Gamma deviance with a log link on $RV^{(h)}_t$ in levels. The unit deviance
  $2\bigl(\tfrac{y}{\mu}-\ln\tfrac{y}{\mu}-1\bigr)$ is twice QLIKE, so this variant trains on the
  evaluation loss and needs no retransformation.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Self

import numpy as np
import pandas as pd

from volproject.models.common import FloatArray, smearing_factor
from volproject.walkforward.splits import inner_split

log = logging.getLogger("models")

Objective = Literal["log", "gamma"]
METRIC: dict[str, str] = {"log": "l2", "gamma": "gamma_deviance"}
TARGET: dict[str, str] = {"log": "y", "gamma": "rv_fwd"}
TICKER = "ticker"


def inner_val_start(train: pd.DataFrame, sessions: int) -> pd.Timestamp:
    """First session of the inner validation block: the last ``sessions`` sessions of ``train``."""
    dates = np.sort(train["date"].unique())
    if len(dates) <= sessions:
        raise ValueError(f"training view has {len(dates)} sessions, inner validation needs {sessions}")
    return pd.Timestamp(dates[-sessions])


def _matrix(frame: pd.DataFrame, features: list[str], tickers: list[str] | None) -> pd.DataFrame:
    """Feature frame for LightGBM. Missing values stay NaN (LightGBM treats them as missing)."""
    x = frame[features].astype(np.float64)
    if tickers is not None:
        unknown = set(frame[TICKER]) - set(tickers)
        if unknown:
            raise ValueError(f"tickers not seen in training: {sorted(unknown)}")
        x = x.assign(**{TICKER: pd.Categorical(frame[TICKER], categories=tickers)})
    return x


def _lgb_params(objective: Objective, params: dict[str, float], seed: int, threads: int) -> dict[str, Any]:
    return {
        "objective": "regression" if objective == "log" else "gamma",
        "metric": METRIC[objective],
        "num_leaves": int(params["num_leaves"]),
        "learning_rate": float(params["learning_rate"]),
        "min_data_in_leaf": int(params["min_data_in_leaf"]),
        "feature_fraction": float(params["feature_fraction"]),
        "bagging_fraction": float(params["bagging_fraction"]),
        "bagging_freq": 1,
        "lambda_l2": float(params["lambda_l2"]),
        "seed": seed,
        "num_threads": threads,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }


def early_stopped_rounds(
    inner: pd.DataFrame,
    val: pd.DataFrame,
    objective: Objective,
    params: dict[str, float],
    features: list[str],
    tickers: list[str] | None,
    max_rounds: int,
    patience: int,
    seed: int,
    threads: int,
) -> tuple[int, float, Any]:
    r"""Train on ``inner`` with early stopping on ``val``; return (best rounds, best validation
    metric, booster).

    The metric is a mean per validation row: squared error of $y$ (``log``) or QLIKE (``gamma``).
    LightGBM reports the Gamma deviance as a sum, $2\sum_i\text{QLIKE}_i$, so it is divided by $2n$.
    """
    import lightgbm as lgb

    target = TARGET[objective]
    dtrain = lgb.Dataset(_matrix(inner, features, tickers), label=inner[target].to_numpy())
    dval = lgb.Dataset(_matrix(val, features, tickers), label=val[target].to_numpy(), reference=dtrain)
    booster = lgb.train(
        _lgb_params(objective, params, seed, threads),
        dtrain,
        num_boost_round=max_rounds,
        valid_sets=[dval],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(patience, verbose=False)],
    )
    score = float(booster.best_score["val"][METRIC[objective]])
    if objective == "gamma":
        score /= 2.0 * len(val)
    return int(booster.best_iteration), score, booster


class LgbmForecaster:
    """Pooled gradient-boosted trees on the feature set, one model for all tickers.

    ``fit``: (1) split the realised training rows into an inner block and the last
    ``inner_val_sessions`` sessions, with an embargo between them; (2) find the number of rounds
    by early stopping on that validation block; (3) refit on all realised training rows with that
    number of rounds. Mean absolute SHAP values on the validation block (from the early-stopped
    model) and the smearing factor go to ``diagnostics['extra']``.

    ``retuned`` maps the refit date of a later tuning window (ISO date) to the hyperparameters
    found on it. A fit whose training data ends at $T$ uses the latest entry dated at or before
    $T$, and ``params`` if there is none, so a model never uses hyperparameters tuned on data
    after its own refit date.

    ``shuffle_targets`` permutes the targets among the training rows (leakage rule 5): such a
    model has nothing to learn and must not beat a naive benchmark.
    """

    def __init__(
        self,
        name: str,
        objective: Objective,
        params: dict[str, float],
        features: list[str],
        *,
        ticker_feature: bool,
        max_rounds: int,
        early_stopping_rounds: int,
        inner_val_sessions: int,
        embargo: int,
        seed: int,
        threads: int,
        shuffle_targets: bool = False,
        retuned: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self.name = name
        self.config: dict[str, Any] = {
            "objective": objective,
            "params": dict(params),
            "features": list(features),
            "ticker_feature": ticker_feature,
            "max_rounds": max_rounds,
            "early_stopping_rounds": early_stopping_rounds,
            "inner_val_sessions": inner_val_sessions,
            "embargo": embargo,
            "seed": seed,
            "threads": threads,
            "shuffle_targets": shuffle_targets,
            "retuned": {k: dict(v) for k, v in sorted((retuned or {}).items())},
        }
        self.threads = threads
        self.diagnostics: dict[str, Any] = {}
        self._booster: Any = None
        self._smear = 1.0
        self._tickers: list[str] | None = None

    def _predict_raw(self, booster: Any, frame: pd.DataFrame) -> FloatArray:
        return np.asarray(
            booster.predict(_matrix(frame, self.config["features"], self._tickers)), dtype=float
        )

    def params_at(self, fit_end: pd.Timestamp) -> tuple[str, dict[str, float]]:
        """The tuning window (``"first"`` or its ISO date) and hyperparameters in force at ``fit_end``."""
        usable = [k for k in self.config["retuned"] if pd.Timestamp(k) <= fit_end]
        if not usable:
            return "first", self.config["params"]
        return max(usable), self.config["retuned"][max(usable)]

    def fit(self, train: pd.DataFrame) -> Self:
        import lightgbm as lgb

        c = self.config
        tuned_on, params = self.params_at(pd.Timestamp(train["date"].max()))
        objective: Objective = c["objective"]
        rows = train.loc[train["y"].notna()]
        if c["shuffle_targets"]:
            perm = np.random.default_rng(c["seed"]).permutation(len(rows))
            rows = rows.assign(y=rows["y"].to_numpy()[perm], rv_fwd=rows["rv_fwd"].to_numpy()[perm])
        self._tickers = sorted(rows[TICKER].unique()) if c["ticker_feature"] else None
        calendar = pd.DatetimeIndex(np.sort(train["date"].unique()))
        val_start = inner_val_start(train, c["inner_val_sessions"])
        inner, val = inner_split(rows, calendar, val_start, c["embargo"])
        rounds, score, stopped = early_stopped_rounds(
            inner,
            val,
            objective,
            params,
            c["features"],
            self._tickers,
            c["max_rounds"],
            c["early_stopping_rounds"],
            c["seed"],
            self.threads,
        )
        contrib = stopped.predict(_matrix(val, c["features"], self._tickers), pred_contrib=True)
        names = [*c["features"], *([TICKER] if self._tickers is not None else [])]
        shap = dict(zip(names, np.abs(np.asarray(contrib)[:, :-1]).mean(axis=0).tolist(), strict=True))
        data = lgb.Dataset(
            _matrix(rows, c["features"], self._tickers), label=rows[TARGET[objective]].to_numpy()
        )
        self._booster = lgb.train(_lgb_params(objective, params, c["seed"], self.threads), data, rounds)
        self._smear = 1.0
        if objective == "log":
            self._smear = smearing_factor(rows["y"].to_numpy() - self._predict_raw(self._booster, rows))
        self.diagnostics["extra"] = {
            "rounds": rounds,
            "val_metric": score,
            "smear": self._smear,
            "n_inner": len(inner),
            "n_val": len(val),
            "val_start": str(val_start.date()),
            "tuned_on": tuned_on,
            "shap": shap,
        }
        log.info(
            "%s: %d rounds, validation %s %.5f, smearing %.4f",
            self.name,
            rounds,
            METRIC[objective],
            score,
            self._smear,
        )
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self._booster is None:
            raise ValueError(f"{self.name}: predict called before fit")
        raw = self._predict_raw(self._booster, X)
        values = np.exp(raw) * self._smear if self.config["objective"] == "log" else raw
        return pd.Series(values, index=X.index)
