"""Econometric benchmarks: rolling mean and the HAR family. All implement ``Forecaster``."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
import pandas as pd

from volproject.models.common import FloatArray, design, fit_rows, ols, smearing_factor

HAR_REGRESSORS = ["log_rv_d", "log_rv_w", "log_rv_m"]
HARX_REGRESSORS = [*HAR_REGRESSORS, "log_iv", "ret_neg"]


class RollingMean:
    r"""RM22: $\widehat{RV}^{(5)}_t = RV^m_t$, the mean daily variance of the last 22 sessions."""

    def __init__(self, name: str = "rm22") -> None:
        self.name = name
        self.config: dict[str, Any] = {"window_feature": "log_rv_m"}
        self.diagnostics: dict[str, Any] = {}

    def fit(self, train: pd.DataFrame) -> Self:
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(np.exp(X["log_rv_m"].to_numpy(dtype=float)), index=X.index)


class _PerTickerRegression:
    """Fit one coefficient vector per ticker (or one pooled vector) and predict by ticker."""

    regressors: list[str]

    def __init__(self, name: str, regressors: list[str], pooled: bool, min_train: int) -> None:
        self.name = name
        self.regressors = regressors
        self.pooled = pooled
        self.min_train = min_train
        self.config: dict[str, Any] = {"regressors": regressors, "pooled": pooled, "min_train": min_train}
        self.diagnostics: dict[str, Any] = {}
        self._params: dict[str, dict[str, Any]] = {}

    def _groups(self, frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
        if self.pooled:
            return [("__pooled__", frame)]
        return [(str(t), g) for t, g in frame.groupby("ticker", sort=False)]

    def _fit_one(self, rows: pd.DataFrame) -> dict[str, Any]:
        raise NotImplementedError

    def _predict_one(self, params: dict[str, Any], rows: pd.DataFrame) -> FloatArray:
        raise NotImplementedError

    def fit(self, train: pd.DataFrame) -> Self:
        rows = fit_rows(train, self.regressors, self.name)
        self._params = {}
        for key, grp in self._groups(rows):
            if len(grp) < self.min_train:
                raise ValueError(
                    f"{self.name}: only {len(grp)} training rows for {key} (need {self.min_train})"
                )
            self._params[key] = self._fit_one(grp)
        self.diagnostics["n_train"] = len(rows)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=X.index, dtype=float)
        for key, grp in self._groups(X):
            if key not in self._params:
                raise ValueError(f"{self.name}: no fitted parameters for {key}")
            out.loc[grp.index] = self._predict_one(self._params[key], grp)
        return out


class LogHAR(_PerTickerRegression):
    r"""HAR in logs with Duan smearing (the primary benchmark).

    $$y_t=\beta_0+\beta_d\ln RV^d_t+\beta_w\ln RV^w_t+\beta_m\ln RV^m_t+\varepsilon_t,\qquad
    \widehat{RV}^{(5)}_t=\exp(\hat y_t)\,\hat s,\quad \hat s=\tfrac1n\sum_{i\in\text{train}}e^{\hat e_i}.$$

    ``regressors`` may add $\ln IV_t$ and $r_t^-$ (HAR-X). Estimated per ticker unless ``pooled``.
    """

    def __init__(
        self,
        name: str = "loghar",
        regressors: list[str] | None = None,
        pooled: bool = False,
        min_train: int = 500,
    ) -> None:
        super().__init__(name, regressors or HAR_REGRESSORS, pooled, min_train)

    def _fit_one(self, rows: pd.DataFrame) -> dict[str, Any]:
        x, y = design(rows, self.regressors), rows["y"].to_numpy(dtype=float)
        beta = ols(x, y)
        return {"beta": beta, "smear": smearing_factor(y - x @ beta)}

    def _predict_one(self, params: dict[str, Any], rows: pd.DataFrame) -> FloatArray:
        return np.exp(design(rows, self.regressors) @ params["beta"]) * params["smear"]


class LevelHAR(_PerTickerRegression):
    r"""HAR in levels (Corsi, 2009), per ticker:

    $$RV^{(5)}_t=\beta_0+\beta_d RV^d_t+\beta_w RV^w_t+\beta_m RV^m_t+\varepsilon_t .$$

    A linear model can forecast a negative variance; such forecasts are replaced by the smallest
    realised target in that ticker's training window, and ``diagnostics['floored']`` counts them.
    """

    def __init__(self, name: str = "har", min_train: int = 500) -> None:
        super().__init__(name, HAR_REGRESSORS, False, min_train)
        self.diagnostics["floored"] = 0

    @staticmethod
    def _levels(rows: pd.DataFrame) -> FloatArray:
        x = np.exp(rows[HAR_REGRESSORS].to_numpy(dtype=float))
        if not np.isfinite(x).all():
            raise ValueError("non-finite HAR regressors")
        return np.column_stack([np.ones(len(rows)), x])

    def _fit_one(self, rows: pd.DataFrame) -> dict[str, Any]:
        target = rows["rv_fwd"].to_numpy(dtype=float)
        return {"beta": ols(self._levels(rows), target), "floor": float(target.min())}

    def _predict_one(self, params: dict[str, Any], rows: pd.DataFrame) -> FloatArray:
        pred = self._levels(rows) @ params["beta"]
        low = pred < params["floor"]
        self.diagnostics["floored"] += int(low.sum())
        return np.where(low, params["floor"], pred)
