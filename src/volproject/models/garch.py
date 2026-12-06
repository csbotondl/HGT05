r"""GARCH(1,1) and GJR-GARCH(1,1,1) with Student-$t$ innovations and a constant mean.

Parameters are estimated with the ``arch`` package on $100\,r_t$; the variance filter and the
multi-step forecast are implemented here so that the timing is explicit: the forecast made at
origin $t$ is a function of returns up to $t$ and of parameters estimated at the refit date.
"""

from __future__ import annotations

import logging
from collections.abc import MutableMapping
from typing import Any, Self

import numpy as np
import pandas as pd

from volproject.models.common import FloatArray, ols

log = logging.getLogger("models")

PARAM_KEYS = ("mu", "omega", "alpha", "gamma", "beta", "nu")
Params = dict[str, float]


def estimate(scaled_returns: FloatArray, gjr: bool) -> Params:
    r"""Maximum-likelihood estimates of $(\mu,\omega,\alpha,\gamma,\beta,\nu)$ ($\gamma=0$ unless ``gjr``).

    Also returns ``converged`` (1.0 if the optimiser reported success).
    """
    from arch import arch_model

    model = arch_model(
        scaled_returns, mean="constant", vol="garch", p=1, o=1 if gjr else 0, q=1, dist="t", rescale=False
    )
    res = model.fit(disp="off", show_warning=False)
    p = res.params
    out: Params = {
        "mu": float(p["mu"]),
        "omega": float(p["omega"]),
        "alpha": float(p["alpha[1]"]),
        "gamma": float(p["gamma[1]"]) if gjr else 0.0,
        "beta": float(p["beta[1]"]),
        "nu": float(p["nu"]),
        "converged": float(res.convergence_flag == 0),
    }
    if not all(np.isfinite(v) for v in out.values()):
        raise ValueError(f"GARCH estimation returned non-finite parameters: {out}")
    return out


def filter_next(scaled_returns: FloatArray, params: Params, first_var: float) -> FloatArray:
    r"""One-step-ahead conditional variances $\sigma^2_{t+1\mid t}$ for every $t$ in the input.

    $$\varepsilon_t=x_t-\mu,\qquad
    \sigma^2_{t+1}=\omega+\bigl(\alpha+\gamma\,\mathbf 1[\varepsilon_t<0]\bigr)\varepsilon_t^2
    +\beta\,\sigma^2_t ,$$

    with $\sigma^2$ of the first observation equal to ``first_var``. Entry $t$ depends on
    $x_s$, $s\le t$, only.
    """
    eps = scaled_returns - params["mu"]
    shock = (params["alpha"] + params["gamma"] * (eps < 0)) * eps**2
    out = np.empty(eps.shape, dtype=np.float64)
    prev = first_var
    omega, beta = params["omega"], params["beta"]
    for i in range(eps.size):
        prev = omega + shock[i] + beta * prev
        out[i] = prev
    return out


def mean_forecast(next_var: FloatArray, params: Params, horizon: int) -> FloatArray:
    r"""Average of the 1- to $h$-step variance forecasts, from $h_{t+1\mid t}=\sigma^2_{t+1\mid t}$:

    $$h_{t+j\mid t}=\omega+\Bigl(\alpha+\tfrac{\gamma}{2}+\beta\Bigr)h_{t+j-1\mid t}\quad(j\ge2),\qquad
    \bar h_t=\frac1h\sum_{j=1}^{h}h_{t+j\mid t}.$$

    The factor $\gamma/2$ is $\gamma\,P(\varepsilon<0)$ for a symmetric innovation density.
    """
    persistence = params["alpha"] + params["gamma"] / 2.0 + params["beta"]
    step = np.asarray(next_var, dtype=np.float64)
    total = step.copy()
    for _ in range(horizon - 1):
        step = params["omega"] + persistence * step
        total = total + step
    return total / horizon


class Garch:
    r"""GARCH or GJR forecaster of $RV^{(h)}_t$: $\bar h_t/s^2$ with $s$ the return scale (100).

    ``fit`` estimates one parameter vector per ticker on the returns in the training view (the
    engine passes a rolling window) and filters to the refit date; ``predict`` keeps the
    parameters fixed and filters forward through the block's own returns, day by day.

    With ``calibrated`` the forecast is $a+b\,\bar h_t$, the per-ticker OLS map of the realised
    target on $\bar h$ over training rows only; forecasts below the smallest training target are
    replaced by it and counted in ``diagnostics['floored']``.

    ``cache`` (any mutable mapping) stores estimated parameters by (spec, ticker, window), so an
    interrupted run, the calibrated variant and the second target proxy do not re-estimate.
    """

    def __init__(
        self,
        name: str,
        gjr: bool,
        calibrated: bool,
        horizon: int,
        min_obs: int,
        scale: float,
        cache: MutableMapping[str, Params] | None = None,
    ) -> None:
        self.name = name
        self.gjr, self.calibrated, self.horizon, self.min_obs, self.scale = (
            gjr,
            calibrated,
            horizon,
            min_obs,
            scale,
        )
        self.config: dict[str, Any] = {
            "gjr": gjr,
            "calibrated": calibrated,
            "horizon": horizon,
            "min_obs": min_obs,
            "scale": scale,
            "dist": "t",
            "mean": "constant",
        }
        self.cache: MutableMapping[str, Params] = {} if cache is None else cache
        self.diagnostics: dict[str, Any] = {"floored": 0, "not_converged": 0, "estimated": 0}
        self._state: dict[str, dict[str, Any]] = {}

    def _params(self, ticker: str, dates: pd.Series, x: FloatArray) -> Params:
        spec = "gjr" if self.gjr else "garch"
        key = f"{spec}/{ticker}_{dates.iloc[0]:%Y%m%d}_{dates.iloc[-1]:%Y%m%d}"
        if key not in self.cache:
            self.cache[key] = estimate(x, self.gjr)
            self.diagnostics["estimated"] += 1
        params = self.cache[key]
        if params["converged"] == 0.0:
            log.warning("%s: optimiser did not converge for %s; its estimates are used", self.name, key)
            self.diagnostics["not_converged"] += 1
        return params

    def _hbar(self, x: FloatArray, params: Params, first_var: float) -> tuple[FloatArray, float]:
        """Forecasts on the variance scale of unscaled returns, and the last one-step variance."""
        nxt = filter_next(x, params, first_var)
        return mean_forecast(nxt, params, self.horizon) / self.scale**2, float(nxt[-1])

    def fit(self, train: pd.DataFrame) -> Self:
        self._state = {}
        for ticker, grp in train.groupby("ticker", sort=False):
            g = grp.sort_values("date")
            missing = int(g["ret"].isna().sum())
            if missing:
                log.debug("%s %s: dropped %d rows without a return", self.name, ticker, missing)
            g = g.loc[g["ret"].notna()]
            if len(g) < self.min_obs:
                raise ValueError(f"{self.name}: only {len(g)} returns for {ticker} (need {self.min_obs})")
            x = g["ret"].to_numpy(dtype=np.float64) * self.scale
            params = self._params(str(ticker), g["date"], x)
            hbar, last_var = self._hbar(x, params, float(np.var(x - params["mu"])))
            state: dict[str, Any] = {"params": params, "last_var": last_var, "last_date": g["date"].iloc[-1]}
            if self.calibrated:
                target = g["rv_fwd"].to_numpy(dtype=np.float64)
                ok = np.isfinite(target)
                design = np.column_stack([np.ones(int(ok.sum())), hbar[ok]])
                state["map"] = ols(design, target[ok])
                state["floor"] = float(target[ok].min())
            self._state[str(ticker)] = state
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        out = pd.Series(np.nan, index=X.index, dtype=float)
        for ticker, grp in X.groupby("ticker", sort=False):
            state = self._state.get(str(ticker))
            if state is None:
                raise ValueError(f"{self.name}: no fitted parameters for {ticker}")
            g = grp.sort_values("date")
            if g["ret"].isna().any() or g["date"].iloc[0] <= state["last_date"]:  # the engine's blocks
                # start on the session after the refit date and the panel has no gaps (build_dataset)
                raise ValueError(f"{self.name}: {ticker} needs returns on dates after the refit date")
            x = g["ret"].to_numpy(dtype=np.float64) * self.scale
            pred, _ = self._hbar(x, state["params"], state["last_var"])
            if self.calibrated:
                pred = state["map"][0] + state["map"][1] * pred
                low = pred < state["floor"]
                self.diagnostics["floored"] += int(low.sum())
                pred = np.where(low, state["floor"], pred)
            out.loc[g.index] = pred
        return out
