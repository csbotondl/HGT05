"""Average losses per model from the forecast store. Pure functions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volproject.evaluation.losses import LOSSES, FloatArray, r2_vs_benchmark


def r2_log(realized: FloatArray, forecast: FloatArray) -> float:
    r"""$R^2$ of the forecast on the log scale, without refitting:
    $1-\sum(\ln RV-\ln\hat h)^2/\sum(\ln RV-\overline{\ln RV})^2$."""
    y = np.log(realized)
    return 1.0 - float(((y - np.log(forecast)) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def leakage_alarms(
    table: pd.DataFrame,
    max_r2_log: float,
    max_gain: float,
    reference: str,
    naive: str = "rm22",
    shuffled_suffix: str = "_shuffled",
) -> list[str]:
    """Leakage rules 5 and 6, per proxy.

    Rule 6: a model whose log-scale $R^2$ exceeds ``max_r2_log``, or whose QLIKE is more than
    ``max_gain`` (a fraction) below the ``reference`` model's. Rule 5: a model trained on permuted
    targets (name ending in ``shuffled_suffix``) whose QLIKE is not above the ``naive`` model's.
    Raises if ``reference`` or, when a shuffled model is present, ``naive`` is missing.
    """
    alarms: list[str] = []
    for proxy, grp in table.groupby("target_proxy"):
        qlike = grp.set_index("model")["qlike"]
        if reference not in qlike.index:
            raise ValueError(f"reference model {reference!r} is missing for proxy {proxy}")
        for row in grp.to_dict("records"):
            model = row["model"]
            if row["r2_log"] > max_r2_log:
                alarms.append(f"{proxy}/{model}: log-scale R2 {row['r2_log']:.3f} > {max_r2_log}")
            if row["qlike"] < (1.0 - max_gain) * float(qlike[reference]):
                gain = 1.0 - row["qlike"] / float(qlike[reference])
                alarms.append(f"{proxy}/{model}: QLIKE {gain:.1%} below {reference} (> {max_gain:.0%})")
            if model.endswith(shuffled_suffix):
                if naive not in qlike.index:
                    raise ValueError(f"naive model {naive!r} is missing for proxy {proxy}")
                if row["qlike"] <= float(qlike[naive]):
                    alarms.append(f"{proxy}/{model}: trained on permuted targets but not worse than {naive}")
    return alarms


def loss_table(store: pd.DataFrame, benchmark: str = "rm22") -> pd.DataFrame:
    r"""Per (target proxy, model): mean QLIKE, MSE and log-MSE, the ratio of mean forecast to mean
    realised variance, and $R^2=1-\sum L^{\text{model}}/\sum L^{\text{bench}}$ for QLIKE and MSE.

    Every model of a proxy must cover exactly the same (date, ticker) rows with identical realised
    values; otherwise averages
    would not be comparable and the function raises.
    """
    rows: list[dict[str, str | int | float]] = []
    for proxy, grp in store.groupby("target_proxy", sort=True):
        wide = {
            str(m): g.set_index(["date", "ticker"]).sort_index() for m, g in grp.groupby("model", sort=True)
        }
        if benchmark not in wide:
            raise ValueError(f"benchmark {benchmark!r} has no forecasts for proxy {proxy}")
        base = wide[benchmark]
        for model, g in wide.items():
            if not g.index.equals(base.index):
                raise ValueError(f"{model} and {benchmark} cover different rows for proxy {proxy}")
            rv = g["realized_var"].to_numpy(dtype=float)
            if not np.array_equal(rv, base["realized_var"].to_numpy(dtype=float)):
                raise ValueError(f"{model} and {benchmark} have different realised values for {proxy}")
            fc = g["forecast_var"].to_numpy(dtype=float)
            bench = base["forecast_var"].to_numpy(dtype=float)
            row: dict[str, str | int | float] = {"target_proxy": str(proxy), "model": model, "n": len(g)}
            for name, fn in LOSSES.items():
                row[name] = float(fn(rv, fc).mean())
            row["forecast_to_realized"] = float(fc.mean() / rv.mean())
            row["r2_log"] = r2_log(rv, fc)
            for name in ("qlike", "mse"):
                row[f"r2_{name}_vs_{benchmark}"] = r2_vs_benchmark(
                    LOSSES[name](rv, fc), LOSSES[name](rv, bench)
                )
            rows.append(row)
    return pd.DataFrame(rows)
