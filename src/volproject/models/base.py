"""The single model interface. Every model implements ``Forecaster``; one engine drives them all."""

from __future__ import annotations

from typing import Any, Protocol, Self, runtime_checkable

import pandas as pd


@runtime_checkable
class Forecaster(Protocol):
    """A model that maps the information set at origin ``t`` to a variance forecast.

    ``fit`` receives only rows whose targets are fully realised at the refit date (the walk-forward
    engine enforces this) and must not look at anything else. ``predict`` receives feature rows
    without target columns and returns the forecast of $RV^{(5)}_t$ on the **variance** scale,
    indexed like ``X``.
    """

    name: str
    config: dict[str, Any]

    def fit(self, train: pd.DataFrame) -> Self: ...

    def predict(self, X: pd.DataFrame) -> pd.Series: ...
