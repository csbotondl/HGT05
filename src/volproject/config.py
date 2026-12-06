"""Typed, validated project configuration (loaded from ``configs/default.yaml``)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from volproject import paths


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Universe(_Frozen):
    etf: str
    stocks: dict[str, list[str]]
    cross_check: list[str] = Field(default_factory=list)

    @property
    def stock_list(self) -> list[str]:
        return [t for group in self.stocks.values() for t in group]

    @property
    def tickers(self) -> list[str]:
        """ETF first, then the stocks, in config order."""
        return [self.etf, *self.stock_list]

    @property
    def sector_of(self) -> dict[str, str]:
        out = {t: s for s, group in self.stocks.items() for t in group}
        out[self.etf] = "Index ETF"
        return out

    @model_validator(mode="after")
    def _unique(self) -> Universe:
        if len(set(self.tickers)) != len(self.tickers):
            raise ValueError("duplicate tickers in universe")
        return self


class Sample(_Frozen):
    start: dt.date
    dev_end: dt.date
    val_start: dt.date
    val_end: dt.date
    oos_start: dt.date

    @model_validator(mode="after")
    def _ordered(self) -> Sample:
        if not (self.start < self.val_start <= self.val_end <= self.dev_end < self.oos_start):
            raise ValueError("sample dates must satisfy start < val_start <= val_end <= dev_end < oos_start")
        return self


class DataCfg(_Frozen):
    vix_url: str
    max_retries: int = Field(ge=1)
    backoff_seconds: float = Field(gt=0)
    extreme_return: float = Field(gt=0)
    overnight_robust_sd: float = Field(gt=0)
    vix_max_ffill_days: int = Field(ge=0)
    spy_gspc_min_corr: float = Field(gt=0, le=1)
    market_wide_spy_move: float = Field(gt=0)
    market_wide_min_tickers: int = Field(ge=1)
    volume_spike_ratio: float = Field(gt=1)
    volume_spike_window: int = Field(ge=2)
    reversal_ratio: float = Field(gt=0, lt=1)
    vix_cross_check_tol: float = Field(gt=0)
    revision_tol: float = Field(gt=0)


class TargetCfg(_Frozen):
    horizon: int = Field(ge=1)
    floor_quantile: float = Field(gt=0, lt=0.5)
    overnight_floor_quantile: float = Field(gt=0, lt=0.5)
    har_windows: dict[str, int]
    volume_window: int = Field(ge=2)


class BenchmarkCfg(_Frozen):
    har_refit: Literal["monthly", "annual"]
    har_min_train: int = Field(ge=50)
    har_rolling_window: int = Field(ge=100)
    garch_window: int = Field(ge=250)
    garch_min_obs: int = Field(ge=100)
    garch_scale: float = Field(gt=0)
    garch_refit: Literal["monthly", "annual"]


class LgbmCfg(_Frozen):
    n_trials: int = Field(ge=1)
    max_rounds: int = Field(ge=1)
    early_stopping_rounds: int = Field(ge=1)
    retune_years: list[int]
    inner_val_sessions: int = Field(ge=20)
    threads: int = Field(ge=1)
    search_space: dict[str, tuple[float, float]]


class LstmCfg(_Frozen):
    seq_lens: list[int]
    hidden_sizes: list[int]
    num_layers: list[int]
    dropouts: list[float]
    lr: float = Field(gt=0)
    batch_size: int = Field(ge=1)
    max_epochs: int = Field(ge=1)
    patience: int = Field(ge=1)
    n_seeds: int = Field(ge=1)
    embedding_dim: int = Field(ge=1)
    device: Literal["auto", "cpu", "mps"]


class EvalCfg(_Frozen):
    embargo: int = Field(ge=0)
    dm_lags: list[int]
    mcs_alpha: float = Field(gt=0, lt=1)
    mcs_block: int = Field(ge=1)
    mcs_reps: int = Field(ge=10)
    subperiods: dict[str, tuple[dt.date, dt.date]]
    alarm_r2_log: float
    alarm_qlike_gain: float
    primary_proxy: Literal["gk", "r2"]
    primary_dm_lag: int = Field(ge=0)
    nonoverlap_dm_lag: int = Field(ge=0)
    reference: str
    naive: str
    main_models: list[str]
    dm_pairs: list[tuple[str, str]]
    mz_lags: int = Field(ge=0)
    holm_alpha: float = Field(gt=0, lt=1)
    figure_models: list[str]
    figure_tickers: list[str]
    figure_window: tuple[dt.date, dt.date]


class Config(_Frozen):
    universe: Universe
    sample: Sample
    data: DataCfg
    target: TargetCfg
    seed: int
    benchmarks: BenchmarkCfg
    lgbm: LgbmCfg
    lstm: LstmCfg
    evaluation: EvalCfg

    @model_validator(mode="after")
    def _embargo_covers_horizon(self) -> Config:
        if self.evaluation.embargo < self.target.horizon:
            raise ValueError("embargo must be at least the forecast horizon (leakage rule 3)")
        return self


def load_config(path: Path | None = None, overrides: dict[str, Any] | None = None) -> Config:
    """Load and validate the YAML config; ``overrides`` replaces top-level sections key by key."""
    path = path or paths.DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"config file is empty or not a mapping: {path}")
    for section, values in (overrides or {}).items():
        if isinstance(values, dict) and isinstance(raw.get(section), dict):
            raw[section] = {**raw[section], **values}
        else:
            raw[section] = values
    return Config.model_validate(raw)


def spec_hash(spec: Any) -> str:
    """SHA-256 of a plain-JSON object with sorted keys (used for the freeze and artifact metadata).

    Only JSON types are accepted (dict, list, str, int, float, bool, None): anything else raises
    ``TypeError``, so the hash can never depend on ``repr`` output, memory addresses or hash seeds.
    Pydantic models should be passed as ``model.model_dump(mode="json")``.
    """
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
