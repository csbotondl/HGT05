"""Which models exist, how each is refit, and how to build one from the config."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import Any

from volproject.config import Config
from volproject.features import build
from volproject.models import benchmarks as bm
from volproject.models.base import Forecaster
from volproject.models.garch import Garch, Params
from volproject.models.lgbm import LgbmForecaster, Objective
from volproject.models.lstm import LstmForecaster
from volproject.walkforward.splits import Freq


@dataclass(frozen=True)
class ModelSpec:
    """A model name, its refit schedule, its training window and a factory for a fresh instance."""

    name: str
    refit: Freq
    rolling_window: int | None
    build: Callable[[], Forecaster]
    vix_lag: int = 0  # 1: the model runs on the dataset whose VIX features are lagged one day


def benchmark_specs(cfg: Config, garch_cache: MutableMapping[str, Params] | None = None) -> list[ModelSpec]:
    """RM22, the HAR family (expanding window, plus a rolling-window variant) and the GARCH family."""
    b, h = cfg.benchmarks, cfg.target.horizon
    n = b.har_min_train
    specs = [
        ModelSpec("rm22", b.har_refit, None, bm.RollingMean),
        ModelSpec("har", b.har_refit, None, lambda: bm.LevelHAR("har", n)),
        ModelSpec("loghar", b.har_refit, None, lambda: bm.LogHAR("loghar", min_train=n)),
        ModelSpec("harx", b.har_refit, None, lambda: bm.LogHAR("harx", bm.HARX_REGRESSORS, min_train=n)),
        ModelSpec(
            "loghar_pooled", b.har_refit, None, lambda: bm.LogHAR("loghar_pooled", pooled=True, min_train=n)
        ),
        ModelSpec(
            "loghar_roll",
            b.har_refit,
            b.har_rolling_window,
            lambda: bm.LogHAR("loghar_roll", min_train=min(n, b.har_rolling_window // 2)),
        ),
    ]
    specs.append(
        ModelSpec(
            "harx_vixlag1",
            b.har_refit,
            None,
            lambda: bm.LogHAR("harx_vixlag1", bm.HARX_REGRESSORS, min_train=n),
            vix_lag=1,
        )
    )
    for name, gjr, calibrated in [
        ("garch", False, False),
        ("garch_cal", False, True),
        ("gjr", True, False),
        ("gjr_cal", True, True),
    ]:
        specs.append(
            ModelSpec(
                name,
                b.garch_refit,
                b.garch_window,
                lambda name=name, gjr=gjr, calibrated=calibrated: Garch(
                    name, gjr, calibrated, h, b.garch_min_obs, b.garch_scale, garch_cache
                ),
            )
        )
    return specs


LGBM_VARIANTS: tuple[Objective, ...] = ("log", "gamma")


def lgbm_specs(
    cfg: Config,
    tuned: dict[str, dict[str, float]],
    retuned: dict[str, dict[str, dict[str, float]]] | None = None,
) -> list[ModelSpec]:
    """The two LightGBM variants, the feature ablations of the log variant, and the shuffle test.

    ``tuned`` maps each objective to its tuned hyperparameters; ``retuned`` maps each objective to
    the hyperparameters of later tuning windows, by the window's refit date. Ablations reuse the log variant's
    hyperparameters, so they differ from it in the feature set only. All are refit annually on an
    expanding window.
    """
    missing = set(LGBM_VARIANTS) - set(tuned)
    if missing:
        raise ValueError(f"no tuned hyperparameters for {sorted(missing)}: run the tune stage first")
    c = cfg.lgbm
    no_vix = [f for f in build.ALL_FEATURES if f not in build.VIX_COLS]
    later = retuned or {}
    table: list[tuple[str, Objective, list[str], bool, bool]] = [
        ("lgbm_log", "log", build.ALL_FEATURES, False, False),
        ("lgbm_log_vixlag1", "log", build.ALL_FEATURES, False, False),
        ("lgbm_gamma", "gamma", build.ALL_FEATURES, False, False),
        ("lgbm_log_ticker", "log", build.ALL_FEATURES, True, False),
        ("lgbm_log_har", "log", bm.HAR_REGRESSORS, False, False),
        ("lgbm_log_novix", "log", no_vix, False, False),
        ("lgbm_log_norel", "log", build.BASE_FEATURES, False, False),
        ("lgbm_shuffled", "log", build.ALL_FEATURES, False, True),
    ]
    return [
        ModelSpec(
            name,
            "annual",
            None,
            lambda name=name, objective=objective, features=features, ticker=ticker, shuffle=shuffle: (
                LgbmForecaster(
                    name,
                    objective,
                    tuned[objective],
                    features,
                    ticker_feature=ticker,
                    max_rounds=c.max_rounds,
                    early_stopping_rounds=c.early_stopping_rounds,
                    inner_val_sessions=c.inner_val_sessions,
                    embargo=cfg.evaluation.embargo,
                    seed=cfg.seed,
                    threads=c.threads,
                    shuffle_targets=shuffle,
                    retuned=later.get(objective),
                )
            ),
            vix_lag=1 if name.endswith("_vixlag1") else 0,
        )
        for name, objective, features, ticker, shuffle in table
    ]


ARCH_KEYS = ("seq_len", "hidden", "layers", "dropout")


def lstm_model(
    cfg: Config,
    name: str,
    arch: dict[str, float],
    *,
    ticker_embedding: bool = False,
    n_seeds: int | None = None,
    checkpoints: MutableMapping[str, Any] | None = None,
) -> LstmForecaster:
    """An LSTM forecaster with architecture ``arch`` and every other setting from the config.

    It uses the same inner validation block and embargo as LightGBM.
    """
    c = cfg.lstm
    return LstmForecaster(
        name,
        build.ALL_FEATURES,
        seq_len=int(arch["seq_len"]),
        hidden=int(arch["hidden"]),
        layers=int(arch["layers"]),
        dropout=float(arch["dropout"]),
        ticker_embedding=ticker_embedding,
        embedding_dim=c.embedding_dim,
        lr=c.lr,
        batch_size=c.batch_size,
        max_epochs=c.max_epochs,
        patience=c.patience,
        n_seeds=c.n_seeds if n_seeds is None else n_seeds,
        inner_val_sessions=cfg.lgbm.inner_val_sessions,
        embargo=cfg.evaluation.embargo,
        seed=cfg.seed,
        device=c.device,
        checkpoints=checkpoints,
    )


def lstm_specs(
    cfg: Config, arch: dict[str, float] | None, checkpoints: MutableMapping[str, Any] | None = None
) -> list[ModelSpec]:
    """The LSTM and its ticker-embedding ablation, refit annually on an expanding window."""
    if arch is None or set(ARCH_KEYS) - set(arch):
        raise ValueError("no selected LSTM architecture: run the tune stage for the lstm group first")
    chosen: dict[str, float] = arch
    return [
        ModelSpec(
            name,
            "annual",
            None,
            lambda name=name, emb=emb: lstm_model(
                cfg, name, chosen, ticker_embedding=emb, checkpoints=checkpoints
            ),
            vix_lag=1 if name.endswith("_vixlag1") else 0,
        )
        for name, emb in [("lstm", False), ("lstm_ticker", True), ("lstm_vixlag1", False)]
    ]
