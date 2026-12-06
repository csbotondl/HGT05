"""``make smoke``: run the whole pipeline on the committed 3-ticker, 2-year fixture.

Stages are appended to ``SMOKE_STEPS`` as the phases are built; each takes the working directory.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import yaml

from volproject import paths
from volproject.config import Config, load_config
from volproject.logging_utils import setup_logging

log = logging.getLogger("smoke")

SMOKE_TICKERS = ["SPY", "AAPL", "JPM"]
SMOKE_BUDGET_SECONDS = 60.0


def load_fixture() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the fixture's raw prices (long format) and raw VIX."""
    prices = pd.read_parquet(paths.FIXTURES / "prices_raw.parquet")
    vix = pd.read_parquet(paths.FIXTURES / "vix_raw.parquet")
    if set(prices["ticker"]) != set(SMOKE_TICKERS):
        raise ValueError(f"fixture tickers changed: {sorted(set(prices['ticker']))}")
    return prices, vix


def smoke_config() -> Config:
    """The default config with ``configs/smoke.yaml`` applied on top."""
    return load_config(overrides=yaml.safe_load(paths.SMOKE_CONFIG.read_text()))


def step_fixture(workdir: Path) -> None:
    prices, vix = load_fixture()
    smoke_config()
    log.info("fixture: %d price rows, %d vix rows", len(prices), len(vix))


def step_data(workdir: Path) -> None:
    from volproject.data import pipeline

    prices, vix = load_fixture()
    pipeline.run_from_frames(smoke_config(), prices, vix, "smoke-fixture")


def step_features(workdir: Path) -> None:
    from volproject.features import pipeline

    pipeline.run(smoke_config(), force=True)


def step_benchmarks(workdir: Path) -> None:
    from volproject.evaluation import pipeline as evaluation
    from volproject.walkforward import pipeline

    pipeline.run(smoke_config(), scope="dev", group="benchmarks")
    evaluation.run(smoke_config(), scope="dev")


def step_lgbm(workdir: Path) -> None:
    from volproject.evaluation import pipeline as evaluation
    from volproject.walkforward import pipeline

    pipeline.tune_lgbm(smoke_config())
    pipeline.run(smoke_config(), scope="dev", group="lgbm")
    evaluation.run(smoke_config(), scope="dev")


def step_lstm(workdir: Path) -> None:
    from volproject.evaluation import pipeline as evaluation
    from volproject.walkforward import pipeline

    pipeline.tune_lstm(smoke_config())
    pipeline.run(smoke_config(), scope="dev", group="lstm")
    evaluation.run(smoke_config(), scope="dev")


SMOKE_STEPS: list[Callable[[Path], None]] = [
    step_fixture,
    step_data,
    step_features,
    step_benchmarks,
    step_lgbm,
]
# torch and lightgbm cannot share a process (D-007): the LSTM path is a second smoke run
TORCH_STEPS: list[Callable[[Path], None]] = [
    step_fixture,
    step_data,
    step_features,
    step_benchmarks,
    step_lstm,
]


def run(workdir: Path | None = None, steps: list[Callable[[Path], None]] | None = None) -> float:
    """Run the smoke steps (``SMOKE_STEPS`` unless given); return the elapsed seconds."""
    t0 = time.perf_counter()
    if workdir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return run(Path(tmp), steps)
    with paths.override(workdir):
        for step in SMOKE_STEPS if steps is None else steps:
            step(workdir)
    return time.perf_counter() - t0


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    torch_run = "--torch" in (sys.argv[1:] if argv is None else argv)
    elapsed = run(steps=TORCH_STEPS if torch_run else SMOKE_STEPS)
    log.info("smoke ok in %.1fs (budget %.0fs)", elapsed, SMOKE_BUDGET_SECONDS)
    if elapsed > SMOKE_BUDGET_SECONDS:
        log.error("smoke run exceeded its time budget")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
