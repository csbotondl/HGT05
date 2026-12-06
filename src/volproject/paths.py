"""All filesystem locations used by the project. No other module builds paths by hand."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT: Path = Path(os.environ.get("VOLPROJECT_ROOT", Path(__file__).resolve().parents[2]))

CONFIGS = ROOT / "configs"
DEFAULT_CONFIG = CONFIGS / "default.yaml"
SMOKE_CONFIG = CONFIGS / "smoke.yaml"
CORPORATE_EVENTS = CONFIGS / "corporate_events.yaml"
FROZEN_CONFIG = CONFIGS / "frozen.yaml"

DATA = Path(os.environ.get("VOLPROJECT_DATA", ROOT / "data"))
RAW = DATA / "raw"
LEGACY_RAW_YAHOO = RAW / "yahoo"  # owner's 2026-10-17 CSV snapshot (read-only, never modified)
LEGACY_RAW_VIX = RAW / "vix"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
FORECASTS = DATA / "forecasts"
FORECAST_PARTS = FORECASTS / "parts"
FORECAST_STORE = FORECASTS / "forecasts.parquet"

ARTIFACTS = Path(os.environ.get("VOLPROJECT_ARTIFACTS", ROOT / "artifacts"))
OPTUNA_DB = ARTIFACTS / "optuna.db"
LOGS = ROOT / "logs"

REPORTS = Path(os.environ.get("VOLPROJECT_REPORTS", ROOT / "reports"))
FIGURES = REPORTS / "figures"
TABLES = REPORTS / "tables"
DATA_QUALITY_REPORT = REPORTS / "data_quality.md"
FINAL_REPORT = REPORTS / "final_report.md"

FIXTURES = ROOT / "tests" / "fixtures"


_DERIVED = {
    "RAW": ("DATA", "raw"),
    "LEGACY_RAW_YAHOO": ("DATA", "raw/yahoo"),
    "LEGACY_RAW_VIX": ("DATA", "raw/vix"),
    "INTERIM": ("DATA", "interim"),
    "PROCESSED": ("DATA", "processed"),
    "FORECASTS": ("DATA", "forecasts"),
    "FORECAST_PARTS": ("DATA", "forecasts/parts"),
    "FORECAST_STORE": ("DATA", "forecasts/forecasts.parquet"),
    "OPTUNA_DB": ("ARTIFACTS", "optuna.db"),
    "FIGURES": ("REPORTS", "figures"),
    "TABLES": ("REPORTS", "tables"),
    "DATA_QUALITY_REPORT": ("REPORTS", "data_quality.md"),
    "FINAL_REPORT": ("REPORTS", "final_report.md"),
}


@contextmanager
def override(workdir: Path) -> Iterator[None]:
    """Point every output location (data, artifacts, reports, logs, frozen config) at ``workdir``.

    Used by the smoke run and by tests so they can never write into the real project outputs.
    Code must read locations as ``paths.X`` at call time, never ``from paths import X``.
    """
    g = globals()
    names = ["DATA", "ARTIFACTS", "REPORTS", "LOGS", "FROZEN_CONFIG", *_DERIVED]
    saved = {k: g[k] for k in names}
    try:
        g["DATA"], g["ARTIFACTS"] = workdir / "data", workdir / "artifacts"
        g["REPORTS"], g["LOGS"] = workdir / "reports", workdir / "logs"
        g["FROZEN_CONFIG"] = workdir / "frozen.yaml"
        for name, (base, rel) in _DERIVED.items():
            g[name] = g[base] / rel
        yield
    finally:
        g.update(saved)


def ensure(path: Path) -> Path:
    """Create ``path`` (a directory) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
