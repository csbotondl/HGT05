"""The freeze: ``configs/frozen.yaml`` records every specification before any out-of-sample
forecast exists, and out-of-sample work is refused unless the current state still matches it."""

from __future__ import annotations

import logging
import subprocess
from typing import Any

import pandas as pd
import yaml

from volproject import paths
from volproject.config import Config, spec_hash
from volproject.data.io import sha256_file, write_text_atomic
from volproject.features.pipeline import VARIANTS, dataset_path
from volproject.walkforward import pipeline

log = logging.getLogger("freeze")


def snapshot(cfg: Config) -> dict[str, Any]:
    """Everything the out-of-sample results depend on, with a hash per item.

    Config (which holds every evaluation setting and the retune search settings), the dependency
    lock file, dataset files, the tuned LightGBM hyperparameters of the first window, the selected
    LSTM architecture, and every registered model's specification (as used on the development
    period; later LightGBM retunes are outputs of the frozen search settings, not inputs).
    Model groups that are not ready (not tuned) are absent; ``write_frozen`` refuses that case.
    """
    _, jobs = pipeline.plan(cfg, "dev")
    models: dict[str, Any] = {}
    for job in jobs:
        spec = {
            "refit": job.spec.refit,
            "rolling_window": job.spec.rolling_window,
            "vix_lag": job.spec.vix_lag,
            "config": job.spec.build().config,
        }
        entry = {**spec, "hash": spec_hash(spec)}
        if models.setdefault(job.spec.name, entry) != entry:
            raise ValueError(f"model {job.spec.name} has different specifications across proxies")
    config = cfg.model_dump(mode="json")
    return {
        "lockfile": sha256_file(paths.ROOT / "uv.lock"),
        "config_hash": spec_hash(config),
        "config": config,
        "datasets": {dataset_path(p, lag).name: sha256_file(dataset_path(p, lag)) for p, lag in VARIANTS},
        "lgbm_tuned": pipeline.load_tuned(cfg),
        "lstm_arch": pipeline.load_lstm_arch(cfg),
        "models": dict(sorted(models.items())),
    }


def fingerprint(snap: dict[str, Any]) -> dict[str, str]:
    """The hashes that must stay equal after the freeze, by item name."""
    out = {"config": str(snap["config_hash"]), "lockfile": str(snap["lockfile"])}
    out |= {f"dataset:{k}": str(v) for k, v in snap["datasets"].items()}
    out |= {f"model:{k}": str(v["hash"]) for k, v in snap["models"].items()}
    out["lgbm_tuned"] = spec_hash(snap["lgbm_tuned"])
    out["lstm_arch"] = spec_hash(snap["lstm_arch"])
    return out


def write_frozen(cfg: Config, force: bool = False, allow_partial: bool = False) -> dict[str, Any]:
    """Write ``configs/frozen.yaml``.

    An existing freeze is never replaced unless ``force``. Every model group must be ready unless
    ``allow_partial`` (tests only): a group that becomes ready later changes the fingerprint, so
    it could not be run out of sample under a partial freeze anyway.
    """
    if paths.FROZEN_CONFIG.exists() and not force:
        raise RuntimeError(f"{paths.FROZEN_CONFIG} exists: the freeze happens once (use --force to redo it)")
    missing = [g for g in pipeline.GROUPS if not pipeline.group_ready(cfg, g, "dev")]
    if missing and not allow_partial:
        raise ValueError(f"cannot freeze: model groups without tuned settings: {missing}")
    if force and any(paths.FORECAST_PARTS.glob("oos/*/*/*.parquet")):
        raise RuntimeError("out-of-sample forecasts exist: the freeze cannot be redone")
    head, dirty = _git("rev-parse", "HEAD"), _git("status", "--porcelain", "--", "src", "configs", "uv.lock")
    if dirty and not allow_partial:
        raise RuntimeError(f"commit source and config changes before freezing:\n{dirty}")
    snap = {"git_commit": head, **snapshot(cfg)}
    write_text_atomic(yaml.safe_dump(snap, sort_keys=False), paths.FROZEN_CONFIG)
    log.info("frozen: %d models, config hash %s", len(snap["models"]), snap["config_hash"][:12])
    return snap


def _git(*args: str) -> str:
    """Output of a git command run in the project root ("" if git is unavailable)."""
    try:
        done = subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True, check=True)
    except OSError, subprocess.CalledProcessError:
        return ""
    return done.stdout.strip()


def changes_since_freeze() -> pd.DataFrame:
    """Source, config and lock files that differ from the commit recorded at the freeze
    (committed or not). Every row is a change made after the freeze and must be accounted for in
    the report; plotting and report code is expected here, model and evaluation code is not."""
    commit = str(yaml.safe_load(paths.FROZEN_CONFIG.read_text()).get("git_commit", ""))
    names = _git("diff", "--name-only", commit, "--", "src", "configs", "uv.lock") if commit else ""
    files = [n for n in names.splitlines() if n and n != "configs/frozen.yaml"]
    return pd.DataFrame({"frozen_commit": commit, "file": files})


def require_frozen(cfg: Config) -> None:
    """Raise unless ``configs/frozen.yaml`` exists and matches the current config, data, tuned
    settings and model specifications."""
    if not paths.FROZEN_CONFIG.exists():
        raise RuntimeError(
            "out-of-sample work is refused until configs/frozen.yaml exists (run the freeze stage)"
        )
    frozen = fingerprint(yaml.safe_load(paths.FROZEN_CONFIG.read_text()))
    current = fingerprint(snapshot(cfg))
    changed = sorted(k for k in frozen.keys() | current.keys() if frozen.get(k) != current.get(k))
    if changed:
        raise RuntimeError(f"the current state differs from configs/frozen.yaml in: {changed}")
