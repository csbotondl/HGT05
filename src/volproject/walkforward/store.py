"""Forecast store I/O: part files per (scope, proxy, model, block), the combined store, caches."""

from __future__ import annotations

import json
import logging
import pickle
import shutil
from collections.abc import Iterator, MutableMapping
from pathlib import Path
from typing import Any

import pandas as pd

from volproject import paths
from volproject.data.io import write_bytes_atomic, write_json_atomic, write_parquet_atomic
from volproject.data.schemas import FORECASTS

log = logging.getLogger("forecast")
META = "_meta.json"


class JsonDirCache(MutableMapping[str, Any]):
    """A mapping stored as one JSON file per key under ``root`` (keys may contain ``/``)."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def __getitem__(self, key: str) -> Any:
        path = self._path(key)
        if not path.exists():
            raise KeyError(key)
        return json.loads(path.read_text())

    def __setitem__(self, key: str, value: Any) -> None:
        write_json_atomic(value, self._path(key))

    def __delitem__(self, key: str) -> None:
        if not self._path(key).exists():
            raise KeyError(key)
        self._path(key).unlink()

    def __iter__(self) -> Iterator[str]:
        for p in sorted(self.root.rglob("*.json")):
            yield p.relative_to(self.root).with_suffix("").as_posix()

    def __len__(self) -> int:
        return sum(1 for _ in self)


class PickleDirCache(MutableMapping[str, Any]):
    """Like ``JsonDirCache`` for arbitrary Python objects (model checkpoints), one pickle per key.

    Only files this project wrote under ``artifacts/`` are ever read back.
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.pkl"

    def __getitem__(self, key: str) -> Any:
        path = self._path(key)
        if not path.exists():
            raise KeyError(key)
        return pickle.loads(path.read_bytes())

    def __setitem__(self, key: str, value: Any) -> None:
        write_bytes_atomic(pickle.dumps(value), self._path(key))

    def __delitem__(self, key: str) -> None:
        if not self._path(key).exists():
            raise KeyError(key)
        self._path(key).unlink()

    def __iter__(self) -> Iterator[str]:
        for p in sorted(self.root.rglob("*.pkl")):
            yield p.relative_to(self.root).with_suffix("").as_posix()

    def __len__(self) -> int:
        return sum(1 for _ in self)


SEEDS = "seeds"


def write_seed_forecasts(directory: Path, refit_id: str, forecasts: pd.DataFrame) -> None:
    """Per-seed forecasts of one block (date, ticker, one column per seed), beside the part files."""
    write_parquet_atomic(forecasts, directory / SEEDS / f"{refit_id}.parquet")


def read_seed_forecasts(directory: Path) -> pd.DataFrame:
    files = sorted((directory / SEEDS).glob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def model_dir(scope: str, proxy: str, model: str) -> Path:
    return paths.FORECAST_PARTS / scope / proxy / model


def prepare_model_dir(directory: Path, run_hash: str, force: bool) -> None:
    """Make ``directory`` ready for parts of the run identified by ``run_hash``.

    Parts written by a different run (other data, config, model spec or range) are deleted, so a
    resumed run only ever completes a set of parts that belong together.
    """
    meta = directory / META
    stale = meta.exists() and json.loads(meta.read_text()).get("run_hash") != run_hash
    if directory.exists() and (force or stale or not meta.exists()):
        log.info("discarding %s parts in %s", "stale" if stale else "old", directory)
        shutil.rmtree(directory)
    if not meta.exists():
        write_json_atomic({"run_hash": run_hash}, meta)


def part_path(directory: Path, refit_id: str) -> Path:
    return directory / f"{refit_id}.parquet"


def write_part(directory: Path, refit_id: str, forecasts: pd.DataFrame, info: dict[str, Any]) -> None:
    """Write the block's diagnostics, then its forecasts (the parquet file marks the block done)."""
    write_json_atomic(info, directory / f"{refit_id}.json")
    write_parquet_atomic(forecasts, part_path(directory, refit_id))


def read_infos(scope: str) -> pd.DataFrame:
    """One row per stored block of ``scope``: proxy, model, refit_id and the block's diagnostics."""
    rows: list[dict[str, Any]] = []
    for path in sorted((paths.FORECAST_PARTS / scope).glob("*/*/*.json")):
        if path.name == META:
            continue
        rows.append(
            {
                "target_proxy": path.parts[-3],
                "model": path.parts[-2],
                "refit_id": path.stem,
                **json.loads(path.read_text()),
            }
        )
    return pd.DataFrame(rows)


def combine(valid: dict[tuple[str, str, str], str]) -> tuple[pd.DataFrame, set[tuple[str, str, str]]]:
    """Concatenate the complete, current part sets into the validated forecast store and write it.

    ``valid`` maps (scope, proxy, model) to the run hash the current data, config and registry
    imply. A model directory with another hash (older data or settings) or one that is no longer
    registered is left out and reported, so the store never mixes runs. Returns the store and the
    (scope, proxy, model) keys it contains; tables built from part diagnostics use the same keys.
    """
    frames: list[pd.DataFrame] = []
    included: set[tuple[str, str, str]] = set()
    for directory in sorted(p for p in paths.FORECAST_PARTS.glob("*/*/*") if p.is_dir()):
        key = (directory.parts[-3], directory.parts[-2], directory.parts[-1])
        meta = directory / META
        found = json.loads(meta.read_text()).get("run_hash") if meta.exists() else None
        if valid.get(key) != found:
            log.warning("leaving out %s: its parts do not belong to the current run", "/".join(key))
            continue
        parts = [pd.read_parquet(f) for f in sorted(directory.glob("*.parquet"))]
        if parts:
            frames += parts
            included.add(key)
    if not frames:
        raise FileNotFoundError(f"no current forecast parts under {paths.FORECAST_PARTS}")
    store = pd.concat(frames, ignore_index=True)
    store = store.sort_values(["target_proxy", "model", "date", "ticker"], ignore_index=True)
    store = FORECASTS.validate(store)
    write_parquet_atomic(store, paths.FORECAST_STORE)
    log.info("forecast store: %d rows, %d models", len(store), store["model"].nunique())
    return store, included
