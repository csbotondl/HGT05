"""Atomic file writes and small I/O helpers (the I/O shell; the math modules never import this)."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd


def _tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.part")


def write_parquet_atomic(df: pd.DataFrame, path: Path, *, index: bool = False) -> Path:
    """Write ``df`` to ``path`` through a temporary file and an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        df.to_parquet(tmp, index=index)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def write_text_atomic(text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        tmp.write_text(text)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def write_bytes_atomic(data: bytes, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def write_json_atomic(obj: Any, path: Path) -> Path:
    return write_text_atomic(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", path)


def write_csv_atomic(
    df: pd.DataFrame, path: Path, *, index: bool = False, float_format: str | None = None
) -> Path:
    return write_text_atomic(df.to_csv(index=index, float_format=float_format), path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_up_to_date(outputs: list[Path], inputs: list[Path]) -> bool:
    """True if every output exists and is newer than every input (missing inputs raise)."""
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"stage input missing: {p}")
    if not outputs or not all(p.exists() for p in outputs):
        return False
    newest_in = max(p.stat().st_mtime for p in inputs) if inputs else 0.0
    return min(p.stat().st_mtime for p in outputs) >= newest_in
