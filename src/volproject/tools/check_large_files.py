"""Pre-commit hook: refuse files above a size limit (keeps data and model binaries out of git)."""

from __future__ import annotations

import sys
from pathlib import Path

MAX_BYTES = 1_000_000


def oversized(files: list[str], limit: int = MAX_BYTES) -> list[str]:
    """Return the files that exist and are larger than ``limit`` bytes."""
    return [f for f in files if Path(f).is_file() and Path(f).stat().st_size > limit]


def main(argv: list[str] | None = None) -> int:
    bad = oversized(sys.argv[1:] if argv is None else argv)
    for f in bad:
        sys.stderr.write(f"too large to commit (> {MAX_BYTES} bytes): {f}\n")
    return 1 if bad else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
