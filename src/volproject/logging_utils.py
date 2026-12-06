"""Logging setup and a stage timer."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s [%(name)s] %(message)s", force=True)


@contextmanager
def stage(name: str) -> Iterator[logging.Logger]:
    """Log the start, end and runtime of a pipeline stage."""
    log = logging.getLogger(name)
    t0 = time.perf_counter()
    log.info("start")
    try:
        yield log
    except BaseException:
        log.error("failed after %.1fs", time.perf_counter() - t0)
        raise
    log.info("done in %.1fs", time.perf_counter() - t0)
