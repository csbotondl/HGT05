"""Golden files: the key out-of-sample tables, snapshotted after the single evaluation run.

The first test always runs and fails if a tracked result table drifts from its snapshot. The
second recomputes the tables from the forecast store when it is present on this machine (the store
is not committed) and fails if the evaluation code no longer reproduces them.
"""

from pathlib import Path

import pandas as pd
import pytest

from volproject import paths
from volproject.config import load_config
from volproject.evaluation import tables
from volproject.evaluation.summary import loss_table

GOLDEN = Path(__file__).parent / "golden"
DM_KEYS = ["target_proxy", "loss", "model", "other", "lag"]
REGIME_KEYS = ["target_proxy", "loss", "model", "other", "group"]


def _same(left: pd.DataFrame, right: pd.DataFrame, keys: list[str]) -> None:
    a, b = (f.sort_values(keys).reset_index(drop=True) for f in (left, right))
    pd.testing.assert_frame_equal(a, b[a.columns], rtol=1e-5, check_dtype=False)


def _rows(table: pd.DataFrame, golden: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return table.merge(golden[keys], on=keys, how="inner", validate="one_to_one")


def test_tracked_tables_match_the_snapshots():
    T = paths.ROOT / "reports" / "tables"
    _same(
        pd.read_csv(GOLDEN / "oos_losses.csv"), pd.read_csv(T / "oos_losses.csv"), ["target_proxy", "model"]
    )
    dm = pd.read_csv(GOLDEN / "oos_dm_primary.csv")
    _same(dm, _rows(pd.read_csv(T / "oos_dm_panel.csv"), dm, DM_KEYS), DM_KEYS)
    regime = pd.read_csv(GOLDEN / "oos_regime_primary.csv")
    _same(regime, _rows(pd.read_csv(T / "oos_regime_dm.csv"), regime, REGIME_KEYS), REGIME_KEYS)


def test_evaluation_code_reproduces_the_snapshots_from_the_store():
    store_path = paths.ROOT / "data" / "forecasts" / "forecasts.parquet"
    if not store_path.exists():
        pytest.skip("forecast store not present on this machine")
    cfg = load_config()
    store = pd.read_parquet(store_path)
    oos = store.loc[store["date"] >= pd.Timestamp(cfg.sample.oos_start)]
    if oos.empty:
        pytest.skip("the forecast store has no out-of-sample forecasts")
    _same(
        pd.read_csv(GOLDEN / "oos_losses.csv"),
        loss_table(oos, cfg.evaluation.naive),
        ["target_proxy", "model"],
    )
    dm = pd.read_csv(GOLDEN / "oos_dm_primary.csv")
    pairs = sorted({(a, b) for a, b in zip(dm["model"], dm["other"], strict=True)})
    primary = oos.loc[oos["target_proxy"] == cfg.evaluation.primary_proxy]
    fresh = tables.dm_panel_table(primary, pairs, cfg.evaluation.dm_lags, cfg.target.horizon)
    _same(dm, _rows(fresh, dm, DM_KEYS), DM_KEYS)
