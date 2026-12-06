"""Leakage rules 2-4: target availability, embargo, and train-only fitting, enforced by the engine."""

import numpy as np
import pandas as pd
import pytest

from tests.helpers import RecordingModel, fixture_dataset
from volproject.walkforward import splits
from volproject.walkforward.engine import STORE_COLUMNS, forecast_block, walk_forward

CFG, DS = fixture_dataset()
CAL = pd.DatetimeIndex(np.sort(DS["date"].unique()))
H = CFG.target.horizon
START, END = pd.Timestamp(CFG.sample.val_start), pd.Timestamp(CFG.sample.val_end)


def _pos(d):
    return splits.positions(CAL, pd.Series(d))


def test_blocks_cover_range_once_and_fit_before_first_origin():
    blocks = splits.make_blocks(CAL, START, END, "monthly")
    assert [b.refit_id for b in blocks] == ["2013-01", "2013-02", "2013-03", "2013-04", "2013-05", "2013-06"]
    origins = CAL[(CAL >= START) & (CAL <= END)]
    covered = np.concatenate([CAL[(b.first_origin <= CAL) & (b.last_origin >= CAL)] for b in blocks])
    np.testing.assert_array_equal(covered, origins)
    for b in blocks:
        assert splits.position(CAL, b.fit_end) == splits.position(CAL, b.first_origin) - 1
    annual = splits.make_blocks(CAL, START, END, "annual")
    assert len(annual) == 1 and annual[0].refit_id == "2013"
    with pytest.raises(ValueError):
        splits.make_blocks(CAL, CAL[0], CAL[10], "monthly")
    with pytest.raises(ValueError):
        splits.make_blocks(CAL, pd.Timestamp("2030-01-01"), pd.Timestamp("2030-02-01"), "monthly")
    with pytest.raises(ValueError):
        splits.position(CAL, pd.Timestamp("2013-01-05"))  # a Saturday


def test_rule2_training_targets_are_realised_by_the_refit_date():
    for block in splits.make_blocks(CAL, START, END, "monthly"):
        view = splits.training_view(DS, CAL, block.fit_end, H)
        t_pos = splits.position(CAL, block.fit_end)
        assert view["date"].max() == block.fit_end  # features up to T are visible
        has_y = view["y"].notna().to_numpy()
        pos = _pos(view["date"])
        assert (pos[has_y] + H <= t_pos).all()  # t + 5 <= T
        boundary = view[pos == t_pos - H]
        assert boundary["y"].notna().all() and boundary["rv_fwd"].notna().all()  # the rule is tight
        assert view.loc[pos > t_pos - H, ["y", "rv_fwd"]].isna().all().all()
    # the realised target of the last allowed row ends exactly at T
    row = DS[(DS["ticker"] == "SPY")].reset_index(drop=True)
    t_pos = 300
    last = t_pos - H
    np.testing.assert_allclose(row.loc[last, "rv_fwd"], row["var_d"].to_numpy()[last + 1 : t_pos + 1].mean())


def test_training_view_does_not_mutate_and_rolling_window_limits_rows():
    before = DS.copy()
    block = splits.make_blocks(CAL, START, END, "monthly")[2]
    view = splits.training_view(DS, CAL, block.fit_end, H, rolling_window=100)
    pd.testing.assert_frame_equal(DS, before)
    assert view["date"].nunique() == 100 and view["date"].max() == block.fit_end


def test_rule3_embargo_between_inner_train_and_validation():
    block = splits.make_blocks(CAL, START, END, "annual")[0]
    view = splits.training_view(DS, CAL, pd.Timestamp("2013-06-28"), H)
    val_start = pd.Timestamp("2013-04-01")
    for embargo in (5, 8):
        inner, val = splits.inner_split(view, CAL, val_start, embargo)
        gap = _pos(val["date"]).min() - _pos(inner["date"]).max() - 1
        assert gap == embargo  # exactly `embargo` sessions strictly in between
        # no training target window (t+1..t+h) reaches a validation target window
        assert _pos(inner["date"]).max() + H < _pos(val["date"]).min() + 1
        assert inner["y"].notna().all() and val["y"].notna().all()
    with pytest.raises(ValueError):
        splits.inner_split(view, CAL, pd.Timestamp("2012-01-04"), 5)
    assert block.first_origin == START


def test_rule4_fit_sees_no_row_after_fit_end_and_predict_sees_no_target():
    model = RecordingModel()
    blocks = splits.make_blocks(CAL, START, END, "monthly")
    results = walk_forward(lambda: model, DS, CAL, blocks, H, "gk")
    assert len(model.fits) == len(blocks) == len(results)
    for block, train, x, (fc, rec) in zip(blocks, model.fits, model.predicts, results, strict=True):
        assert train["date"].max() <= block.fit_end < block.first_origin
        assert train.loc[train["y"].notna(), "date"].max() == rec.max_target_origin
        assert splits.position(CAL, rec.max_target_origin) + H <= splits.position(CAL, rec.fit_end)
        assert rec.max_date == block.fit_end and rec.n_rows == len(train)
        assert "y" not in x.columns and "rv_fwd" not in x.columns
        assert x["date"].min() == block.first_origin and x["date"].max() == block.last_origin
        assert list(fc.columns) == STORE_COLUMNS and (fc["refit_id"] == block.refit_id).all()
    store = pd.concat([fc for fc, _ in results])
    assert not store.duplicated(["date", "ticker"]).any()
    n_origins = ((CAL >= START) & (CAL <= END)).sum()
    assert len(store) == 3 * n_origins
    merged = store.merge(DS[["date", "ticker", "rv_fwd", "log_rv_m"]], on=["date", "ticker"])
    np.testing.assert_array_equal(merged["realized_var"].to_numpy(), merged["rv_fwd"].to_numpy())
    np.testing.assert_allclose(merged["forecast_var"], np.exp(merged["log_rv_m"]))


def test_engine_rejects_bad_forecasts_and_supports_resume():
    block = splits.make_blocks(CAL, START, END, "monthly")[0]

    class Bad(RecordingModel):
        def __init__(self, value):
            super().__init__("bad")
            self.value = value

        def predict(self, X):
            return pd.Series(self.value, index=X.index)

    for value in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="non-finite or non-positive"):
            forecast_block(Bad(value), DS, CAL, block, H, "gk")

    class Misaligned(RecordingModel):
        def predict(self, X):
            return pd.Series(1.0, index=range(len(X)))

    with pytest.raises(ValueError, match="indexed like X"):
        forecast_block(Misaligned(), DS, CAL, block, H, "gk")
    early = splits.Block("x", CAL[3], CAL[4], CAL[6])
    with pytest.raises(ValueError, match="no realised training targets"):
        forecast_block(RecordingModel(), DS, CAL, early, H, "gk")
    blocks = splits.make_blocks(CAL, START, END, "monthly")
    seen = []
    out = walk_forward(
        RecordingModel,
        DS,
        CAL,
        blocks,
        H,
        "gk",
        done=lambda b: b.refit_id != "2013-03",
        on_block=lambda b, fc, rec: seen.append(b.refit_id),
    )
    assert seen == ["2013-03"] and len(out) == 1
