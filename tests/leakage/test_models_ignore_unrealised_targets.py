"""Leakage rules 2 and 4 for every registered model, end to end.

Test 1 changes, in the full dataset, every target that is not realised at the refit date, then
builds the training view from the changed data. The view must be identical to the one built from
the original data (the engine hides those targets), and therefore so must the forecasts. The
models themselves trust the view: they train on every row with a target. So this test checks the
engine's masking as the models receive it; it does not show that a model would ignore a future
target handed to it directly.

Test 2 checks that the forecast for an origin does not depend on later rows of the forecast block.
"""

import numpy as np
import pandas as pd

from tests.helpers import fixture_dataset
from volproject.models.registry import benchmark_specs, lgbm_specs
from volproject.walkforward import splits

LGBM_PARAMS = {
    "num_leaves": 15.0,
    "learning_rate": 0.1,
    "min_data_in_leaf": 20.0,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "lambda_l2": 0.001,
}


def all_specs(cache):
    return [*benchmark_specs(CFG, cache), *lgbm_specs(CFG, {"log": LGBM_PARAMS, "gamma": LGBM_PARAMS})]


CFG, DS = fixture_dataset()
CAL = pd.DatetimeIndex(np.sort(DS["date"].unique()))
H = CFG.target.horizon


def test_forecasts_do_not_depend_on_targets_unavailable_at_the_refit_date():
    block = splits.make_blocks(
        CAL, pd.Timestamp(CFG.sample.val_start), pd.Timestamp(CFG.sample.val_end), "monthly"
    )[1]
    x = DS.loc[(DS["date"] >= block.first_origin) & (DS["date"] <= block.last_origin)].drop(
        columns=list(splits.TARGET_COLUMNS)
    )
    # future targets changed in the full data: the training view must hide every one of them
    tampered = DS.copy()
    late = splits.positions(CAL, tampered["date"]) + H > splits.position(CAL, block.fit_end)
    tampered.loc[late, "rv_fwd"] = tampered.loc[late, "rv_fwd"] * 7.0
    tampered.loc[late, "y"] = tampered.loc[late, "y"] + np.log(7.0)
    assert late.sum() > 0
    cache: dict[str, dict[str, float]] = {}
    for spec in all_specs(cache):
        clean = splits.training_view(DS, CAL, block.fit_end, H, spec.rolling_window)
        dirty = splits.training_view(tampered, CAL, block.fit_end, H, spec.rolling_window)
        pd.testing.assert_frame_equal(clean, dirty)
        a = spec.build().fit(clean).predict(x)
        b = spec.build().fit(dirty).predict(x)
        np.testing.assert_array_equal(a.to_numpy(), b.to_numpy(), err_msg=spec.name)


def test_forecast_at_an_origin_does_not_depend_on_later_block_rows():
    block = splits.make_blocks(
        CAL, pd.Timestamp(CFG.sample.val_start), pd.Timestamp(CFG.sample.val_end), "monthly"
    )[1]
    x = DS.loc[(DS["date"] >= block.first_origin) & (DS["date"] <= block.last_origin)].drop(
        columns=list(splits.TARGET_COLUMNS)
    )
    cut = x.loc[x["date"] <= CAL[splits.position(CAL, block.first_origin) + 7]]
    for spec in all_specs({}):
        model = spec.build().fit(splits.training_view(DS, CAL, block.fit_end, H, spec.rolling_window))
        full = model.predict(x)
        np.testing.assert_array_equal(
            full.loc[cut.index].to_numpy(), model.predict(cut).to_numpy(), err_msg=spec.name
        )
