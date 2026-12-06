import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from volproject.targets.proxy import (
    GK_COEF,
    apply_floor,
    daily_variance,
    fit_floor,
    garman_klass,
    overnight_sq,
)

LN2 = math.log(2)


def _prices(rows, drop=None):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "prev_close"])
    df["drop_overnight"] = drop or [False] * len(df)
    return df


def test_garman_klass_three_day_toy():
    # day 1: O=100 H=110 L=95 C=105 ; day 2: O=C=H=L (no range) ; day 3: O=L=100, H=C=100e^0.02
    o = pd.Series([100.0, 50.0, 100.0])
    h = pd.Series([110.0, 50.0, 100 * math.exp(0.02)])
    lo = pd.Series([95.0, 50.0, 100.0])
    c = pd.Series([105.0, 50.0, 100 * math.exp(0.02)])
    gk = garman_klass(o, h, lo, c)
    d1 = 0.5 * math.log(110 / 95) ** 2 - (2 * LN2 - 1) * math.log(105 / 100) ** 2
    d3 = 0.5 * 0.02**2 - (2 * LN2 - 1) * 0.02**2  # = (1.5 - 2 ln 2) * 0.0004
    assert gk.tolist() == pytest.approx([d1, 0.0, d3], rel=1e-10, abs=1e-18)
    assert d3 == pytest.approx((1.5 - 2 * LN2) * 0.0004)
    assert pytest.approx(2 * LN2 - 1) == GK_COEF


def test_overnight_and_total():
    p = _prices([[101.0, 103.0, 100.0, 102.0, 100.0], [100.0, 100.0, 100.0, 100.0, np.nan]])
    assert overnight_sq(p["open"], p["prev_close"]).iloc[0] == pytest.approx(math.log(1.01) ** 2)
    v = daily_variance(p)
    gk0 = 0.5 * math.log(1.03) ** 2 - GK_COEF * math.log(102 / 101) ** 2
    assert v["var"].iloc[0] == pytest.approx(math.log(1.01) ** 2 + gk0)
    assert v["ret"].iloc[0] == pytest.approx(math.log(1.02))
    assert v["var_r2"].iloc[0] == pytest.approx(math.log(1.02) ** 2)
    assert np.isnan(v["var"].iloc[1]) and np.isnan(v["var_r2"].iloc[1]) and v["var_gk"].iloc[1] == 0.0


def test_drop_overnight_removes_gap_from_both_proxies():
    row = [110.0, 112.0, 109.0, 111.0, 100.0]
    keep, drop = daily_variance(_prices([row])), daily_variance(_prices([row], drop=[True]))
    assert drop["var_on"].iloc[0] == 0.0
    assert drop["var"].iloc[0] == pytest.approx(keep["var_gk"].iloc[0])
    assert drop["var_r2"].iloc[0] == pytest.approx(math.log(111 / 110) ** 2)
    assert keep["var"].iloc[0] > drop["var"].iloc[0]


def test_daily_variance_does_not_mutate_input():
    p = _prices([[101.0, 103.0, 100.0, 102.0, 100.0]], drop=[True])
    before = p.copy()
    daily_variance(p)
    pd.testing.assert_frame_equal(p, before)


price = st.floats(min_value=1.0, max_value=1e4, allow_nan=False)


@given(a=price, b=price, c=price, d=price, prev=price)
def test_proxies_non_negative(a, b, c, d, prev):
    hi, lo = max(a, b, c, d), min(a, b, c, d)
    v = daily_variance(_prices([[a, hi, lo, b, prev]]))
    assert v["var_gk"].iloc[0] >= -1e-15
    assert v["var"].iloc[0] >= -1e-15
    assert v["var_r2"].iloc[0] >= 0.0


@given(a=price, b=price, c=price, d=price, prev=price, k=st.floats(min_value=0.01, max_value=100))
def test_proxies_invariant_to_price_scale(a, b, c, d, prev, k):
    hi, lo = max(a, b, c, d), min(a, b, c, d)
    v1 = daily_variance(_prices([[a, hi, lo, b, prev]]))
    v2 = daily_variance(_prices([[a * k, hi * k, lo * k, b * k, prev * k]]))
    np.testing.assert_allclose(v1[["var", "var_r2"]].to_numpy(), v2[["var", "var_r2"]].to_numpy(), atol=1e-12)


def test_floor_fit_and_apply():
    x = pd.Series([0.0, np.nan, 1.0, 2.0, 3.0, 4.0, 5.0])
    assert fit_floor(x, 0.5) == 3.0  # zeros and NaN are ignored
    floored, hits = apply_floor(x, 2.5)
    assert hits == 3  # 0, 1, 2
    assert floored.dropna().min() == 2.5 and np.isnan(floored.iloc[1])
    assert x.iloc[0] == 0.0  # input untouched
    with pytest.raises(ValueError):
        fit_floor(pd.Series([0.0, np.nan]), 0.1)
    with pytest.raises(ValueError):
        apply_floor(x, 0.0)


def test_dataset_contract_and_panel_checks():
    import pandera.errors as pa_errors
    import pytest

    from tests.helpers import fixture_dataset, fixture_inputs
    from volproject.data.schemas import assert_no_session_gaps, dataset_schema
    from volproject.features import build

    cfg, ds = fixture_dataset()
    DATASET = dataset_schema(build.ALL_FEATURES)
    DATASET.validate(ds)
    with pytest.raises(pa_errors.SchemaError, match="rv_fwd"):
        DATASET.validate(ds.assign(rv_fwd=-1.0))
    _, prices, vix, floors = fixture_inputs()
    assert_no_session_gaps(prices)
    holed = prices.drop(index=prices.index[10]).reset_index(drop=True)
    with pytest.raises(ValueError, match="missing sessions"):
        build.build_dataset(holed, vix, floors, cfg.target, cfg.universe.etf)
    unsorted = prices.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="sorted"):
        build.build_dataset(unsorted, vix, floors, cfg.target, cfg.universe.etf)
