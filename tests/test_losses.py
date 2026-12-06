"""Loss functions: hand-computed cases and invariants."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from volproject.evaluation import losses

POS = st.floats(min_value=1e-8, max_value=1e2, allow_nan=False, allow_infinity=False)


def test_qlike_hand_case_and_zero_iff_equal():
    rv, h = np.array([2.0, 1.0, 3.0]), np.array([1.0, 1.0, 6.0])
    expected = np.array([2 - np.log(2) - 1, 0.0, 0.5 - np.log(0.5) - 1])
    np.testing.assert_allclose(losses.qlike(rv, h), expected)
    assert losses.qlike(rv, rv).max() == 0.0
    assert (losses.qlike(rv, h)[[0, 2]] > 0).all()


@given(rv=POS, h=POS, c=st.floats(min_value=1e-3, max_value=1e3))
def test_qlike_nonnegative_and_scale_invariant(rv, h, c):
    a, b = np.array([rv]), np.array([h])
    base = losses.qlike(a, b)[0]
    assert base >= 0
    np.testing.assert_allclose(losses.qlike(c * a, c * b)[0], base, rtol=1e-9, atol=1e-10)


def test_mse_and_mse_log_hand_cases():
    rv, h = np.array([4.0, 1.0]), np.array([1.0, np.e])
    np.testing.assert_allclose(losses.mse(rv, h), [9.0, (1 - np.e) ** 2])
    np.testing.assert_allclose(losses.mse_log(rv, h), [np.log(4.0) ** 2, 1.0])
    assert set(losses.LOSSES) == {"qlike", "mse", "mse_log"}


@pytest.mark.parametrize(
    ("rv", "h"),
    [
        (np.array([1.0, 2.0]), np.array([1.0])),
        (np.array([1.0, np.nan]), np.array([1.0, 1.0])),
        (np.array([1.0, 0.0]), np.array([1.0, 1.0])),
        (np.array([1.0, 1.0]), np.array([1.0, -1.0])),
    ],
)
def test_losses_reject_bad_inputs(rv, h):
    for fn in losses.LOSSES.values():
        with pytest.raises(ValueError):
            fn(rv, h)


def test_r2_vs_benchmark():
    assert losses.r2_vs_benchmark(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(0.5)
    assert losses.r2_vs_benchmark(np.array([3.0]), np.array([2.0])) == pytest.approx(-0.5)
    with pytest.raises(ValueError):
        losses.r2_vs_benchmark(np.array([1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        losses.r2_vs_benchmark(np.array([1.0]), np.array([0.0]))
