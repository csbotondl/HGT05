"""LSTM forecaster (CPU, tiny networks): windows, scaling, learning, timing, checkpoints."""

import numpy as np
import pandas as pd
import pytest

from volproject.evaluation.losses import qlike
from volproject.models.base import Forecaster
from volproject.models.lstm import LstmForecaster, Scaler, gather_windows, window_ends

FEATURES = ["a", "b"]


def simulated(n_days: int = 260, seed: int = 0) -> pd.DataFrame:
    """Two tickers; ln RV depends on the mean of ``a`` over the last 3 days (needs the sequence)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-04", periods=n_days)
    parts = []
    for ticker, level in (("A", -9.0), ("B", -8.0)):
        a, b = rng.normal(0, 1, n_days), rng.normal(0, 1, n_days)
        signal = pd.Series(a).rolling(3).mean().fillna(0.0).to_numpy()
        y = level + 1.5 * signal + rng.normal(0, 0.2, n_days)
        parts.append(
            pd.DataFrame({"date": dates, "ticker": ticker, "a": a, "b": b, "y": y, "rv_fwd": np.exp(y)})
        )
    return pd.concat(parts, ignore_index=True)


def model(**kw):
    args = {
        "seq_len": 5,
        "hidden": 16,
        "layers": 1,
        "dropout": 0.0,
        "ticker_embedding": True,
        "embedding_dim": 2,
        "lr": 0.01,
        "batch_size": 64,
        "max_epochs": 40,
        "patience": 5,
        "n_seeds": 2,
        "inner_val_sessions": 50,
        "embargo": 5,
        "seed": 7,
        "device": "cpu",
    }
    return LstmForecaster("lstm", FEATURES, **{**args, **kw})


def split(data: pd.DataFrame, cut: str = "2010-10-01"):
    train, test = data[data["date"] < cut], data[data["date"] >= cut]
    return train, test


def test_window_ends_and_scaler_by_hand():
    tickers = np.array(["A", "A", "A", "A", "B", "B", "B"])
    complete = np.array([True, True, False, True, True, True, True])
    np.testing.assert_array_equal(
        window_ends(tickers, complete, 2), [False, True, False, False, False, True, True]
    )
    x = np.array([[1.0, 10.0], [3.0, 30.0], [np.nan, 0.0]])
    scaler = Scaler.fit(x)
    np.testing.assert_allclose(scaler.mean, [2.0, 20.0])
    np.testing.assert_allclose(scaler.transform(x[:2]), [[-1.0, -1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="constant"):
        Scaler.fit(np.ones((3, 2)))
    with pytest.raises(ValueError, match="no complete"):
        Scaler.fit(np.full((2, 2), np.nan))


def test_learns_a_sequence_signal_and_reports_seeds():
    train, test = split(simulated())
    m = model().fit(train)
    assert isinstance(m, Forecaster)
    x = test.drop(columns=["y", "rv_fwd"])
    pred = m.predict(x)
    assert pred.index.equals(x.index) and (pred > 0).all()
    rv = test["rv_fwd"].to_numpy()
    naive = np.full(len(test), train["rv_fwd"].mean())
    assert qlike(rv, pred.to_numpy()).mean() < 0.5 * qlike(rv, naive).mean()
    extra = m.diagnostics["extra"]
    assert len(extra["epochs"]) == 2 and extra["smear"] > 1.0 and extra["dropped_incomplete_window"] == 2 * 4
    assert extra["n_val"] == 2 * 50 and extra["n_inner"] == 2 * (len(train) // 2 - 50 - 5 - 4)
    seeds = m.diagnostics["seed_forecasts"]
    assert list(seeds.columns) == [7, 8] and seeds.index.equals(x.index) and (seeds > 0).all().all()
    assert not np.allclose(seeds[7], seeds[8])


def test_forecast_uses_only_rows_up_to_each_origin_and_is_reproducible():
    train, test = split(simulated())
    x = test.drop(columns=["y", "rv_fwd"])
    m = model().fit(train)
    full = m.predict(x)
    head = x[x["date"] <= x["date"].min() + pd.Timedelta(days=9)]
    # equal up to float32 rounding only: batched kernels round differently for different batch
    # contents (measured 1e-7 relative), so the bitwise form of the truncation test cannot hold here
    np.testing.assert_allclose(full.loc[head.index].to_numpy(), m.predict(head).to_numpy(), rtol=1e-6)
    only_b = x[x["ticker"] == "B"]
    np.testing.assert_allclose(full.loc[only_b.index].to_numpy(), m.predict(only_b).to_numpy(), rtol=1e-6)
    np.testing.assert_allclose(full.to_numpy(), model().fit(train).predict(x).to_numpy(), rtol=1e-6)
    # the first origin's window reaches back into the training rows: changing them changes it
    tampered = train.copy()
    last = tampered["date"] == tampered["date"].max()
    tampered.loc[last, "a"] = tampered.loc[last, "a"] + 5.0
    other = model(n_seeds=1).fit(tampered).predict(x)
    first = x["date"] == x["date"].min()
    assert not np.allclose(other[first], model(n_seeds=1).fit(train).predict(x)[first])


def test_rows_without_a_realised_target_are_not_training_rows():
    train, _ = split(simulated())
    late = train["date"] >= train["date"].max() - pd.Timedelta(days=6)
    blank = train.copy()
    blank.loc[late, ["y", "rv_fwd"]] = np.nan
    extra = model(n_seeds=1).fit(blank).diagnostics["extra"]
    assert extra["n_train"] == int((~late).sum()) - 2 * 4  # realised rows minus the window warm-up
    assert extra["n_train"] == extra["n_inner"] + extra["n_val"] + 2 * 5  # the embargo rows return


def test_gather_windows_by_hand():
    import torch

    x = torch.arange(10, dtype=torch.float32)[:, None] * torch.tensor([1.0, 100.0])  # row i -> (i, 100 i)
    got = gather_windows(x, torch.tensor([2, 9]), 3)
    assert got.shape == (2, 3, 2)
    np.testing.assert_array_equal(got[:, :, 0].numpy(), [[0, 1, 2], [7, 8, 9]])  # oldest first, ends at e
    np.testing.assert_array_equal(got[:, :, 1].numpy(), [[0, 100, 200], [700, 800, 900]])


def test_panel_windows_stay_inside_one_ticker_and_end_at_the_origin():
    data = simulated(n_days=12)
    data["a"] = np.arange(len(data), dtype=float)  # the feature is the row position
    m = model(seq_len=3)
    m._tickers = ["A", "B"]
    scaler = Scaler(np.zeros(2), np.ones(2))
    panel = m._panel(data, scaler)
    np.testing.assert_array_equal(
        panel.ends, [*range(2, 12), *range(14, 24)]
    )  # no window ends in B's first 2 rows
    import torch

    windows = gather_windows(panel.x, torch.from_numpy(panel.ends), 3)[:, :, 0].numpy()
    np.testing.assert_array_equal(windows[:, -1], panel.ends)  # last step is the origin's own row
    np.testing.assert_array_equal(windows[:, 0], panel.ends - 2)
    assert windows[10].min() >= 12  # first window of ticker B contains no row of ticker A


def test_a_signal_in_the_current_row_is_learned():
    """y depends on a_t only: a window shifted by one day could not fit it."""
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2010-01-04", periods=260)
    a = rng.normal(0, 1, 260)
    y = -9.0 + 1.5 * a + rng.normal(0, 0.1, 260)
    data = pd.DataFrame({"date": dates, "ticker": "A", "a": a, "b": rng.normal(0, 1, 260), "y": y})
    data["rv_fwd"] = np.exp(y)
    train, test = split(data)
    m = model(n_seeds=1, ticker_embedding=False, max_epochs=60, patience=10).fit(train)
    pred = np.log(m.predict(test.drop(columns=["y", "rv_fwd"])).to_numpy())
    assert np.corrcoef(pred, test["y"].to_numpy())[0, 1] > 0.9


def test_diverged_training_raises(monkeypatch):
    train, _ = split(simulated())
    m = model(n_seeds=1)
    monkeypatch.setattr(m, "_predict_panel", lambda net, panel: np.full(len(panel.ends), np.nan))
    with pytest.raises(ValueError, match="not finite"):
        m.fit(train)


def test_checkpoints_resume_and_failures(monkeypatch):
    train, test = split(simulated())
    x = test.drop(columns=["y", "rv_fwd"])
    cache: dict = {}
    first = model(checkpoints=cache).fit(train).predict(x)
    assert len(cache) == 2
    resumed = model(checkpoints=cache)
    monkeypatch.setattr(resumed, "_fit_seed", lambda *a, **k: pytest.fail("retrained a finished seed"))
    np.testing.assert_allclose(resumed.fit(train).predict(x).to_numpy(), first.to_numpy(), rtol=1e-6)
    assert len(model(checkpoints=cache, hidden=8).fit(train).checkpoints) == 4  # another config, new keys
    with pytest.raises(ValueError, match="before fit"):
        model().predict(x)
    with pytest.raises(ValueError, match="after the refit date"):
        resumed.predict(train.drop(columns=["y", "rv_fwd"]).tail(4))
    with pytest.raises(ValueError, match="not seen in training"):
        resumed.predict(x.assign(ticker="C"))
    gap = x.copy()
    gap.loc[gap.index[3], "a"] = np.nan
    with pytest.raises(ValueError, match="no complete window"):
        resumed.predict(gap)
    epochs, score = model(n_seeds=1).validation_score(train)
    assert 1 <= epochs <= 40 and score > 0
