import datetime as dt

import numpy as np
import pandas as pd
import pytest

from volproject import paths, smoke
from volproject.data import calendar, clean, download, io, quality, schemas


@pytest.fixture(scope="module")
def fx():
    raw, cboe = smoke.load_fixture()
    cfg = smoke.smoke_config()
    sessions = calendar.nyse_sessions(cfg.sample.start, raw["date"].max().date())
    events = clean.load_events(paths.CORPORATE_EVENTS)
    return cfg, raw, cboe, sessions, events, clean.build_prices(raw, sessions, events)


def test_nyse_sessions_known_facts():
    s = calendar.nyse_sessions(dt.date(2012, 1, 1), dt.date(2013, 12, 31))
    assert len(s) == 502  # 250 sessions in 2012 (Sandy closed 2 days) + 252 in 2013
    dates = set(s["date"].dt.date)
    assert dt.date(2012, 10, 29) not in dates and dt.date(2012, 10, 30) not in dates  # hurricane Sandy
    half = set(s.loc[s["half_day"], "date"].dt.date)
    assert (
        dt.date(2013, 11, 29) in half and dt.date(2013, 12, 24) in half
    )  # day after Thanksgiving, Christmas Eve
    with pytest.raises(ValueError):
        calendar.nyse_sessions(dt.date(2012, 1, 1), dt.date(2012, 1, 1))


def test_adjust_prices_formula():
    raw = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02"]),
            "ticker": ["X"],
            "open": [10.0],
            "high": [12.0],
            "low": [9.0],
            "close": [11.0],
            "adj_close": [5.5],
            "volume": [100],
        }
    )
    out = clean.adjust_prices(raw)
    assert out.loc[0, ["open", "high", "low", "close"]].tolist() == [
        5.0,
        6.0,
        4.5,
        5.5,
    ]  # factor 5.5/11 = 0.5
    assert out.loc[0, "close_unadj"] == 11.0 and out.loc[0, "dollar_volume"] == 1100.0


def test_build_prices_contract(fx):
    _, raw, _, sessions, _, prices = fx
    assert len(prices) == len(raw)
    schemas.assert_sorted_panel(prices)
    first = prices.groupby("ticker").head(1)
    assert first["prev_close"].isna().all() and prices["prev_close"].isna().sum() == 3
    aapl = prices[prices["ticker"] == "AAPL"].reset_index(drop=True)
    assert aapl.loc[5, "prev_close"] == aapl.loc[4, "close"]
    assert prices["half_day"].sum() == 3 * sessions["half_day"].sum()
    assert not prices["drop_overnight"].any()  # no spin-off among fixture tickers in 2012-2013


def test_build_prices_rejects_missing_and_extra_sessions(fx):
    _, raw, _, sessions, events, _ = fx
    with pytest.raises(ValueError, match="missing sessions"):
        clean.build_prices(raw.drop(index=10), sessions, events)
    extra = raw.iloc[[0]].assign(date=pd.Timestamp("2012-01-07"))  # a Saturday
    with pytest.raises(ValueError, match="non-session"):
        clean.build_prices(pd.concat([raw, extra]), sessions, events)


def test_drop_overnight_flag_from_events(fx):
    _, raw, _, sessions, _, _ = fx
    ev = pd.DataFrame(
        {
            "ticker": ["JPM"],
            "date": [pd.Timestamp("2012-03-01")],
            "type": ["spinoff"],
            "treatment": ["drop_overnight"],
            "note": ["x"],
            "yahoo_split": [1.05],
        }
    )
    p = clean.build_prices(raw, sessions, ev)
    hit = p[p["drop_overnight"]]
    assert (
        len(hit) == 1 and hit.iloc[0]["ticker"] == "JPM" and hit.iloc[0]["date"] == pd.Timestamp("2012-03-01")
    )


def test_unmatched_drop_event_fails_loudly(fx):
    _, raw, _, sessions, _, _ = fx
    ev = pd.DataFrame(
        {
            "ticker": ["JPM"],
            "date": [pd.Timestamp("2012-03-03")],
            "type": ["spinoff"],  # a Saturday
            "treatment": ["drop_overnight"],
            "note": ["typo"],
            "yahoo_split": [1.05],
        }
    )
    with pytest.raises(ValueError, match="does not match"):
        clean.build_prices(raw, sessions, ev)
    other = ev.assign(ticker="ZZZ")  # a ticker outside the panel is fine
    assert not clean.build_prices(raw, sessions, other)["drop_overnight"].any()


def test_intraday_reversal_flag(fx):
    cfg, _, _, _, events, prices = fx
    p = prices.copy()
    i = p.index[(p["ticker"] == "JPM") & (p["date"] == pd.Timestamp("2013-04-10"))][0]
    p.loc[i, "open"] = p.loc[i, "low"] = (
        p.loc[i, "prev_close"] * 0.9
    )  # bad open print 10% below, close unchanged
    fm = quality.flagged_moves(p, events, "SPY", cfg.data)
    row = fm[(fm["ticker"] == "JPM") & (fm["date"] == pd.Timestamp("2013-04-10"))].iloc[0]
    assert (
        row["overnight_gap"]
        and row["reverses_intraday"]
        and row["open_at_extreme"]
        and not row["extreme_return"]
    )


def test_sorted_panel_check():
    df = pd.DataFrame(
        {"ticker": ["A", "A", "B"], "date": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-02"])}
    )
    schemas.assert_sorted_panel(df)
    with pytest.raises(ValueError):
        schemas.assert_sorted_panel(df.iloc[[1, 0, 2]])
    with pytest.raises(ValueError):
        schemas.assert_sorted_panel(df.iloc[[2, 0, 1]])


def test_build_vix_drops_non_sessions_and_limits_fill(fx):
    _, _, cboe, sessions, _, _ = fx
    holiday = pd.DataFrame(
        {"date": [pd.Timestamp("2012-07-04")], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0]}
    )
    vix, counts = clean.build_vix(pd.concat([cboe, holiday]), sessions, 1)
    assert counts == {"dropped_non_session": 1, "filled": 0} and len(vix) == len(sessions)
    one_gap = cboe[cboe["date"] != pd.Timestamp("2012-06-12")]
    vix, counts = clean.build_vix(one_gap, sessions, 1)
    row = vix[vix["date"] == pd.Timestamp("2012-06-12")].iloc[0]
    prev = cboe.loc[cboe["date"] == pd.Timestamp("2012-06-11"), "close"].iloc[0]
    assert counts["filled"] == 1 and row["vix_filled"] and row["vix"] == prev  # filled from the past only
    two_gap = one_gap[one_gap["date"] != pd.Timestamp("2012-06-13")]
    with pytest.raises(ValueError, match="VIX missing"):
        clean.build_vix(two_gap, sessions, 1)
    with pytest.raises(ValueError, match="VIX missing"):
        clean.build_vix(one_gap, sessions, 0)
    with pytest.raises(ValueError, match="duplicate"):
        clean.build_vix(pd.concat([cboe, cboe.iloc[[0]]]), sessions, 1)


def test_events_file_is_valid(tmp_path):
    ev = clean.load_events(paths.CORPORATE_EVENTS)
    assert (ev["treatment"] == "drop_overnight").sum() == (ev["type"] == "spinoff").sum() == 8
    bad = tmp_path / "e.yaml"
    bad.write_text("events:\n  - {ticker: A, date: 2020-01-02, type: merger, treatment: none, note: x}\n")
    with pytest.raises(ValueError):
        clean.load_events(bad)
    bad.write_text(
        "events:\n" + "  - {ticker: A, date: 2020-01-02, type: news, treatment: none, note: x}\n" * 2
    )
    with pytest.raises(ValueError, match="duplicate"):
        clean.load_events(bad)


def test_ohlc_and_calendar_checks_catch_planted_errors(fx):
    _, raw, _, sessions, _, _ = fx
    bad = raw.copy()
    bad.loc[0, "high"] = bad.loc[0, "low"] * 0.5  # high < low, and open/close now outside the range
    bad.loc[1, "volume"] = 0
    bad.loc[2, ["open", "high", "low", "close"]] = 7.0
    t = bad.loc[0, "ticker"]
    res = quality.ohlc_check(bad).set_index("ticker").loc[t]
    assert (
        res["high_lt_low"] == 1
        and res["zero_volume"] == 1
        and res["zero_range"] == 1
        and res["close_outside_range"] >= 1
    )
    assert quality.ohlc_check(raw).drop(columns="ticker").to_numpy().sum() == 0
    cal = (
        quality.calendar_check(pd.concat([raw.drop(index=5), raw.iloc[[7]]]), sessions)
        .set_index("ticker")
        .loc[t]
    )
    assert cal["missing_sessions"] == 1 and cal["duplicate_dates"] == 1


def test_stale_runs_and_robust_z():
    raw = pd.DataFrame(
        {"ticker": "A", "date": pd.date_range("2020-01-01", periods=6), "close": [1.0, 2, 2, 2, 3, 3]}
    )
    runs = quality.stale_close_runs(raw)
    assert runs.to_dict("records") == [{"ticker": "A", "start": dt.date(2020, 1, 2), "length": 3}]
    z = quality.robust_z(pd.Series([-1.0, 0.0, 1.0, 10.0, 0.0]))
    assert z.iloc[3] == pytest.approx(10 / 1.4826)  # median 0, MAD 1
    with pytest.raises(ValueError):
        quality.robust_z(pd.Series([1.0, 1.0, 1.0]))


def test_flagged_moves_classification(fx):
    cfg, _, _, _, events, prices = fx
    p = prices.copy()
    i = p.index[(p["ticker"] == "AAPL") & (p["date"] == pd.Timestamp("2013-03-05"))][0]
    p.loc[i, ["open", "high", "low", "close"]] *= 1.25  # one-day spike: +22% then back
    p.loc[i + 1, "prev_close"] = p.loc[i, "close"]
    fm = quality.flagged_moves(p, events, "SPY", cfg.data)
    row = fm[(fm["ticker"] == "AAPL") & (fm["date"] == pd.Timestamp("2013-03-05"))].iloc[0]
    assert row["extreme_return"] and row["overnight_gap"] and row["reverses_next_day"]
    assert row["classification"] == "unexplained"
    ev = pd.concat(
        [
            events,
            pd.DataFrame(
                {
                    "ticker": ["AAPL"],
                    "date": [pd.Timestamp("2013-03-05")],
                    "type": ["news"],
                    "treatment": ["none"],
                    "note": ["planted"],
                    "yahoo_split": [np.nan],
                }
            ),
        ]
    )
    fm2 = quality.flagged_moves(p, ev, "SPY", cfg.data)
    row2 = fm2[(fm2["ticker"] == "AAPL") & (fm2["date"] == pd.Timestamp("2013-03-05"))].iloc[0]
    assert row2["classification"] == "corporate_event" and row2["event_note"] == "planted"
    assert not quality.flagged_moves(prices, events, "SPY", cfg.data)["extreme_return"].any()


def test_split_check_matches_and_mismatches(fx):
    _, _, _, _, _, prices = fx
    actions = pd.DataFrame(
        {
            "date": pd.to_datetime(["2012-08-13", "2013-05-01"]),
            "ticker": ["AAPL", "JPM"],
            "dividends": 0.0,
            "stock_splits": [2.0, 3.0],
        }
    )
    ev = pd.DataFrame(
        {
            "ticker": ["AAPL", "SPY"],
            "date": pd.to_datetime(["2012-08-13", "2012-09-04"]),
            "type": ["split", "split"],
            "treatment": "none",
            "note": "x",
            "yahoo_split": [2.0, 2.0],
        }
    )
    sc = quality.split_check(actions, ev, prices, pd.Timestamp("2012-01-01")).set_index("ticker")
    assert sc.loc["AAPL", "in_events"] and sc.loc["AAPL", "ratio_matches"]
    assert not sc.loc["JPM", "in_events"]  # in Yahoo, missing from the events file
    assert not sc.loc["SPY", "in_yahoo"]  # in the events file, not in Yahoo


def test_return_correlation_and_vix_check(fx):
    _, raw, cboe, sessions, _, _ = fx
    spy = raw[raw["ticker"] == "SPY"].set_index("date")["adj_close"]
    corr, n = quality.return_correlation(spy, spy * 3.0)
    assert corr == pytest.approx(1.0) and n == len(spy) - 1
    yahoo = cboe.set_index("date")["close"].copy()
    yahoo.iloc[10] += 0.5
    summary, diffs = quality.vix_check(cboe, yahoo, sessions, 0.011)
    assert (
        summary["close_differs"] == 1 and len(diffs) == 1 and diffs["abs_diff"].iloc[0] == pytest.approx(0.5)
    )
    assert summary["sessions_missing_in_cboe"] == 0 and summary["sessions_compared"] == len(sessions)


def test_snapshot_diff_detects_rescaling_but_not_return_change(fx):
    _, raw, _, _, _, _ = fx
    new = raw.copy()
    new.loc[new["ticker"] == "JPM", "adj_close"] *= 0.99  # a new dividend rescales the whole history
    new.loc[3, "volume"] += 1
    d = quality.snapshot_diff(raw, new).set_index("ticker")
    assert d.loc["JPM", "max_adj_close_rel_change"] == pytest.approx(0.01)
    assert d.loc["JPM", "max_adj_return_abs_change"] < 1e-12  # returns are unchanged by a rescaling
    assert d["max_close_rel_change"].max() == 0 and d["volume_rows_changed"].sum() == 1


def test_spinoff_effect_hand_case():
    n = 12
    p = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n),
            "ticker": "A",
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.0,
            "prev_close": 100.0,
            "drop_overnight": False,
        }
    )
    p.loc[6, ["open", "high", "low", "close"]] = [110.0, 111.1, 108.9, 110.0]
    p.loc[7:, ["open", "high", "low", "close", "prev_close"]] *= 1.1
    p.loc[7, "prev_close"] = 110.0
    p.loc[6, "drop_overnight"] = True
    p.loc[1, "high"] = (
        130.0  # a huge range on day 1: only the target of origin 0 contains both day 1 and no event
    )
    p.loc[10, "high"] = 1.1 * 130.0  # and one after the event window
    eff = quality.spinoff_effect(p, 5).iloc[0]
    gk = 0.5 * np.log(101 / 99) ** 2
    big = 0.5 * np.log(130 / 99) ** 2
    assert eff["var_after"] == pytest.approx(gk)
    assert eff["var_before"] == pytest.approx(np.log(1.1) ** 2 + gk)
    assert eff["r2_before"] == pytest.approx(np.log(1.1) ** 2) and eff["r2_after"] == pytest.approx(
        0.0, abs=1e-20
    )
    # Origins 1..5 have targets containing day 6. A window shifted by one origin either
    # way picks up the big day 1 or day 10 and gives a different maximum.
    assert eff["max_target_ratio"] == pytest.approx((np.log(1.1) ** 2 + 5 * gk) / (5 * gk))
    v = quality.daily_variance(p.assign(drop_overnight=False))["var"].to_numpy()
    by_hand = max(
        (v[t + 1 : t + 6].mean()) / ((v[t + 1 : t + 6].sum() - np.log(1.1) ** 2) / 5) for t in range(1, 6)
    )
    assert eff["max_target_ratio"] == pytest.approx(by_hand)
    assert big > 100 * gk


def test_survivorship_summary():
    p = pd.DataFrame(
        {
            "ticker": ["E"] * 253 + ["S"] * 253,
            "close": np.r_[np.linspace(100, 110, 253), np.linspace(100, 121, 253)],
        }
    )
    s = quality.survivorship_summary(p, "E").set_index("ticker")
    assert s.loc["E", "annualised_return"] == pytest.approx(0.10)  # 253 prices = 252 returns = one year
    assert s.loc["S", "excess_over_etf"] > 0 and s.loc["E", "excess_over_etf"] == 0


def test_io_atomic_and_up_to_date(tmp_path):
    df = pd.DataFrame({"a": [1, 2]})
    out = io.write_parquet_atomic(df, tmp_path / "d" / "x.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(out), df)
    io.write_json_atomic({"b": 1}, tmp_path / "x.json")
    io.write_csv_atomic(df, tmp_path / "x.csv")
    io.write_bytes_atomic(b"abc", tmp_path / "x.bin")
    assert (
        io.sha256_file(tmp_path / "x.bin")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    assert not list(tmp_path.glob("**/*.part"))
    assert io.is_up_to_date([tmp_path / "x.csv"], [out])
    assert not io.is_up_to_date([tmp_path / "missing"], [out])
    with pytest.raises(FileNotFoundError):
        io.is_up_to_date([out], [tmp_path / "missing"])


def test_download_snapshot_is_immutable_and_resumable(tmp_path, monkeypatch):
    cfg = smoke.smoke_config()
    raw, cboe = smoke.load_fixture()
    calls = {"prices": 0}

    def fake_prices(ticker, start, end):
        calls["prices"] += 1
        return raw[raw["ticker"] == ticker].drop(columns="ticker").reset_index(drop=True)

    csv = (
        cboe.assign(DATE=cboe["date"].dt.strftime("%m/%d/%Y"))
        .drop(columns="date")
        .rename(columns=str.upper)[["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]]
    )
    monkeypatch.setattr(download, "_fetch_prices", fake_prices)
    monkeypatch.setattr(
        download,
        "_fetch_actions",
        lambda t: pd.DataFrame({"date": pd.to_datetime(["2012-02-09"]), "dividends": [0.5]}),
    )
    monkeypatch.setattr(download, "_fetch_cboe", lambda url: csv.to_csv(index=False).encode())
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    with paths.override(tmp_path):
        with pytest.raises(FileNotFoundError):
            download.latest_snapshot()
        snap = download.download_snapshot(cfg, today=dt.date(2014, 1, 2))
        assert snap.name == "2014-01-02" and calls["prices"] == 3
        assert (
            download.download_snapshot(cfg, today=dt.date(2014, 1, 3)) == snap and calls["prices"] == 3
        )  # no silent re-download
        with pytest.raises(FileExistsError):
            download.download_snapshot(cfg, today=dt.date(2014, 1, 2), new=True)
        loaded = clean.load_raw_prices(snap, cfg.universe.tickers)
        assert len(loaded) == len(raw)
        acts = clean.load_raw_actions(snap, ["SPY"])
        assert (acts["stock_splits"] == 0).all()  # missing column filled explicitly
        pd.testing.assert_frame_equal(
            clean.load_raw_vix(snap), cboe.astype({"date": "datetime64[ns]"}), check_dtype=False
        )
        import json

        man = json.loads((snap / download.MANIFEST_NAME).read_text())
        assert len(man["files"]) == 7 and all(len(f["sha256"]) == 64 for f in man["files"])


def test_with_retry_backs_off_then_raises(monkeypatch):
    waits = []
    monkeypatch.setattr(download.time, "sleep", waits.append)
    state = {"n": 0}

    def flaky():
        state["n"] += 1
        if state["n"] < 3:
            raise OSError("boom")
        return "ok"

    assert download.with_retry(flaky, "x", attempts=4, backoff=2.0) == "ok" and waits == [2.0, 4.0]
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        download.with_retry(lambda: 1 / 0, "y", attempts=2, backoff=1.0)


def test_data_pipeline_on_fixture(tmp_path):
    from volproject.data import pipeline

    cfg = smoke.smoke_config()
    raw, cboe = smoke.load_fixture()
    with paths.override(tmp_path):
        pipeline.run_from_frames(
            cfg,
            raw,
            cboe,
            "fixture",
            legacy_raw=raw,
            index_close=raw[raw["ticker"] == "SPY"].set_index("date")["adj_close"],
            yahoo_vix_close=cboe.set_index("date")["close"],
            actions=pd.DataFrame(
                {"date": pd.to_datetime([]), "ticker": [], "dividends": [], "stock_splits": []}
            ),
        )
        prices = pd.read_parquet(pipeline.prices_path())
        schemas.CLEAN_PRICES.validate(prices)
        text = paths.DATA_QUALITY_REPORT.read_text()
        assert "## 7. Survivorship" in text and "**1.0000**" in text
        assert (paths.TABLES / "dq_flagged_moves.csv").exists()
    assert not (paths.ROOT / "reports" / "tables" / "dq_never.csv").exists()
