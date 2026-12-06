from volproject import smoke
from volproject.tools.check_large_files import main as large_main
from volproject.tools.check_large_files import oversized


def test_smoke_runs_within_budget(tmp_path):
    assert smoke.run(tmp_path) < smoke.SMOKE_BUDGET_SECONDS


def test_fixture_shape():
    prices, vix = smoke.load_fixture()
    assert prices.groupby("ticker").size().nunique() == 1
    assert vix["date"].is_monotonic_increasing


def test_large_file_hook(tmp_path):
    small, big = tmp_path / "s.txt", tmp_path / "b.bin"
    small.write_text("x")
    big.write_bytes(b"0" * 2_000_000)
    assert oversized([str(small), str(big)]) == [str(big)]
    assert large_main([str(small)]) == 0
    assert large_main([str(big)]) == 1


def test_smoke_config_fits_fixture():
    cfg = smoke.smoke_config()
    assert cfg.universe.tickers == smoke.SMOKE_TICKERS
    prices, _ = smoke.load_fixture()
    assert prices["date"].min().date() == cfg.sample.start


def test_override_redirects_and_restores(tmp_path):
    from volproject import paths

    before = (paths.DATA, paths.FORECAST_STORE, paths.TABLES, paths.FROZEN_CONFIG)
    with paths.override(tmp_path):
        for p in (
            paths.DATA,
            paths.RAW,
            paths.FORECAST_STORE,
            paths.OPTUNA_DB,
            paths.TABLES,
            paths.LOGS,
            paths.FROZEN_CONFIG,
        ):
            assert tmp_path in p.parents
    assert before == (paths.DATA, paths.FORECAST_STORE, paths.TABLES, paths.FROZEN_CONFIG)


def test_gitignore_keeps_data_and_binaries_out():
    import subprocess

    from volproject import paths

    for rel in [
        "data/raw/yahoo/NEW.parquet",
        "data/raw/2099-01-01/manifest.json",
        "artifacts/m.bin",
        "model.pt",
        "x/optuna.db",
        "logs/run.log",
    ]:
        res = subprocess.run(["git", "check-ignore", "-q", rel], cwd=paths.ROOT)
        assert res.returncode == 0, f"{rel} is not ignored"
    for rel in ["src/volproject/reporting/x.py", "reports/tables/t.csv", "docs/notes.md"]:
        res = subprocess.run(["git", "check-ignore", "-q", rel], cwd=paths.ROOT)
        assert res.returncode == 1, f"{rel} should be trackable"
