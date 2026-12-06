# Volatility forecasting: pooled ML vs HAR and GARCH

**Status: complete.** The out-of-sample period was evaluated once, after the specifications were frozen. Results: [`reports/final_report.md`](reports/final_report.md).

**Question.** At a 5-trading-day horizon, do pooled LightGBM and LSTM models forecast volatility more accurately out of sample than a rolling mean, HAR-RV and GARCH, for SPY and 30 liquid US stocks; and if so, where and why? A negative answer was an acceptable outcome.

**How it was answered.** Daily Yahoo and Cboe data from 2005; a range-based variance proxy; every model driven by one walk-forward engine with automated leakage tests; hyperparameters chosen on data up to 2014; hypotheses and decision rules written down and frozen ([`reports/hypotheses.md`](reports/hypotheses.md), `configs/frozen.yaml`, tag `freeze`); then one evaluation on 2015 onward with Diebold-Mariano tests, the model confidence set and Mincer-Zarnowitz regressions.

## Where to read

| File | What it is |
|---|---|
| [`reports/final_report.md`](reports/final_report.md) | The report. Generated: every number is read from `reports/tables/` at render time. |
| [`reports/hypotheses.md`](reports/hypotheses.md) | Hypotheses and verdict rules, committed before the out-of-sample period was opened. |
| [`reports/data_quality.md`](reports/data_quality.md) | What the automated data checks found. |
| [`paper/`](paper/) | Manuscript draft (LaTeX source, PDF, figures). |

## Run it

```bash
make setup
```

```bash
make lint typecheck test smoke
```

```bash
make all
```

`make all` downloads a new dated snapshot and runs everything; with new data the numbers differ slightly from the report. Stages can be run one at a time with `uv run volproject <stage>`: `download`, `data`, `features`, `tune`, `forecast`, `freeze`, `evaluate`, `report` (see `src/volproject/cli.py` and the `Makefile`). Long steps are resumable: rerunning a command only does what is missing.

Two constraints of this machine and design:

- LightGBM and PyTorch cannot be loaded in one process on macOS, so the LSTM runs and its tests are separate commands; the Makefile handles this.
- Out-of-sample stages refuse to run unless the current config, data, tuned settings and model specifications match `configs/frozen.yaml`.

## Layout

- `src/volproject/data/`: download, calendar, cleaning, quality checks. `targets/`, `features/`: variance proxies, target, features (pure functions).
- `src/volproject/models/`: one class per model, all implementing `models.base.Forecaster`. `walkforward/`: the engine, the forecast stage, the freeze.
- `src/volproject/evaluation/`: losses, statistical tests, tables. `reporting/`: figures and the report generator.
- `tests/`: unit and property tests, `tests/leakage/` for the leakage rules, `tests/torch/` for the LSTM, `tests/golden/` snapshots of the key out-of-sample tables.
- `data/` holds the data snapshot behind the report: the raw Yahoo and Cboe downloads (`data/raw/`), the cleaned and processed panels, and the final forecasts (`data/forecasts/forecasts.parquet`). The per-refit forecast part files and `artifacts/` (fitted models, GARCH cache) are not committed; `make all` rebuilds them. `reports/tables/` is committed.
