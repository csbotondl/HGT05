.PHONY: setup lint format typecheck test test-torch smoke download data features benchmarks lgbm lstm freeze forecast evaluate report all oos clean
UV := uv run
VP := $(UV) volproject

setup:
	uv sync
	$(UV) pre-commit install

lint:
	$(UV) ruff check .
	$(UV) ruff format --check .

format:
	$(UV) ruff check --fix .
	$(UV) ruff format .

typecheck:
	$(UV) pyright

# torch and lightgbm each ship an OpenMP runtime and deadlock when loaded into one macOS
# process (DECISIONS.md D-007), so tests/torch runs in its own pytest process and
# tests/conftest.py fails any process that loads both.
test:
	$(UV) pytest --ignore=tests/torch --cov --cov-report= --cov-fail-under=0
	$(UV) pytest tests/torch --cov --cov-append --cov-report=term-missing:skip-covered

smoke:
	$(UV) python -m volproject.smoke
	$(UV) python -m volproject.smoke --torch

download:
	$(VP) download
data:
	$(VP) data
features:
	$(VP) features
benchmarks:
	$(VP) forecast --scope $(SCOPE) --group benchmarks
lgbm:
	$(VP) tune --scope $(SCOPE)
	$(VP) forecast --scope $(SCOPE) --group lgbm
lstm:
	$(VP) tune --group lstm
	$(VP) forecast --scope $(SCOPE) --group lstm
freeze:
	$(VP) freeze
forecast: benchmarks lgbm lstm
evaluate:
	$(VP) evaluate --scope $(SCOPE)
report:
	$(VP) report

SCOPE ?= dev
# The whole project on a NEW snapshot, in the order the study was done: development runs and
# evaluation, the freeze, then the out-of-sample runs, evaluation and the report. An existing
# freeze is never replaced: the target stops at once if configs/frozen.yaml exists (it is tracked,
# so that is the case in a clone of this repository). This target is for a fresh study, not for
# reproducing reports/final_report.md (see section 10 of the report). Run it serially (no -j).
all:
	@test ! -f configs/frozen.yaml || { echo "configs/frozen.yaml exists: this study is frozen. 'make all' starts a NEW study; move the freeze file away first (and expect different numbers). To rebuild this study's report use 'make oos'."; exit 1; }
	$(MAKE) download data features
	$(MAKE) forecast evaluate SCOPE=dev
	$(VP) freeze
	$(MAKE) oos

# Out-of-sample forecasts, evaluation and report; needs a matching configs/frozen.yaml.
oos:
	$(MAKE) forecast evaluate SCOPE=oos
	$(VP) report

clean:
	rm -rf data/interim data/processed data/forecasts reports/figures .coverage .pytest_cache
