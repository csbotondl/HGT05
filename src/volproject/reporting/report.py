"""The ``report`` stage: render ``reports/final_report.md`` from a template.

Every number in the report is looked up in a CSV under ``reports/tables/`` (or comes from the
config) at render time; the template contains no results typed by hand. A lookup that does not
match exactly one row raises, so a renamed model or a missing table cannot produce a silent blank.
The verdicts on the hypotheses are computed here from the tables with the rules of
``reports/hypotheses.md``.
"""

from __future__ import annotations

import logging
import platform
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from volproject import paths
from volproject.config import Config
from volproject.data.io import write_csv_atomic, write_text_atomic
from volproject.evaluation import tables
from volproject.evaluation.summary import leakage_alarms, loss_table
from volproject.features.build import ALL_FEATURES

log = logging.getLogger("report")

TEMPLATE = "final_report.md.j2"
PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "arch",
    "lightgbm",
    "torch",
    "optuna",
    "pandera",
    "pyarrow",
    "matplotlib",
]
LABELS = {
    "rm22": "RM22",
    "har": "HAR (levels)",
    "loghar": "log-HAR",
    "harx": "HAR-X",
    "loghar_pooled": "log-HAR, pooled",
    "loghar_roll": "log-HAR, rolling window",
    "harx_vixlag1": "HAR-X, VIX lagged",
    "garch": "GARCH",
    "gjr": "GJR-GARCH",
    "garch_cal": "GARCH, calibrated",
    "gjr_cal": "GJR-GARCH, calibrated",
    "lgbm_log": "LGBM-log",
    "lgbm_gamma": "LGBM-gamma",
    "lgbm_log_ticker": "LGBM-log + ticker ID",
    "lgbm_log_har": "LGBM-log, HAR features only",
    "lgbm_log_novix": "LGBM-log, no VIX features",
    "lgbm_log_norel": "LGBM-log, no relative features",
    "lgbm_log_vixlag1": "LGBM-log, VIX lagged",
    "lgbm_shuffled": "LGBM, shuffled targets",
    "lstm": "LSTM",
    "lstm_ticker": "LSTM + ticker embedding",
    "lstm_vixlag1": "LSTM, VIX lagged",
}


class Tables:
    """Lazy access to the CSV tables, with strict single-value lookups."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._cache: dict[str, pd.DataFrame] = {}

    def frame(self, name: str) -> pd.DataFrame:
        if name not in self._cache:
            path = self.directory / f"{name}.csv"
            if not path.exists():
                raise FileNotFoundError(f"report table missing: {path}")
            self._cache[name] = pd.read_csv(path)
        return self._cache[name]

    def rows(self, name: str, **where: Any) -> pd.DataFrame:
        frame = self.frame(name)
        for column, value in where.items():
            frame = frame.loc[frame[column] == value]
        return frame

    def value(self, name: str, column: str, **where: Any) -> Any:
        rows = self.rows(name, **where)
        if len(rows) != 1:
            raise LookupError(f"{name}[{where}] matched {len(rows)} rows, expected exactly one")
        return rows[column].iloc[0]


def fmt_p(p: float) -> str:
    """A p-value: three decimals, or a bound when it is smaller than 0.001."""
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def fmt_pct(x: float, digits: int = 1) -> str:
    """A fraction as a signed percentage with a true minus sign."""
    return f"{100 * x:+.{digits}f}%".replace("-", "−")


def markdown_table(frame: pd.DataFrame, formats: dict[str, str], header: dict[str, str]) -> str:
    """A Markdown table of ``frame`` with the columns of ``header`` (in that order).

    ``formats`` maps a column to a format spec, or to ``"p"`` / ``"pct"`` / ``"label"`` for
    p-values, signed percentages and model display names.
    """
    cols = list(header)
    lines = ["| " + " | ".join(header[c] for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in frame.iterrows():
        cells: list[str] = []
        for c in cols:
            kind, v = formats.get(c, ""), row[c]
            if kind == "label":
                cells.append(LABELS.get(str(v), str(v)))
            elif kind == "p":
                cells.append(fmt_p(float(v)))
            elif kind == "pct":
                cells.append(fmt_pct(float(v)))
            elif kind:
                cells.append(format(v, kind).replace("-", "−"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def verdicts(t: Tables, cfg: Config, alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Verdicts on H1-H3 by the rules of ``reports/hypotheses.md``, from the out-of-sample tables."""
    e = cfg.evaluation
    key = {"target_proxy": e.primary_proxy, "loss": "qlike"}

    def dm(model: str, other: str) -> pd.Series:
        rows = t.rows("oos_dm_panel", model=model, other=other, lag=e.primary_dm_lag, **key)
        if len(rows) != 1:
            raise LookupError(f"primary test {model} vs {other}: {len(rows)} rows")
        return rows.iloc[0]

    def three_way(diff: float, p: float) -> str:
        if p < alpha:
            return "supported" if diff < 0 else "contradicted"
        return "not supported"

    h1 = dm("lgbm_log", e.reference)
    h2 = dm("lgbm_log", "harx")
    hx = dm("harx", e.reference)
    if h1["mean_diff"] >= 0:
        h2_verdict = "not applicable"
    elif h2["p_value"] >= alpha or h2["mean_diff"] > 0:
        h2_verdict = "supported (the gain disappears)"
    elif hx["mean_diff"] < 0:
        h2_verdict = "supported (the gain shrinks)"
    else:
        h2_verdict = "not supported"
    contrast = t.rows("oos_regime_dm", model="lgbm_log", other=e.reference, group="high-minus-low", **key)
    if len(contrast) != 1:
        raise LookupError("regime contrast row missing")
    h3 = contrast.iloc[0]
    return {
        "h1": {"verdict": three_way(float(h1["mean_diff"]), float(h1["p_value"])), "test": h1},
        "h2": {"verdict": h2_verdict, "test": h2, "harx": hx},
        "h3": {"verdict": three_way(float(h3["mean_diff"]), float(h3["p_value"])), "test": h3},
    }


def _fmt(x: float, spec: str) -> str:
    return format(x, spec).replace("-", "\u2212")


def derived_tables(t: Tables, cfg: Config) -> dict[str, str]:
    """Markdown tables that reshape the CSV tables (pivots and shares); no new statistics."""
    e = cfg.evaluation
    proxy, main = e.primary_proxy, e.main_models
    out: dict[str, str] = {}

    mz = t.rows("oos_mz", target_proxy=proxy, ticker="ALL")
    rows = []
    for model in main:
        lv = mz[(mz["model"] == model) & (mz["scale"] == "level")].iloc[0]
        lg = mz[(mz["model"] == model) & (mz["scale"] == "log")].iloc[0]
        rows.append(
            {
                "model": model,
                "b": f"{_fmt(lv['b'], '.2f')} ({lv['se_b']:.2f})",
                "wald": fmt_p(float(lv["p_value"])),
                "blog": f"{_fmt(lg['b'], '.3f')} ({lg['se_b']:.3f})",
                "pslope": fmt_p(float(lg["p_slope"])),
                "r2log": f"{lg['r2']:.3f}",
            }
        )
    header = {
        "model": "Model",
        "b": "Slope, levels (s.e.)",
        "wald": "p: intercept 0 and slope 1",
        "blog": "Slope, logs (s.e.)",
        "pslope": "p: log slope 1",
        "r2log": "$R^2$, logs",
    }
    out["mz_table"] = markdown_table(pd.DataFrame(rows), {"model": "label"}, header)

    def pivot(name: str, groups: list[str]) -> str:
        frame = t.rows(name, target_proxy=proxy)
        wide = frame.pivot(index="model", columns="group", values="qlike").loc[main, groups]
        wide = wide.sort_values(groups[0]).reset_index()
        return markdown_table(
            wide,
            {"model": "label"} | dict.fromkeys(groups, ".4f"),
            {"model": "Model"} | {g: g for g in groups},
        )

    periods = [g for g in e.subperiods if g in set(t.frame("oos_subperiod_losses")["group"])]
    out["subperiod_table"] = pivot("oos_subperiod_losses", periods)
    out["regime_table"] = pivot("oos_regime_losses", ["high", "low"])

    dm = t.rows("oos_subperiod_dm", target_proxy=proxy, loss="qlike", other=e.reference)
    rows = []
    for model in [m for m in e.figure_models if m != e.reference]:
        cells: dict[str, str] = {"model": model}
        for g in periods:
            r = dm[(dm["model"] == model) & (dm["group"] == g)].iloc[0]
            cells[g] = f"{_fmt(r['mean_diff'], '.4f')} (p {fmt_p(float(r['p_value']))})"
        rows.append(cells)
    out["subperiod_dm_table"] = markdown_table(
        pd.DataFrame(rows), {"model": "label"}, {"model": "Model"} | {g: g for g in periods}
    )

    shap = t.rows("lgbm_shap_oos", target_proxy=proxy, model="lgbm_log")
    mean = shap.groupby("feature")["mean_abs_shap"].mean().sort_values(ascending=False)
    top = (mean / mean.sum()).head(10).rename("share").reset_index()
    out["shap_table"] = markdown_table(
        top, {"share": ".1%"}, {"feature": "Feature", "share": "Share of mean absolute SHAP"}
    )
    return out


def coverage_table(cfg: Config) -> pd.DataFrame:
    """Per scope: models, forecast dates, first and last origin, forecasts per model and proxy."""
    store = pd.read_parquet(paths.FORECAST_STORE)
    oos_start = pd.Timestamp(cfg.sample.oos_start)
    rows: list[dict[str, Any]] = []
    for scope, part in (
        ("dev", store[store["date"] < oos_start]),
        ("oos", store[store["date"] >= oos_start]),
    ):
        if part.empty:
            continue
        per = part.groupby(["model", "target_proxy"]).size()
        rows.append(
            {
                "scope": scope,
                "models": int(part["model"].nunique()),
                "tickers": int(part["ticker"].nunique()),
                "dates": int(part["date"].nunique()),
                "first_origin": str(part["date"].min().date()),
                "last_origin": str(part["date"].max().date()),
                "forecasts_per_model": int(per.max()),
            }
        )
    return pd.DataFrame(rows)


def snapshot_date() -> str:
    """Name (date) of the newest raw snapshot directory, or "unknown" if none is present."""
    dated = sorted(d.name for d in paths.RAW.glob("20??-??-??") if d.is_dir()) if paths.RAW.exists() else []
    return dated[-1] if dated else "unknown"


def versions() -> list[tuple[str, str]]:
    """Python and package versions for the appendix."""
    out = [("python", platform.python_version())]
    for name in PACKAGES:
        try:
            out.append((name, metadata.version(name)))
        except metadata.PackageNotFoundError:
            out.append((name, "not installed"))
    return out


def render(cfg: Config, tables_dir: Path, template_dir: Path) -> str:
    """Render the report text from the tables in ``tables_dir``."""
    import jinja2

    t = Tables(tables_dir)
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(template_dir)),
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
    )

    def num(name: str, column: str, spec: str = ".4f", **where: Any) -> str:
        value = t.value(name, column, **where)
        if isinstance(value, str):  # dates and labels: no minus-sign substitution
            return value
        return format(value, spec).replace("-", "−")

    def pct(name: str, column: str, digits: int = 1, **where: Any) -> str:
        return fmt_pct(float(t.value(name, column, **where)), digits)

    def unsigned_pct(name: str, column: str, digits: int = 1, **where: Any) -> str:
        return f"{100 * abs(float(t.value(name, column, **where))):.{digits}f}%"

    def pval(name: str, column: str = "p_value", **where: Any) -> str:
        return fmt_p(float(t.value(name, column, **where)))

    def count(name: str, **where: Any) -> str:
        return f"{len(t.rows(name, **where)):,}"

    def agg(name: str, column: str, how: str, spec: str = ",.0f", **where: Any) -> str:
        return format(getattr(t.rows(name, **where)[column], how)(), spec)

    def table(
        name: str,
        header: dict[str, str],
        formats: dict[str, str] | None = None,
        sort: str | None = None,
        models: list[str] | None = None,
        pairs: list[tuple[str, str]] | None = None,
        **where: Any,
    ) -> str:
        frame = t.rows(name, **where)
        if pairs is not None:
            keep = [frame[(frame["model"] == a) & (frame["other"] == b)] for a, b in pairs]
            if any(len(k) != 1 for k in keep):
                raise LookupError(f"{name}: a configured pair does not match exactly one row")
            frame = pd.concat(keep)
        if models is not None:
            frame = frame.loc[frame["model"].isin(models)]
            if set(models) - set(frame["model"]):
                raise LookupError(f"{name}: models without rows: {sorted(set(models) - set(frame['model']))}")
        if sort is not None:
            frame = frame.sort_values(sort)
        return markdown_table(frame, formats or {}, header)

    env.globals.update(  # pyright: ignore[reportUnknownMemberType]
        num=num,
        pct=pct,
        unsigned_pct=unsigned_pct,
        pval=pval,
        count=count,
        agg=agg,
        table=table,
        fmt_p=fmt_p,
        fmt_pct=fmt_pct,
    )
    e = cfg.evaluation
    losses = t.rows("oos_losses", target_proxy=e.primary_proxy).set_index("model")["qlike"]
    best = str(losses.loc[e.main_models].idxmin())
    in_set = t.rows("oos_mcs", target_proxy=e.primary_proxy, loss="qlike")
    frozen = yaml.safe_load(paths.FROZEN_CONFIG.read_text())
    hypotheses = (paths.ROOT / "reports" / "hypotheses.md").read_text().split("\n", 1)[1].strip()
    context = {
        "best": best,
        "lagged_lstm_p": float(
            t.value(
                "posthoc_dm",
                "p_value",
                model="lstm_vixlag1",
                other="harx_vixlag1",
                lag=e.primary_dm_lag,
                loss="qlike",
                target_proxy=e.primary_proxy,
            )
        ),
        "har_only_not_better": float(losses.loc["lgbm_log_har"]) >= float(losses.loc[e.reference]),
        "snapshot_date": snapshot_date(),
        "best_alone_in_mcs": list(in_set.loc[in_set["in_panel_set"], "model"]) == [best],
        "n_features": len(ALL_FEATURES),
        "lstm_arch": frozen["lstm_arch"],
        **derived_tables(t, cfg),
        "cfg": cfg,
        "e": cfg.evaluation,
        "P": cfg.evaluation.primary_proxy,
        "LAG": cfg.evaluation.primary_dm_lag,
        "v": verdicts(t, cfg),
        "labels": LABELS,
        "hypotheses": hypotheses.replace("\n## ", "\n### "),
        "changes": t.frame("changes_since_freeze"),
        "n_alarms": len(t.frame("oos_leakage_alarms")),
        "versions": versions(),
        "n_tickers": len(cfg.universe.tickers),
    }
    return env.get_template(TEMPLATE).render(**context)


POSTHOC_PAIRS = [("lgbm_log_vixlag1", "harx_vixlag1"), ("lstm_vixlag1", "harx_vixlag1")]


def posthoc_tables(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tables added after the out-of-sample evaluation, at the audit's request (post-hoc).

    (1) Panel DM tests, with the frozen evaluation code and settings, for pairs that were not in
    the frozen pair list: the models with VIX lagged one day against each other. (2) The leakage
    alarms of rules 5 and 6 as a table (the evaluate stage only logs them).
    """
    e = cfg.evaluation
    store = pd.read_parquet(paths.FORECAST_STORE)
    oos = store.loc[store["date"] >= pd.Timestamp(cfg.sample.oos_start)]
    primary = oos.loc[oos["target_proxy"] == e.primary_proxy]
    dm = tables.dm_panel_table(primary, POSTHOC_PAIRS, e.dm_lags, cfg.target.horizon)
    losses = loss_table(oos, e.naive)
    alarms = leakage_alarms(losses, e.alarm_r2_log, e.alarm_qlike_gain, e.reference, e.naive)
    return dm, pd.DataFrame({"alarm": alarms})


def run(cfg: Config) -> Path:
    """Write the coverage, post-hoc and alarm tables, then the report."""
    write_csv_atomic(coverage_table(cfg), paths.TABLES / "coverage.csv")
    posthoc, alarms = posthoc_tables(cfg)
    write_csv_atomic(posthoc, paths.TABLES / "posthoc_dm.csv", float_format="%.6g")
    write_csv_atomic(alarms, paths.TABLES / "oos_leakage_alarms.csv")
    text = render(cfg, paths.TABLES, paths.ROOT / "reports" / "templates")
    write_text_atomic(text, paths.FINAL_REPORT)
    log.info("wrote %s (%d lines)", paths.FINAL_REPORT, text.count("\n"))
    return paths.FINAL_REPORT
