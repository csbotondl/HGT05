"""The report generator: strict lookups, formatting, verdict rules, and a full render."""

import re

import pandas as pd
import pytest

from volproject import paths
from volproject.config import load_config
from volproject.reporting import report

TABLES = paths.ROOT / "reports" / "tables"
TEMPLATES = paths.ROOT / "reports" / "templates"


def test_formatting_helpers():
    assert report.fmt_p(0.0004) == "< 0.001" and report.fmt_p(0.0312) == "0.031"
    assert report.fmt_pct(-0.0456) == "−4.6%" and report.fmt_pct(0.011) == "+1.1%"
    frame = pd.DataFrame({"model": ["loghar"], "x": [-0.5], "p": [0.2], "r": [0.25]})
    text = report.markdown_table(
        frame, {"model": "label", "x": ".2f", "p": "p", "r": "pct"}, dict.fromkeys(frame, "h")
    )
    assert text.splitlines()[2] == "| log-HAR | −0.50 | 0.200 | +25.0% |"
    assert dict(report.versions())["python"]


def test_table_lookups_are_strict(tmp_path):
    pd.DataFrame({"model": ["a", "a", "b"], "x": [1.0, 2.0, 3.0]}).to_csv(tmp_path / "t.csv", index=False)
    t = report.Tables(tmp_path)
    assert t.value("t", "x", model="b") == 3.0 and len(t.rows("t", model="a")) == 2
    with pytest.raises(LookupError, match="matched 2 rows"):
        t.value("t", "x", model="a")
    with pytest.raises(LookupError, match="matched 0 rows"):
        t.value("t", "x", model="c")
    with pytest.raises(FileNotFoundError):
        t.frame("absent")


def _verdict_tables(tmp_path, h1, h2, hx, contrast):
    """Synthetic primary-test tables: (mean_diff, p) for each test."""
    cfg = load_config()
    e = cfg.evaluation
    base = {"target_proxy": e.primary_proxy, "loss": "qlike", "lag": e.primary_dm_lag}
    dm = [
        {**base, "model": "lgbm_log", "other": e.reference, "mean_diff": h1[0], "p_value": h1[1]},
        {**base, "model": "lgbm_log", "other": "harx", "mean_diff": h2[0], "p_value": h2[1]},
        {**base, "model": "harx", "other": e.reference, "mean_diff": hx[0], "p_value": hx[1]},
    ]
    pd.DataFrame(dm).to_csv(tmp_path / "oos_dm_panel.csv", index=False)
    regime = {**base, "model": "lgbm_log", "other": e.reference, "group": "high-minus-low"}
    pd.DataFrame([{**regime, "mean_diff": contrast[0], "p_value": contrast[1]}]).to_csv(
        tmp_path / "oos_regime_dm.csv", index=False
    )
    v = report.verdicts(report.Tables(tmp_path), cfg)
    return v["h1"]["verdict"], v["h2"]["verdict"], v["h3"]["verdict"]


@pytest.mark.parametrize(
    ("h1", "h2", "hx", "contrast", "expected"),
    [
        (
            (-1, 0.001),
            (1, 0.5),
            (-1, 0.001),
            (-1, 0.2),
            ("supported", "supported (the gain disappears)", "not supported"),
        ),
        (
            (-1, 0.001),
            (-1, 0.01),
            (-1, 0.3),
            (-1, 0.01),
            ("supported", "supported (the gain shrinks)", "supported"),
        ),
        ((-1, 0.001), (-1, 0.01), (1, 0.3), (1, 0.01), ("supported", "not supported", "contradicted")),
        (
            (-1, 0.001),
            (1, 0.01),
            (-1, 0.3),
            (1, 0.4),
            ("supported", "supported (the gain disappears)", "not supported"),
        ),
        ((1, 0.01), (1, 0.01), (-1, 0.3), (0, 0.9), ("contradicted", "not applicable", "not supported")),
        (
            (-1, 0.3),
            (-1, 0.3),
            (-1, 0.3),
            (-1, 0.049),
            ("not supported", "supported (the gain disappears)", "supported"),
        ),
    ],
)
def test_verdicts_follow_the_preregistered_rules(tmp_path, h1, h2, hx, contrast, expected):
    assert _verdict_tables(tmp_path, h1, h2, hx, contrast) == expected


def test_report_renders_from_the_tracked_tables():
    if not (TABLES / "coverage.csv").exists() or not paths.FROZEN_CONFIG.exists():
        pytest.skip("out-of-sample tables not present")
    cfg = load_config()
    text = report.render(cfg, TABLES, TEMPLATES)
    for heading in (
        "## Abstract",
        "## 4. Results",
        "### 5.1 The three primary tests",
        "## 8. Limitations",
        "## 10. How to reproduce",
    ):
        assert heading in text
    assert (
        "{{" not in text
        and "{%" not in text
        and "nan" not in text.lower().split("## references")[0].replace("finance", "")
    )
    losses = pd.read_csv(TABLES / "oos_losses.csv").query("target_proxy == @cfg.evaluation.primary_proxy")
    for model in cfg.evaluation.main_models:  # every main model's QLIKE appears as in the table
        assert f"{losses.set_index('model').loc[model, 'qlike']:.4f}" in text
    # the committed report is what the generator produces now
    assert (paths.ROOT / "reports" / "final_report.md").read_text() == text


def test_template_has_no_hand_typed_results():
    """Outside template expressions, the template contains no decimal numbers except those in
    formulas, references and the stated properties of the method (listed here)."""
    source = (TEMPLATES / report.TEMPLATE).read_text()
    prose = re.sub(r"\{\{.*?\}\}|\{%.*?%\}", "", source, flags=re.S)
    prose = re.sub(r"\$\$.*?\$\$|\$.*?\$", "", prose, flags=re.S)
    found = set(re.findall(r"\d+\.\d+|\d+%", prose))
    allowed = {"5.1", "5.2"}  # section numbers
    assert found <= allowed, sorted(found - allowed)
