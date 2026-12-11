"""Prove by source call graph that settlement ledgers cannot decide a model.

Three objects are easy to confuse: the training reward, the reporting KPI and
the settlement ledger. The first decides the checkpoint. The other two answer
questions after the fact and must not reach a selection or acceptance path.
The assertions read the import and call sites in the sources, so they fail
when a new caller appears rather than when a name changes. The scan is textual
because two pilot tools carry newer-parser syntax and never run here.
"""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SELECTION = (
    "src/train_local_da_direct.py",
    "src/train_local_da_v8.py",
    "src/rl_da_direct.py",
    "src/rl_da_env_direct.py",
    "src/rl_da_env_v8.py",
)
ACCEPTANCE = ("tools/make_pretraining_validation_v8.py",)
#: Single-line `from ... import` is this repository's only import form.
FROM_ACCOUNTING = re.compile(r"from\s+local_da_accounting\s+import\s+([^\n#]*)")
ATTRIBUTE_CALL = re.compile(r"local_da_accounting\.settle_day\s*\(")


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _settles(path: Path) -> bool:
    text = _text(path)
    if ATTRIBUTE_CALL.search(text):
        return True
    return any("settle_day" in {part.strip()
                               for part in match.group(1).split(",")}
               for match in FROM_ACCOUNTING.finditer(text))


def test_no_selection_or_acceptance_module_mentions_a_settlement_ledger():
    for name in SELECTION + ACCEPTANCE:
        assert "settle_day" not in _text(ROOT / name), name


def test_settlement_ledger_callers_are_reporting_entrypoints():
    callers = set()
    for directory in ("src", "tools"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            if _settles(path):
                callers.add(path.relative_to(ROOT).as_posix())
    assert callers == {"src/run_local_da.py", "src/run_historical_da.py",
                       "tools/run_candidate_q050.py"}


def test_an_unqualified_clearing_cannot_settle():
    from local_da_accounting import settle_day

    with pytest.raises(ValueError, match="Unqualified"):
        settle_day(None, {"qualified_for_settlement": False},
                   inventory_price_cny_mwh=0.)


def _row(date, label="SMOOTH_PASS", settled=True, physical=True, exact=True,
         replay=True):
    return {"date": date, "price_qualification": label,
            "qualified_for_settlement": settled,
            "physical_audit_passed": physical,
            "exact_physical_audit_passed": exact, "ac_replay_passed": replay}


def _artifact(directory: Path, rows, version="per_period_v1"):
    (directory / "library_0.json").write_text(json.dumps({
        "certification": {"version": version},
        "sample": rows,
    }), encoding="utf-8")


def _validation(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "tools"))
    import make_pretraining_validation_v8 as v8

    monkeypatch.setattr(v8, "CERTIFIED", tmp_path)
    monkeypatch.setattr(v8, "V7", ROOT / "reports/v2_cy_jn_2025/formal_training_v7")
    monkeypatch.setattr(v8, "V8", ROOT / "reports/v2_cy_jn_2025/formal_training_v8")
    return v8


def test_a_declared_unqualified_day_is_measured_not_an_exception(
        tmp_path, monkeypatch):
    """A price-passing day that fails the physical audit is a recorded
    unqualified day (the measured 2022-10-02 case), not a hidden exception."""
    v8 = _validation(tmp_path, monkeypatch)
    _artifact(tmp_path, [
        _row("2021-06-04"),
        _row("2022-10-02", settled=False, physical=False),
    ])
    record = v8.certified_qualification()
    assert record["settled_days_are_eligible"] is True
    assert record["unqualified_by_split"]["holiday"] == ["2022-10-02"]
    assert record["all_days_measured"] is False


def test_a_settled_day_with_a_failed_audit_is_inconsistent(
        tmp_path, monkeypatch):
    """Price pass alone must never be read as settlement eligibility."""
    v8 = _validation(tmp_path, monkeypatch)
    _artifact(tmp_path, [_row("2022-10-02", settled=True, physical=False)])
    record = v8.certified_qualification()
    assert record["settled_days_are_eligible"] is False
    assert record["ineligible_settled_days"] == ["2022-10-02"]


def test_a_missing_or_legacy_artifact_cannot_pass(tmp_path, monkeypatch):
    v8 = _validation(tmp_path, monkeypatch)
    empty = v8.certified_qualification()
    assert empty["per_period_certified"] is False
    assert empty["all_days_measured"] is False

    _artifact(tmp_path, [{"date": "2021-06-04",
                          "price_qualification": "SMOOTH_PASS",
                          "qualified_for_settlement": True}],
              version="single_period_probe")
    legacy = v8.certified_qualification()
    assert legacy["per_period_certified"] is False
