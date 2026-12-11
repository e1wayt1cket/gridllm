"""Normalizes the audit tables to the task's two vocabularies.

`verdict` is restricted to the five permitted categories; `status` carries the
reporting vocabulary (PASS/FAIL/NOT_TESTED/INFERRED/BLOCKED) for the evidence
behind the row. Rewrites only files inside this audit directory.
"""

import csv
import pathlib

D = pathlib.Path(__file__).resolve().parents[1]
ALLOWED = {"RULE_MATCH", "SCIENTIFIC_SIMPLIFICATION",
           "PARAMETER_NEEDS_CALIBRATION", "NEEDS_CORRECTION", "UNVERIFIED"}

# Verdict overrides where the original cell combined two categories.
VERDICT = {
    "A12": "SCIENTIFIC_SIMPLIFICATION",
    "B3": "RULE_MATCH",
    "B4": "RULE_MATCH",
    "B7": "NEEDS_CORRECTION",
    "B16": "SCIENTIFIC_SIMPLIFICATION",
    "C16": "UNVERIFIED",
    "E14": "SCIENTIFIC_SIMPLIFICATION",
    "E17": "RULE_MATCH",
    "P1": "RULE_MATCH", "P2": "RULE_MATCH", "P3": "RULE_MATCH",
    "P4": "RULE_MATCH", "P5": "RULE_MATCH", "P6": "RULE_MATCH",
    "P7": "RULE_MATCH", "P8": "SCIENTIFIC_SIMPLIFICATION",
    "P9": "SCIENTIFIC_SIMPLIFICATION", "P10": "SCIENTIFIC_SIMPLIFICATION",
    "P11": "SCIENTIFIC_SIMPLIFICATION", "P12": "SCIENTIFIC_SIMPLIFICATION",
    "P13": "PARAMETER_NEEDS_CALIBRATION", "P14": "PARAMETER_NEEDS_CALIBRATION",
    "P15": "PARAMETER_NEEDS_CALIBRATION", "P16": "PARAMETER_NEEDS_CALIBRATION",
    "P17": "PARAMETER_NEEDS_CALIBRATION", "P18": "SCIENTIFIC_SIMPLIFICATION",
    "P19": "RULE_MATCH", "P20": "RULE_MATCH", "P21": "RULE_MATCH",
    "P22": "RULE_MATCH", "P23": "RULE_MATCH", "P24": "RULE_MATCH",
    "P25": "SCIENTIFIC_SIMPLIFICATION",
    "C10": "SCIENTIFIC_SIMPLIFICATION",
    "B18": "UNVERIFIED", "E9": "UNVERIFIED", "E16": "UNVERIFIED",
    "E18": "SCIENTIFIC_SIMPLIFICATION", "E21": "SCIENTIFIC_SIMPLIFICATION",
    "F1": "RULE_MATCH", "F2": "NEEDS_CORRECTION", "F3": "RULE_MATCH",
    "F4": "RULE_MATCH", "F5": "PARAMETER_NEEDS_CALIBRATION",
    "F6": "PARAMETER_NEEDS_CALIBRATION", "F7": "NEEDS_CORRECTION",
    "F8": "NEEDS_CORRECTION", "F9": "NEEDS_CORRECTION",
    "F10": "NEEDS_CORRECTION", "F11": "RULE_MATCH",
    "F12": "PARAMETER_NEEDS_CALIBRATION",
    "F13": "SCIENTIFIC_SIMPLIFICATION",
    "C19": "SCIENTIFIC_SIMPLIFICATION", "C20": "SCIENTIFIC_SIMPLIFICATION",
    "C21": "SCIENTIFIC_SIMPLIFICATION",
}

# Evidence status per item; anything absent is PASS (demonstrated by code read
# or by a measured artefact).
STATUS = {
    "A1": "BLOCKED", "A14": "BLOCKED", "A15": "BLOCKED",
    "A11": "INFERRED",
    "B18": "BLOCKED",
    "E9": "BLOCKED", "E16": "BLOCKED",
    "C16": "NOT_TESTED",
    "P7": "NOT_TESTED",
    "F13": "NOT_TESTED", "F15": "NOT_TESTED",
}


def norm_verdict(item, raw):
    if item in VERDICT:
        return VERDICT[item]
    token = (raw or "").split()[0].strip(";,")
    if token in ALLOWED:
        return token
    raise SystemExit(f"{item}: unmapped verdict {raw!r}")


def norm_status(item, raw):
    if item in STATUS:
        return STATUS[item]
    if raw in {"PASS", "FAIL", "NOT_TESTED", "INFERRED", "BLOCKED"}:
        return raw
    return "PASS"


for path in sorted(D.glob("*.csv")):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    if "verdict" not in header or "status" in header or not body:
        continue
    vi = header.index("verdict")
    ai = header.index("item_id") if "item_id" in header else 0
    out = [header[:vi] + ["verdict", "status"] + header[vi + 1:]]
    for row in body:
        item = row[ai]
        verdict = norm_verdict(item, row[vi])
        status = norm_status(item, "")
        out.append(row[:vi] + [verdict, status] + row[vi + 1:])
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(out)
    bad = [r[vi] for r in out[1:] if r[vi] and r[vi] not in ALLOWED]
    print(path.name, len(out) - 1, "rows", "verdict_ok" if not bad else bad)
