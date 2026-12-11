"""Builds the ESS physical-constraint table from the three probe outputs."""

import csv
import json
import pathlib

D = pathlib.Path(__file__).resolve().parents[1]


def write(name, header, rows):
    with (D / name).open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(name, len(rows))


cases = {}
for path in sorted((D / "diagnostic").glob("case_*.json")):
    for c in json.loads(path.read_text(encoding="utf-8")):
        cases[c["load_date"]] = c

ORDER = ["2021-06-04", "2021-12-02", "2022-12-14"]


def per_day(key, fmt="{}"):
    out = []
    for date in ORDER:
        c = cases[date]
        if key == "transitions":
            vals = [c["legality"][u]["transitions"] for u in sorted(c["legality"])]
            out.append(", ".join(str(v) for v in vals))
        elif key == "cycles":
            vals = [round(c["legality"][u]["cycles"], 3) for u in sorted(c["legality"])]
            out.append(", ".join(str(v) for v in vals))
        elif key == "terminal":
            out.append(str(round(c["legality"][sorted(c["legality"])[0]]["terminal_soc"], 3)))
        elif key == "low_leg":
            vals = [c["legality"][u]["positive_leg_below_25pct_rated"]
                    for u in sorted(c["legality"])]
            out.append(", ".join(str(v).lower() for v in vals))
        elif key == "simultaneous":
            vals = [round(c["legality"][u]["simultaneous_max_mw"], 3)
                    for u in sorted(c["legality"])]
            out.append(", ".join(str(v) for v in vals))
    return out


H = ["item_id", "constraint", "rule_basis", "rule_ref", "evidence_level",
     "code_location", "model_value", "measured_2021-06-04", "measured_2021-12-02",
     "measured_2022-12-14", "verdict", "note"]
R = [
    ["F1", "rated power bound", "station rated charge/discharge power",
     "S7 第五十四条", "LOCAL_EXTRACTION_UNVERIFIED", "StorageUnit.power_mw = 0.4",
     "0 <= charge, discharge <= 0.4 MW", "in force", "in force", "in force",
     "RULE_MATCH",
     "The bound is enforced by validate_day and by the model's capacity."],
    ["F2", "minimum operating power 25% of rated",
     "S7 附件2(13): 储能功率暂定 25%-100%",
     "S7 附件2(13)", "LOCAL_EXTRACTION_UNVERIFIED", "not modelled",
     "Any value in (0, 0.4) MW is admissible",
     "one unit below 0.1 MW", "three units below 0.1 MW",
     "four units below 0.1 MW", "NEEDS_CORRECTION",
     "Column values: units with a positive leg below 0.1 MW, of ESS9/ESS14/ESS17/ESS27."],
    ["F3", "charge/discharge exclusivity", "physical",
     "-", "-", "binary z with big-M linkage",
     "At most one direction per period",
     *per_day("simultaneous"), "RULE_MATCH",
     "Column values are max simultaneous charge and discharge in MW, per unit."],
    ["F4", "SOC recursion", "S7 附件2(14)", "S7 附件2(14)",
     "LOCAL_EXTRACTION_UNVERIFIED",
     "energy[t+1] = energy[t] + dt*(eta_c*ch - dis/eta_d)",
     "Exact recursion, eta 0.92 each leg", "in force", "in force", "in force",
     "RULE_MATCH", "Round-trip efficiency 0.846."],
    ["F5", "usable SOC window", "no rule value read", "-", "-",
     "StorageUnit SOC [0.1, 0.9] of 1.6 MWh",
     "0.16 to 1.44 MWh", "in force", "in force", "in force",
     "PROJECT_PARAMETER", "A project choice; the rule text read does not fix it."],
    ["F6", "round-trip efficiency", "no rule value read", "-", "-",
     "eta_charge = eta_discharge = 0.92", "0.846 round trip",
     "in force", "in force", "in force", "PROJECT_PARAMETER",
     "Costs 15.4% of throughput; not calibrated against a Jiangsu station."],
    ["F7", "day-end SOC equals initial SOC",
     "S7 附件2(14): 日末 SOC 等于初始 SOC，一般 Soc_end=0",
     "S7 附件2(14)", "LOCAL_EXTRACTION_UNVERIFIED", "terminal_soc_equal = False",
     "Terminal SOC free, valued at the last external price",
     *per_day("terminal"), "NEEDS_CORRECTION",
     "Column values are the terminal SOC of ESS9; all four units agree. Initial SOC is 0.5."],
    ["F8", "minimum continuous charge or discharge",
     "S7 附件2(15): 暂按 30 分钟", "S7 附件2(15)",
     "LOCAL_EXTRACTION_UNVERIFIED", "not modelled",
     "Duration of a dispatch leg is unconstrained",
     "legs as short as one period", "legs as short as one period",
     "legs as short as one period", "NEEDS_CORRECTION",
     "A 30 min minimum is two consecutive periods in the same direction."],
    ["F9", "maximum charge-to-discharge transitions",
     "S7 附件2(16): 最多 3 次", "S7 附件2(16)",
     "LOCAL_EXTRACTION_UNVERIFIED", "not modelled", "No transition cap",
     *per_day("transitions"), "NEEDS_CORRECTION",
     "Column values are total direction changes per unit; the rule caps each direction at 3."],
    ["F10", "maximum discharge-to-charge transitions",
     "S7 附件2(16): 最多 3 次", "S7 附件2(16)",
     "LOCAL_EXTRACTION_UNVERIFIED", "not modelled", "No transition cap",
     *per_day("transitions"), "NEEDS_CORRECTION",
     "The probe records total transitions, not the split by direction; at 15 or more the per-direction cap is exceeded under either split."],
    ["F11", "maximum cycles per day", "S7 附件2(16): 最多 2 次", "S7 附件2(16)",
     "LOCAL_EXTRACTION_UNVERIFIED", "not modelled", "No cycle cap",
     *per_day("cycles"), "RULE_MATCH on the sample",
     "Column values are throughput cycles per unit. The maximum measured is 1.319, inside the limit, but nothing in the model enforces it."],
    ["F12", "energy capacity and duration",
     "S7 附件2(13) states power only", "S7 附件2(13)",
     "LOCAL_EXTRACTION_UNVERIFIED", "StorageUnit.energy_mwh = 1.6",
     "4 h at rated power", "in force", "in force", "in force",
     "PROJECT_PARAMETER", "Duration is not a rule quantity."],
    ["F13", "ramp rate", "no rule value read", "-", "-", "not modelled",
     "Power moves between periods without a ramp limit",
     "not checked", "not checked", "not checked", "NOT_TESTED",
     "Storage ramps are not a binding constraint in a 15 min model, but nothing enforces a limit."],
    ["F14", "idle and auxiliary losses", "no rule value read", "-", "-",
     "not modelled", "SOC holds exactly between periods",
     "not checked", "not checked", "not checked", "SCIENTIFIC_SIMPLIFICATION",
     "Self-discharge and auxiliary load are absent."],
    ["F15", "temperature and degradation state", "no rule value read", "-", "-",
     "not modelled", "Capacity and efficiency are constant",
     "not checked", "not checked", "not checked", "SCIENTIFIC_SIMPLIFICATION",
     "The 100 CNY/MWh wear term is a proxy, not a degradation model."],
]
write("ess_physical_constraint_audit.csv", H, R)
