"""Recheck numerical feasibility statuses while preserving original evidence."""

from dataclasses import replace
from pathlib import Path

from gurobipy import GRB

from run_diagnosis import (ROOT, TASK, OUT, PREVIOUS, read, frozen, snapshot, iis,
                           build_candidate_day, stress_cases, candidate_model,
                           archive_result, write_json, sha)


def main():
    preserved = frozen()
    output = TASK / "conflict_checks"
    output.mkdir(exist_ok=False)
    main_result = read(OUT/"summary.json")
    day, rules, ratings, _, _ = build_candidate_day()
    cases = dict(stress_cases(day))
    reports = []
    for original in main_result["cases"]:
        label, t = original["case"], original["worst_period"]
        for mode, key in [("snapshot", "snapshot_relaxation"), ("unlimited_exchange", "unlimited_exchange_relaxation")]:
            if original[key]["status"] == "INFEASIBLE":
                continue
            folder = output / f"{label}_{mode}"
            folder.mkdir()
            case = snapshot(cases[label],t) if mode=="snapshot" else replace(cases[label], export_limit_mw=None)
            model = candidate_model(case, rules, ratings, exact=True, log_path=folder/"solver.log")
            try:
                m = model.model
                m.remove([c for c in m.getQConstrs() if c.QCName.startswith("exclusive_")])
                m.setObjective(0., GRB.MINIMIZE)
                m.Params.DualReductions = 0
                m.Params.InfUnbdInfo = 1
                m.update()
                assert m.NumIntVars==0 and m.NumBinVars==0
                result = model.solve()
                archive_result(folder/"result", result)
                report = {"case": label, "mode": mode, "original_status": original[key]["status"],
                          "status": result["solver_status_name"], "mutual_exclusion_relaxed": True}
                if mode=="snapshot" and result["solver_status"]==GRB.INFEASIBLE:
                    report["conflict"] = iis(model, folder, t)
                write_json(folder/"summary.json", report)
                reports.append(report)
                print(report, flush=True)
            finally:
                model.close()
    write_json(output/"summary.json", {"cases": reports, "candidate_files_preserved": frozen()})
    assert frozen()==preserved
    inputs = [Path(__file__), TASK/"NUMERICAL_CHECK_SPEC.md", TASK/"run_diagnosis.py", OUT/"manifest.json"]
    write_json(output/"manifest.json", {"inputs": {str(p.relative_to(ROOT)):sha(p) for p in inputs},
               "outputs": {str(p.relative_to(output)):sha(p) for p in output.rglob("*") if p.is_file()}})


if __name__ == "__main__":
    main()
