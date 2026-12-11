"""Check solver availability without modifying a license or market model."""

import json
import sys
from pathlib import Path

import gurobipy as gp

ROOT = Path(__file__).resolve().parents[3]
output = ROOT / "reports/load_selection_2026-11-13/evidence/runtime/solver_user_probe.json"
if output.exists():
    raise FileExistsError(output)
record = {"python": sys.version, "gurobi_version": gp.gurobi.version()}
try:
    with gp.Model() as model:
        model.Params.OutputFlag = 0
        charge = model.addVar(lb=0, ub=1)
        discharge = model.addVar(lb=0, ub=1)
        model.addQConstr(charge * discharge == 0)
        model.addConstr(charge + discharge <= 1)
        model.setObjective(charge + discharge, gp.GRB.MAXIMIZE)
        model.Params.NonConvex = 2
        model.optimize()
        record.update(status=int(model.Status), objective=float(model.ObjVal),
                      integer_variables=int(model.NumIntVars),
                      continuous_complementarity_solved=model.Status == gp.GRB.OPTIMAL)
except Exception as exc:
    record.update(error_type=type(exc).__name__, error=str(exc),
                  continuous_complementarity_solved=False)
output.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
print(json.dumps(record))
