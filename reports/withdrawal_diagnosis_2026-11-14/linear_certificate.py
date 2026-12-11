"""Independently verify the linear all-withdrawn voltage conflict."""

from pathlib import Path
import json

import gurobipy as gp
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from run_diagnosis import ROOT, TASK, read, sha, write_json


def main():
    source = TASK/"conflict_checks/all_zero_quantity_snapshot/conflict.ilp"
    folder = TASK/"linear_check"
    folder.mkdir(exist_ok=False)
    m = gp.read(str(source))
    try:
        assert m.NumQConstrs==0 and m.NumIntVars==0
        variables=m.getVars()
        positions={v.VarName:i for i,v in enumerate(variables)}
        rows, rhs, senses=[],[],[]
        for c in m.getConstrs():
            row=m.getRow(c)
            terms={positions[row.getVar(i).VarName]:row.getCoeff(i) for i in range(row.size())}
            rows.append(terms)
            rhs.append(c.RHS)
            senses.append(c.Sense)
        dense=np.zeros((len(rows),len(variables)))
        for i,terms in enumerate(rows):
            for j,value in terms.items():
                dense[i,j]=value
        low=np.array([v.LB for v in variables])
        high=np.array([v.UB for v in variables])
    finally:
        m.dispose()
    low[low<=-1e20]=-np.inf
    high[high>=1e20]=np.inf
    names=list(positions)
    for i,name in enumerate(names):
        if name.startswith(("pcc_net_import", "pcc_q")):
            assert not np.isfinite(low[i]) and not np.isfinite(high[i])
        assert not name.startswith("energy_")
    rhs=np.array(rhs)
    eq=np.array([s=='=' for s in senses])
    le=np.array([s=='<' for s in senses])
    ge=np.array([s=='>' for s in senses])
    aeq=csr_matrix(dense[eq])
    aub=csr_matrix(np.concatenate([dense[le],-dense[ge]],axis=0))
    beq=rhs[eq]
    bub=np.concatenate([rhs[le],-rhs[ge]])
    bounds=np.column_stack([low,high])
    kwargs=dict(A_eq=aeq,b_eq=beq,A_ub=aub,b_ub=bub,method="highs")
    baseline=linprog(np.zeros(len(names)),bounds=bounds,**kwargs)
    assert baseline.status==2
    target=positions['voltage_sq[0,31]']
    assert abs(bounds[target,0]-.93**2)<1e-12
    relaxed=bounds.copy()
    relaxed[target,0]=-np.inf
    objective=np.zeros(len(names))
    objective[target]=-1
    maximum=linprog(objective,bounds=relaxed,**kwargs)
    assert maximum.success and maximum.x[target] < .93**2-1e-6
    np.savez_compressed(folder/"matrix.npz",matrix=dense,rhs=rhs,bounds=bounds,
                        objective=objective,relaxed_bounds=relaxed,maximum_solution=maximum.x)
    write_json(folder/"matrix_names.json",{"variables":names,"senses":senses})
    write_json(folder/"result.json",{"original_period":61,"time":"15:15","bus_one_based":32,
               "linear_conflict_status":int(baseline.status),"linear_conflict_message":baseline.message,
               "max_voltage_square_without_lower_bound":float(maximum.x[target]),
               "max_voltage_pu_without_lower_bound":float(np.sqrt(maximum.x[target])),
               "required_min_voltage_pu":.93,"pcc_bounds_or_soc_constraints_present":False,
               "quadratic_constraints_present":False,"solver":"SciPy HiGHS"})
    inputs=[Path(__file__),TASK/"LINEAR_CHECK_SPEC.md",source,TASK/"conflict_checks/manifest.json"]
    write_json(folder/"manifest.json",{"inputs":{str(p.relative_to(ROOT)):sha(p) for p in inputs},
              "outputs":{str(p.relative_to(folder)):sha(p) for p in folder.iterdir() if p.is_file()}})
    print(json.dumps(read(folder/"result.json")))


if __name__=="__main__":
    main()
