"""Independently reconcile diagnostic artifacts and recovered injections."""

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandapower as pp
import pandapower.networks as networks
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
TASK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"src"))
from local_da_candidate import build_candidate_day, stress_cases


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def restore(path):
    meta = read(path.with_suffix(".json"))
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        def visit(value):
            if isinstance(value,dict):
                if "npz_key" in value:
                    return data[value["npz_key"]].copy()
                return {k:visit(v) for k,v in value.items()}
            return value
        return visit(meta)


def manifest(folder):
    data = read(folder/"manifest.json")
    for name, expected in data["inputs"].items():
        assert sha(ROOT/name)==expected, name
    for name, expected in data["outputs"].items():
        assert sha(folder/name)==expected, name


def check(day, record, ratings):
    d = record["dispatch"]
    assert d["optimal"] and record["minimum_stage"]["optimal"]
    assert d["declared_integer_variables"]==0 and d["declared_binary_variables"]==0
    assert d["shed_mwh"]==0
    first = record["minimum_stage"]
    assert abs(first["clearing_objective"]-record["primary_optimum"]) < 1e-8
    assert abs(first["objective_bound"]-record["primary_optimum"]) < 1e-7
    lower = record.get("used_lower_bound_pu", .93)
    cap = record.get("used_q_capacity_mvar", .5)
    v = np.sqrt(d["voltage_sq"])
    assert v.min() >= lower-1e-6 and v.max()<=1.05+1e-6
    assert abs(v[:,0]-1).max()<1e-8
    ip, iq = np.zeros_like(day.active_load_mw), np.zeros_like(day.reactive_load_mvar)
    for unit in day.storage:
        name, bid = unit.name, day.bids[unit.name]
        c, p, e = d["charge"][name], d["discharge"][name], d["energy"][name]
        assert min(c.min(),p.min()) >= -1e-7
        assert (c-bid.charge_quantity_mw).max()<1e-7 and (p-bid.discharge_quantity_mw).max()<1e-7
        assert np.minimum(c,p).max()<1e-7
        assert abs(e[0]-.8)<1e-7 and e.min()>=.16-1e-7 and e.max()<=1.44+1e-7
        assert abs(np.diff(e)-.25*(.92*c-p/.92)).max()<1e-7
        ip[:,unit.bus] += p-c
    for g in day.generators:
        p, q = d["generation"][g.name], d["generator_q"][g.name]
        assert p.min()>=-1e-7 and (p-g.available_mw).max()<1e-7
        ip[:,g.bus] += p
        iq[:,g.bus] += q
        if g.name=="EXTERNAL33":
            assert q.min()>=-1e-7 and q.max()<=cap+1e-7
        else:
            active = d["discharge"][g.name[2:]]-d["charge"][g.name[2:]] if g.name.startswith("Q_") else p
            assert (active*active+q*q-ratings[g.name]**2).max()<1e-6
    rp, rq = ip-day.active_load_mw, iq-day.reactive_load_mvar
    rp[:,0] += d["pcc_mw"]
    rq[:,0] += d["qcc_mvar"]
    assert d["pcc_mw"].min()>=-2.5-1e-7
    errors=[]
    for l,(a,b) in enumerate(day.network.branches):
        p,q,i=d["branch_p"][:,l],d["branch_q"][:,l],d["current_sq"][:,l]
        r,x=day.network.r_mw_base[l],day.network.x_mw_base[l]
        rp[:,a]-=p
        rq[:,a]-=q
        rp[:,b]+=p-r*i
        rq[:,b]+=q-x*i
        assert i.min()>=-1e-7
        errors += [float(abs(d["voltage_sq"][:,a]*i-p*p-q*q).max()),
                   float(abs(d["voltage_sq"][:,b]-d["voltage_sq"][:,a]+2*(r*p+x*q)-(r*r+x*x)*i).max())]
    error=max(errors+[float(abs(rp).max()),float(abs(rq).max())])
    assert error<1e-6
    power=day.active_load_mw-ip+1j*(day.reactive_load_mvar-iq)
    voltage=np.ones_like(power, dtype=complex)
    for iteration in range(500):
        current=np.conj(power/voltage)
        branches=np.zeros((day.periods,32),dtype=complex)
        for l in reversed(range(32)):
            a,b=day.network.branches[l]
            branches[:,l]=current[:,b]
            current[:,a]+=branches[:,l]
        updated=np.ones_like(voltage)
        for l,(a,b) in enumerate(day.network.branches):
            updated[:,b]=updated[:,a]-complex(day.network.r_mw_base[l],day.network.x_mw_base[l])*branches[:,l]
        change=abs(updated-voltage).max()
        voltage=updated
        if change<1e-11:
            break
    assert change<1e-11
    ac_error=float(abs(abs(voltage)-v).max())
    assert ac_error<1e-5 and abs(current[:,0].real-d["pcc_mw"]).max()<1e-5
    t=int(v.min(axis=1).argmin())
    net=networks.case33bw()
    net.load.drop(net.load.index,inplace=True)
    for b in range(1,33):
        pp.create_load(net,b,p_mw=float(power[t,b].real),q_mvar=float(power[t,b].imag))
    pp.runpp(net,numba=False,tolerance_mva=1e-10,max_iteration=100)
    pp_error=float(abs(net.res_bus.vm_pu.to_numpy()-v[t]).max())
    assert net.converged and pp_error<1e-5
    return {"algebra_error_max":error,"all_96_ac_voltage_difference_max_pu":ac_error,
            "worst_period_pandapower_voltage_difference_max_pu":pp_error,"minimum_voltage_pu":float(v.min())}


def main():
    preserved={}
    for name in ["load_selection_2026-11-13","multi_user_load_2026-11-13","local_da_clearing_2026-11-13",
                 "historical_mapping_da_2026-11-13","candidate_q050_2026-11-13"]:
        for key,value in read(ROOT/"reports"/name/"delivery_manifest.json")["files"].items():
            value=value if isinstance(value,str) else value["sha256"]
            assert sha(ROOT/key)==value,key
            preserved[key]=value
    for folder in [TASK/"evidence",TASK/"conflict_checks",TASK/"linear_check"]:
        manifest(folder)
    base,rules,ratings,_,_=build_candidate_day()
    cases=dict(stress_cases(base))
    report=[]
    result=read(TASK/"evidence/summary.json")
    retries=read(TASK/"conflict_checks/summary.json")["cases"]
    for case in result["cases"]:
        label=case["case"]
        inputs=restore(TASK/"evidence"/label/"inputs")
        np.testing.assert_array_equal(inputs["day_p"],base.active_load_mw)
        np.testing.assert_array_equal(inputs["day_q"],base.reactive_load_mvar)
        for n,b in cases[label].bids.items():
            for k in b.__dataclass_fields__:
                np.testing.assert_array_equal(inputs["bids"][n][k],getattr(b,k))
        for mode,key in [("snapshot","snapshot_relaxation"),("unlimited_exchange","unlimited_exchange_relaxation")]:
            status=case[key]["status"]
            if status!="INFEASIBLE":
                status=next(r["status"] for r in retries if r["case"]==label and r["mode"]==mode)
            report.append({"case":label,"mode":mode,"final_status":status})
        for mode in ["voltage_lower","extra_q33"]:
            record=restore(TASK/"evidence"/label/mode/"result")
            assert not record["qualified_for_settlement"]
            if record.get("ac_validated_recovery"):
                report.append({"case":label,"mode":mode,**check(cases[label],record,ratings)})
            else:
                report.append({"case":label,"mode":mode,"recovery_qualified":False,
                               "minimum_status":record["minimum_stage"]["solver_status_name"]})
    folder=TASK/"linear_check"
    names=read(folder/"matrix_names.json")
    with np.load(folder/"matrix.npz",allow_pickle=False) as data:
        a,b=data["matrix"],data["rhs"]
        s=np.array(names["senses"])
        kwargs=dict(A_eq=a[s=='='],b_eq=b[s=='='],
                    A_ub=np.concatenate([a[s=='<'],-a[s=='>']],axis=0),
                    b_ub=np.concatenate([b[s=='<'],-b[s=='>']]),method="highs")
        infeasible=linprog(np.zeros(a.shape[1]),bounds=data["bounds"],**kwargs)
        recovered=linprog(data["objective"],bounds=data["relaxed_bounds"],**kwargs)
        assert infeasible.status==2 and recovered.success
        target=names["variables"].index("voltage_sq[0,31]")
        voltage=float(np.sqrt(recovered.x[target]))
        assert voltage<.93 and abs(voltage-read(folder/"result.json")["max_voltage_pu_without_lower_bound"])<1e-9
    final={"verdict":"PASS_DIAGNOSTIC_RECONCILIATION","frozen_unique_files_unchanged":len(preserved),
           "independent_linear_voltage_upper_bound_pu":voltage,
           "checks":report,"settlement_or_training_started":False,"verifier_sha256":sha(Path(__file__))}
    (TASK/"verification.json").write_text(json.dumps(final,indent=2)+'\n',encoding="utf-8")
    print(json.dumps(final))


if __name__=="__main__":
    main()
