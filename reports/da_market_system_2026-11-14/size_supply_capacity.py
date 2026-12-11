"""Size the common reactive research candidate on the three accepted days."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from gurobipy import GRB

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from da_market_data import load_day,zero_bids,MarketRules
from da_market_model import MarketModel,audit
from run_local_da import archive_result,write_json


def main():
    out=Path(__file__).parent/'supply_capacity'
    out.mkdir(exist_ok=False)
    summaries=[]
    rules=MarketRules(cone_form='rotated')
    for date in ['2022-12-18','2022-12-22','2022-12-25']:
        folder=out/date
        folder.mkdir()
        day,ratings,_,_=load_day(date,rules)
        day=zero_bids(day)
        model=MarketModel(day,ratings,rules,log_path=folder/'solver.log')
        record={}
        try:
            m=model.model
            capacity=m.addVar(lb=0.,ub=3.5,name='total_capacitive_capacity_mvar')
            for t in range(day.periods):
                model.generator_q['EXTERNAL33'][t].UB=3.5
                m.addConstr(model.generator_q['EXTERNAL33'][t]<=capacity)
            m.setObjective(capacity/rules.objective_scale,GRB.MINIMIZE)
            m.Params.MIPGapAbs=1e-8/rules.objective_scale
            m.Params.MIPGap=1e-8
            first=model.solve()
            record['capacity_stage']=first
            if first['optimal']:
                optimum=float(capacity.X)
                record['minimum_capacity_mvar']=optimum
                m.addConstr(capacity<=optimum+1e-7)
                m.setObjective(model.market_objective/rules.objective_scale,GRB.MINIMIZE)
                m.Params.MIPGapAbs=.001/rules.objective_scale
                dispatch=model.solve()
                record['dispatch']=dispatch
                if dispatch['optimal']:
                    check_rules=replace(rules,external_q_capacity_mvar=optimum+1e-7)
                    check_day=replace(day,generators=tuple(replace(g,reactive_limit_mvar=optimum+1e-7)
                                 if g.name=='EXTERNAL33' else g for g in day.generators))
                    record['audit']=audit(check_day,ratings,check_rules,dispatch)
        finally:
            model.close()
        archive_result(folder/'result',record)
        summary={'date':date,'minimum_status':record['capacity_stage']['solver_status_name'],
                 'minimum_capacity_mvar':record.get('minimum_capacity_mvar'),
                 'recovery_qualified':record.get('audit',{}).get('passed',False)}
        summaries.append(summary)
        write_json(out/'summary.json',summaries)
        print(summary,flush=True)
    if all(r['recovery_qualified'] for r in summaries):
        value=float(np.ceil(max(r['minimum_capacity_mvar'] for r in summaries)/.05)*.05)
        write_json(out/'selected.json',{'capacity_mvar':value,'rule':'Maximum of three minimum capacities rounded upward to 0.05 MVAr',
                   'economic_results_used':False,'engineering_rating_qualified':False})


if __name__=='__main__':
    main()
