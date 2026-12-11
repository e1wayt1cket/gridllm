"""Compare predeclared equivalent numerical forms on the frozen reference day."""

from dataclasses import replace
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from da_market_data import load_day, MarketRules
from da_market_model import MarketModel, audit
from local_da_clearing import choose_directions
from run_local_da import archive_result,write_json,sha


def main():
    task=Path(__file__).resolve().parent
    out=task/"pricing_forms"
    out.mkdir(exist_ok=False)
    rules=MarketRules()
    day,ratings,context,_=load_day(rules=rules)
    write_json(out/"context.json",context)
    model=MarketModel(day,ratings,rules,log_path=out/"dispatch.log")
    try:
        dispatch=model.solve()
    finally:
        model.close()
    archive_result(out/"dispatch",dispatch)
    checked=audit(day,ratings,rules,dispatch) if dispatch["optimal"] else {"passed":False}
    write_json(out/"dispatch_audit.json",checked)
    assert checked["passed"],checked
    directions,_=choose_directions(dispatch)
    summaries=[]
    for number,(form,scale) in enumerate([("rotated",100.),("standard",1.),("standard",100.)],1):
        run_rules=replace(rules,cone_form=form,objective_scale=scale)
        folder=out/f"form{number}"
        folder.mkdir()
        model=MarketModel(day,ratings,run_rules,exact=False,directions=directions,log_path=folder/"solver.log")
        try:
            result=model.solve(prices=True)
        finally:
            model.close()
        record={"result":result,"rules":run_rules.__dict__}
        if result.get("optimal"):
            record["audit"]=audit(day,ratings,run_rules,result)
            record["objective_difference_cny"]=abs(result["clearing_objective"]-dispatch["clearing_objective"])
        archive_result(folder/"result",record)
        compact={"form":form,"scale":scale,"status":result["solver_status_name"],
                 "prices_available":"lmp_cny_mwh" in result,"audit":record.get("audit"),
                 "objective_difference_cny":record.get("objective_difference_cny")}
        summaries.append(compact)
        write_json(out/"summary.json",summaries)
        print(compact,flush=True)
    inputs=[Path(__file__),ROOT/"src/da_market_data.py",ROOT/"src/da_market_model.py",
            ROOT/"docs/2026-11-14-da-market-system-spec.md"]
    write_json(out/"manifest.json",{"inputs":{str(p.relative_to(ROOT)):sha(p) for p in inputs},
               "outputs":{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()}})


if __name__=="__main__":
    main()
