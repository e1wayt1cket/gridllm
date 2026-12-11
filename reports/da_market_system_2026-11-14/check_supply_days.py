"""Verify the no-active-storage supply witness on every accepted load day."""

from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from da_market_data import MarketRules,load_day,zero_bids
from da_market_model import MarketModel,audit
from run_local_da import archive_result,write_json


def main():
    out=Path(__file__).parent/'supply_days'
    out.mkdir(exist_ok=False)
    summaries=[]
    rules=MarketRules(cone_form='rotated')
    for date in ['2022-12-18','2022-12-22','2022-12-25']:
        folder=out/date
        folder.mkdir()
        day,ratings,context,_=load_day(date,rules)
        day=zero_bids(day)
        model=MarketModel(day,ratings,rules,log_path=folder/'solver.log')
        try:
            result=model.solve()
        finally:
            model.close()
        checked=audit(day,ratings,rules,result) if result['optimal'] else {'passed':False}
        archive_result(folder/'result',{'dispatch':result,'audit':checked,'context':context})
        summaries.append({'date':date,'status':result['solver_status_name'],'physical_qualified':checked['passed']})
        write_json(out/'summary.json',summaries)
        print(summaries[-1],flush=True)


if __name__=='__main__':
    main()
