"""Reverify all accepted days under the single declared common capacity."""

from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from da_market_data import load_day
from da_market_config import default_rules
from da_market import supply_witness
from run_local_da import archive_result,write_json


def main():
    out=Path(__file__).parent/'unified_supply'
    out.mkdir(exist_ok=False)
    rules=default_rules()
    summaries=[]
    for date in ['2022-12-18','2022-12-22','2022-12-25']:
        folder=out/date
        folder.mkdir()
        day,ratings,_,_=load_day(date,rules)
        result=supply_witness(day,ratings,rules,folder=folder)
        archive_result(folder/'result',result)
        summaries.append({'date':date,'qualified':result['qualified'],
                          'status':result['dispatch']['solver_status_name'],'capacity_mvar':rules.external_q_capacity_mvar})
        write_json(out/'summary.json',summaries)
        print(summaries[-1],flush=True)


if __name__=='__main__':
    main()
