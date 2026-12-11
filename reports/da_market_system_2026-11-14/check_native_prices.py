"""Check native conic reference prices against the frozen exact dispatch."""

from pathlib import Path

from check_reference_prices import ROOT,restore
from da_market_data import MarketRules,load_day
from da_market_pricing import qualify_prices
from run_local_da import archive_result,write_json


def main():
    task=Path(__file__).resolve().parent
    out=task/'native_reference_prices'
    out.mkdir(exist_ok=False)
    rules=MarketRules(cone_form='rotated')
    day,ratings,_,_=load_day(rules=rules)
    dispatch=restore(task/'pricing_forms/dispatch')
    result=qualify_prices(day,ratings,rules,dispatch,folder=out)
    archive_result(out/'result',result)
    summary={k:v for k,v in result.items() if k not in {'dispatch','pricing','idle_alternative'}}
    write_json(out/'summary.json',summary)
    print({k:summary.get(k) for k in ['qualified_for_settlement','price_qualification','idle_direction_stable','failure']})


if __name__=='__main__':
    main()
