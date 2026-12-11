"""Reproduce reference qualification using the first physically valid expression."""

from pathlib import Path
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
from da_market_data import MarketRules,load_day
from da_market_pricing import qualify_prices
from run_local_da import archive_result,write_json


def restore(path):
    meta=json.loads(path.with_suffix('.json').read_text())
    with np.load(path.with_suffix('.npz'),allow_pickle=False) as archive:
        def visit(v):
            if isinstance(v,dict):
                if "npz_key" in v:
                    return archive[v["npz_key"]].copy()
                return {k:visit(x) for k,x in v.items()}
            return v
        return visit(meta)


def main():
    task=Path(__file__).resolve().parent
    out=task/'reference_prices'
    out.mkdir(exist_ok=False)
    rules=MarketRules(cone_form='rotated')
    day,ratings,_,_=load_day(rules=rules)
    dispatch=restore(task/'pricing_forms/dispatch')
    result=qualify_prices(day,ratings,rules,dispatch,folder=out)
    archive_result(out/'result',result)
    summary={k:v for k,v in result.items() if k not in {'dispatch','pricing','idle_alternative'}}
    write_json(out/'summary.json',summary)
    print(json.dumps(summary))


if __name__=='__main__':
    main()
