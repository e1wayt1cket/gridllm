"""CLI for versioned independent day-ahead clearing and bid-file evaluation."""

import argparse
from dataclasses import asdict
from pathlib import Path

from da_market import clear_market_day,stress_cases
from da_market_data import load_day,MarketRules,MECHANISM_VERSION,read_bids,source_fingerprint
from da_market_config import default_rules
from run_local_da import ROOT,archive_result,write_json,sha


def save_day(folder,day,ratings,context,mapping,rules):
    archive_result(folder/'inputs',{'active_load_mw':day.active_load_mw,'reactive_load_mvar':day.reactive_load_mvar,
        'external_price_cny_mwh':day.external_price_cny_mwh,'branch_r':day.network.r_mw_base,
        'branch_x':day.network.x_mw_base,'available':{g.name:g.available_mw for g in day.generators},
        'bids':{n:{k:getattr(b,k) for k in b.__dataclass_fields__} for n,b in day.bids.items()}})
    write_json(folder/'context.json',context)
    write_json(folder/'mapping.json',mapping)
    write_json(folder/'rules.json',asdict(rules))
    write_json(folder/'ratings.json',ratings)


def compact(label,date,result):
    summary={'case':label,'date':date,'mechanism_version':MECHANISM_VERSION,'status':result['status'],
             'qualified_for_settlement':result['qualified_for_settlement'],
             'price_qualification':result['price_qualification'],'failure':result.get('failure')}
    dispatch=result.get('dispatch',{})
    if dispatch.get('optimal'):
        import numpy as np
        summary.update(voltage_min_pu=float(np.sqrt(dispatch['voltage_sq']).min()),
                       voltage_max_pu=float(np.sqrt(dispatch['voltage_sq']).max()),
                       pcc_peak_mw=float(dispatch['pcc_mw'].max()),
                       external_q_peak_mvar=float(dispatch['generator_q'].get('EXTERNAL33',np.zeros(1)).max()),
                       clearing_objective_cny=dispatch['clearing_objective'])
    if 'settlement' in result:
        summary['payoffs_cny']={n:v['economic_payoff_cny'] for n,v in result['settlement']['units'].items()}
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date',default='2022-12-22')
    parser.add_argument('--output',required=True)
    parser.add_argument('--bids',type=Path)
    parser.add_argument('--suite',action='store_true')
    parser.add_argument('--physical-only',action='store_true')
    args=parser.parse_args(argv)
    output=Path(args.output).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError('Output must stay within the repository')
    if args.suite and args.bids:
        raise ValueError('A suite and a custom bid file cannot be combined')
    rules=default_rules()
    dates=['2022-12-18','2022-12-22','2022-12-25'] if args.suite else [args.date]
    output.mkdir(parents=True,exist_ok=False)
    summaries=[]
    for date in dates:
        day,ratings,context,mapping=load_day(date,rules)
        cases=stress_cases(day) if args.suite else [('custom' if args.bids else 'reference',read_bids(day,args.bids) if args.bids else day)]
        for label,case in cases:
            folder=output/date/label
            folder.mkdir(parents=True)
            save_day(folder,case,ratings,context,mapping,rules)
            result=clear_market_day(case,ratings,rules=rules,folder=folder,price_checks=not args.physical_only)
            archive_result(folder/'result',result)
            summary=compact(label,date,result)
            write_json(folder/'summary.json',summary)
            if 'settlement' in result:
                write_json(folder/'settlement.json',result['settlement'])
            summaries.append(summary)
            write_json(output/'summary.json',{'mechanism_version':MECHANISM_VERSION,'cases':summaries,
                       'complete':False,'training_started':False})
            print(summary,flush=True)
            if result['status'] not in {'SETTLED','PHYSICAL_ONLY'}:
                write_json(output/'stopped.json',{'case':label,'date':date,'status':result['status'],
                           'reason':'Required gate failed; no further expansion'})
                break
        else:
            continue
        break
    expected=len(dates)*(len(stress_cases(day)) if args.suite else 1)
    complete=len(summaries)==expected and all(r['status'] in {'SETTLED','PHYSICAL_ONLY'} for r in summaries)
    write_json(output/'summary.json',{'mechanism_version':MECHANISM_VERSION,'cases':summaries,
               'complete':complete,'training_started':False,'formal_jiangsu_compliance':False})
    names=['da_market.py','da_market_data.py','da_market_model.py','da_market_pricing.py',
           'da_market_cutting.py','da_market_conic.py','da_market_settlement.py','run_da_market.py']
    inputs={str((ROOT/'src'/n).relative_to(ROOT)):sha(ROOT/'src'/n) for n in names}
    inputs.update(source_fingerprint())
    inputs['config/independent_da.json']=sha(ROOT/'config/independent_da.json')
    inputs['src/da_market_config.py']=sha(ROOT/'src/da_market_config.py')
    if args.bids:
        inputs[str(args.bids.resolve())]=sha(args.bids.resolve())
    write_json(output/'manifest.json',{'inputs':inputs,
               'outputs':{str(p.relative_to(output)):sha(p) for p in output.rglob('*') if p.is_file()}})
    return 0 if complete else 2


if __name__=='__main__':
    raise SystemExit(main())
