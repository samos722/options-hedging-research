"""Run the registered Shenzhen experiment and retain aggregate and compressed paired outputs."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import hashlib
import json

import numpy as np
import pandas as pd

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_data import fetch_symbol
from china_preclose_pilot import intraday_window
from china_reentry import run_book
from conditional_tail_policy import top_mean
from provider_audit import OUT
from size_execution import prepared_books
from split_policy import HERE

KEY=['signal','names','adv_band','cap_band']
GROUP=['names','adv_band','cap_band','method']


@lru_cache(1250)
def minute(code,last_trade=False):
    return fetch_symbol(code,last_trade)


@lru_cache(1250)
def volumes(code):
    return minute(code)[1].set_index('timestamp').volume


def save(frame,label):
    frame.to_csv(HERE/('china_reentry_'+label+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})


def folder():
    digest=hashlib.sha256()
    for f in ['china_reentry_protocol.md','china_reentry.py','china_reentry_run.py','china_preclose_pilot.py',
              'size_execution.py','china_transfer_lots.py','china_preclose_data.py','paired_orders.py','china_historical.py']:
        digest.update((HERE/f).read_bytes())
    result=OUT/'china_reentry'/digest.hexdigest()[:16]
    result.mkdir(parents=True,exist_ok=True)
    return result


def annual(year,limit=None,*,book_runner=run_book,checkpoint_dir=None,prefix="china_reentry",method_count=3):
    source=inputs(year)
    source_with_reader=source|dict(minute_reader=minute,volume_at=lambda code,ts:volumes(code).reindex(ts).to_numpy())
    cash=CashDistributions.load()
    announce=defaultdict(list)
    records=cash.equity[cash.equity.disttyp.eq('CA')]
    notices=pd.to_datetime(records.annodt.astype('Int64').astype(str),format='%Y%m%d',errors='coerce')
    for (day,row),notice in zip(records.iterrows(),notices):
        announce[(row.stkcd,day)].append((notice,row.amount))
    coverage=pd.read_csv(HERE/f'china_intraday_styles_{year}_coverage.csv').set_index(KEY)
    reference=pd.read_csv(HERE/f'china_intraday_styles_{year}_windows.csv.gz').query("method=='forced'").set_index(KEY)
    root=folder() if checkpoint_dir is None else checkpoint_dir
    root.mkdir(parents=True,exist_ok=True)
    out_w,out_d=[],[]
    starts=sorted(coverage.index.unique('signal'))
    for e,cov,path in prepared_books(cash_inputs=True,fixed_signals=starts,**source):
        key=tuple(e[k] for k in KEY)
        meta=coverage.loc[key].to_dict()|dict(zip(KEY,key))
        if meta['status']!='complete':
            continue
        checkpoint=root/('_'.join(map(str,key))+'.json')
        if checkpoint.is_file():
            ws,ds=json.loads(checkpoint.read_text())
        else:
            assert cash.reconcile(path)[0]=='complete'
            verify=e['signal']==starts[0]
            call=lambda e,c,p,sc,r,ex,tax:book_runner(e,c,p,source_with_reader,announce,sc,r,ex,tax,check_future=verify)
            ws,ds=intraday_window(e,cov,path,source_with_reader,True,call)
            for row in ws:row['terminal']=str(path.dates[-1].date())
            expected=reference.loc[key]
            for row in ws:
                np.testing.assert_allclose([row['daily_loss_bp'],row['daily_fills'],row['daily_rejected']],
                    [expected['daily_loss_bp'],expected['daily_fills'],expected['daily_rejected']],rtol=0,atol=1e-8)
            staged=checkpoint.with_suffix('.tmp')
            staged.write_text(json.dumps([ws,ds],default=lambda v:v.item(),allow_nan=False))
            staged.replace(checkpoint)
        out_w.extend(meta|w for w in ws)
        out_d.extend(meta|d for d in ds)
        if len(out_w)%(8*method_count)==0:
            print(year,len(out_w)//method_count,'/',len(reference),flush=True)
        if limit and len(out_w)>=method_count*limit:
            break
    if not limit:
        w=pd.DataFrame(out_w); d=pd.DataFrame(out_d)
        assert len(w)==method_count*len(reference) and len(d)==10*(method_count-1)*len(reference)
        assert not w.duplicated(KEY+['method']).any() and not d.duplicated(KEY+['method','k']).any()
        for frame,label,keys in ((w,"windows",KEY+["method"]),(d,"decisions",KEY+["method","k"])):
            frame.sort_values(keys).to_csv(HERE/f"{prefix}_{label}_{year}.csv.gz",index=False,
                                           compression={"method":"gzip","mtime":0})
    return pd.DataFrame(out_w),pd.DataFrame(out_d)


def summary():
    windows=pd.concat([pd.read_csv(HERE/f'china_reentry_windows_{y}.csv.gz') for y in (2024,2025)])
    decisions=pd.concat([pd.read_csv(HERE/f'china_reentry_decisions_{y}.csv.gz') for y in (2024,2025)])
    original=pd.concat([pd.read_csv(HERE/f'china_intraday_styles_{y}_coverage.csv') for y in (2024,2025)])
    save(original,'coverage')
    result=[]
    for scope,y in [('pooled',None),('2024',2024),('2025',2025)]:
        w=windows if y is None else windows[windows.year.eq(y)]
        ds=decisions if y is None else decisions[decisions.year.eq(y)]
        cov=original if y is None else original[original.year.eq(y)]
        for key,g in w.groupby(GROUP):
            n,adv,cap,method=key
            obs=ds[ds.names.eq(n)&ds.adv_band.eq(adv)&ds.cap_band.eq(cap)&ds.method.eq(method)]
            taken=obs[obs.action.ne('daily')]
            es=top_mean(g[['daily_loss_bp','alt_loss_bp']].to_numpy().T)
            out=dict(scope=scope,**dict(zip(GROUP,key)),scheduled=len(cov.query('names==@n and adv_band==@adv and cap_band==@cap')),
                 windows=len(g),net_bp=g.net_gain_bp.mean(),cost_bp=g.cost_saved_bp.mean(),gross_bp=-g.D_bp.mean(),
                 daily_es95_bp=es[0],candidate_es95_bp=es[1],es_change_bp=es[1]-es[0],worst_relative_bp=g.net_gain_bp.min(),
                 positive_windows=int(g.net_gain_bp.gt(1e-8).sum()),negative_windows=int(g.net_gain_bp.lt(-1e-8).sum()),
                 daily_fills=g.daily_fills.mean(),candidate_fills=g.alt_fills.mean(),
                 real_rejected=int(g.alt_rejected.sum()),daily_rejected=int(g.daily_rejected.sum()),
                 opportunities=int(obs.kind.eq('opportunity').sum()),adoptions=len(taken),
                 catchup_days=int(obs.kind.eq('catchup').sum()),actual_unmatched_next=int(taken.matched_next_after.eq(False).sum()),
                 real_negative_blocks=int(taken.actual_two_close_gain_bp.lt(-1e-8).sum()),
                 worst_block_bp=taken.actual_two_close_gain_bp.min(),max_gap_bp=obs.gap_after_bp.max(),
                 end_unmatched=int(g.terminal_inventory_gap_bp.fillna(0).gt(1e-8).sum()),
                 expected_adverse_blocks=int(taken.local_worst_bp.lt(-1e-8).sum()),
                 candidate_checks=int(obs.menu.sum()),mean_es_pass=int(obs.mean_es_pass.sum()),
                 mean_es_reachable=int(obs.mean_es_reachable.sum()),strict_pass=int(obs.strict_pass.sum()),
                 minimum_history=int(obs.scenarios.min()) if len(obs) else None)
            for column in ['commission_saved_bp','spread_saved_bp','impact_saved_bp','stamp_tax_saved_bp','funding_saved_bp']:
                out[column]=g[column].fillna(0).mean()
            result.append(out)
    pd.DataFrame(result).to_csv(HERE/'china_reentry_summary.csv',index=False)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=['2024','2025','summary'])
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.action=='summary':
        summary()
    else:
        annual(int(args.action),args.limit)
