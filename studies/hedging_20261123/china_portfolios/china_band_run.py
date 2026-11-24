"""Replay the five registered China benchmarks and verify their common baseline."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import partial

import numpy as np
import pandas as pd

from china_band import METHODS, book
from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_pilot import intraday_window
from china_reentry_run import KEY, minute
from size_execution import prepared_books
from delta_bands import DATA
from split_policy import HERE


def save(frame, label):
    frame.to_csv(DATA/("china_band_"+label+".csv.gz"), index=False, compression={"method":"gzip","mtime":0})


def notices(cash):
    ann=defaultdict(list)
    rows=cash.equity.loc[cash.equity.disttyp.eq("CA")]
    prior=pd.to_datetime(rows.annodt.astype("Int64").astype(str),format="%Y%m%d",errors="coerce")
    for date,symbol,notice,value in zip(rows.index,rows.stkcd,prior,rows.amount):
        ann[symbol,date].append((notice,value))
    return ann


def run(year,check=False):
    source=inputs(year)
    cash=CashDistributions.load()
    coverage=pd.read_csv(HERE/"china_reentry_coverage.csv.gz").query("year==@year").set_index(KEY)
    old=pd.read_csv(HERE/f"china_reentry_windows_{year}.csv.gz").query("method=='daily'").set_index(KEY)
    keys=coverage.index[coverage.status.eq("complete")]
    if check:
        first=old.reset_index().query("adv_band=='high' and cap_band=='large' and names==50").signal.min()
        keys=keys[keys.get_level_values("signal")==first]
        keys=[(first,50,"high","large")]
    cache=source|dict(minute_reader=minute)
    ann=notices(cash)
    starts=sorted({x[0] for x in keys})
    windows,decisions=[],[]
    for e,cov,p in prepared_books(cash_inputs=True,fixed_signals=starts,**source):
        key=tuple(e[k] for k in KEY)
        if key not in keys:
            continue
        assert cash.reconcile(p)[0]=="complete"
        verify=None
        if check:
            from china_portfolios.china_band_checks import Audit
            verify=Audit(ann,e)
        rows,days=intraday_window(e,cov,p,cache,True,partial(book,announcements=ann,verifier=verify))
        if check:
            verify.finish(p,cache,cov,e)
        expected=old.loc[key]
        meta=dict(zip(KEY,key))|dict(year=year,phase=coverage.loc[key].phase)
        for r in rows:
            np.testing.assert_allclose([r[x] for x in ("daily_loss_bp","daily_fills","daily_rejected")],
                 [expected[x] for x in ("daily_loss_bp","daily_fills","daily_rejected")],atol=1e-8,rtol=0)
        windows.extend(meta|r for r in rows)
        decisions.extend(meta|r for r in days)
        if len(windows)%(40*len(METHODS))==0:
            print(year,len(windows)//len(METHODS),flush=True)
    if not check:
        assert len(windows)==len(old)*5 and len(decisions)==len(windows)*10
        save(pd.DataFrame(windows).sort_values(KEY+["method"]),f"windows_{year}")
        save(pd.DataFrame(decisions).sort_values(KEY+["method","k"]),f"decisions_{year}")
    return windows,decisions


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("year",type=int,choices=[2024,2025])
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    run(args.year,args.check)
