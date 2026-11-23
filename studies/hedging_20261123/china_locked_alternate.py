"""All-stock alternative tape for the full predeclared 121-date Shenzhen book."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache,partial
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests

from china_cash_distributions import CashDistributions
from china_forward_source_external import BASE,TUSHARE
from china_historical import inputs
from china_locked_eras import evaluate
from china_locked_minute_recovery import CACHE as MINUTE_CACHE, archive
from china_preclose_data import fetch_symbol
from china_preclose_pilot import MissingObservations,intraday_window
from provider_audit import OUT
from size_execution import FUNDS,matched_groups,prepared_books
from split_policy import HERE

CACHE=OUT/"china_locked_alternate"
CACHE.mkdir(exist_ok=True,parents=True)


@lru_cache(8)
def full_halts(year):
    daily_file=OUT/"china_historical_universe"/f"shenzhen_a_{year}.csv"
    assert hashlib.sha256(daily_file.read_bytes()).hexdigest()==json.loads(daily_file.with_suffix(".json").read_text())["sha256"]
    wrds=pd.read_csv(daily_file,dtype={"stkcd":str},usecols=["stkcd","trddt","filling","dnshrtrd"])
    wrds=wrds[wrds.filling.eq(1)&wrds.dnshrtrd.eq(0)]
    path=CACHE/f"suspend_{year}.parquet"
    url=BASE+TUSHARE+f"quotes/suspend/year={year}/suspend_{year}.parquet"
    if not path.exists():
        r=requests.get(url,timeout=(10,45))
        r.raise_for_status()
        with NamedTemporaryFile(dir=CACHE,delete=False) as f:
            f.write(r.content)
        Path(f.name).replace(path)
    events=pd.read_parquet(path)
    events=events[events.ts_code.str.endswith(".SZ")&events.suspend_type.eq("S")&events.suspend_timing.isna()]
    local=set(zip(wrds.stkcd,pd.to_datetime(wrds.trddt)))
    vendor=set(zip(events.ts_code.str[:6],pd.to_datetime(events.trade_date,format="%Y%m%d")))
    return local&vendor


@lru_cache(1200)
def compact(code,year):
    # Projection is regenerated if the pinned source bytes or extraction code changes.
    tag=hashlib.sha256((HERE/"china_locked_minute_recovery.py").read_bytes()).hexdigest()[:10]
    folder=CACHE/tag/str(year)
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/(code+".parquet")
    if not file.is_file():
        marks,recent=archive(code,year)
        meta=json.loads((MINUTE_CACHE/str(year)/(code+".json")).read_text())
        assert len(meta["sha256"])==64
        both=pd.concat([marks.assign(recent=False),recent.assign(recent=True)],ignore_index=True)
        with NamedTemporaryFile(dir=folder,delete=False) as stage:
            both.to_parquet(stage.name,index=False)
        Path(stage.name).replace(file)
    df=pd.read_parquet(file)
    return df[~df.recent].drop(columns="recent"),df[df.recent].drop(columns="recent")


def augment_source(path,source):
    raw=source["panels"][6]
    prior=raw.index[raw.index<=path.dates[0]][-120:]
    all_days=prior.union(path.dates)
    years=sorted(set(all_days.year))
    def stock(code):
        tables=[compact(code,y) for y in years]
        return code,tuple(pd.concat(parts,ignore_index=True) for parts in zip(*tables))
    with ThreadPoolExecutor(4) as pool:
        stocks=dict(pool.map(stock,path.members))
    def reader(code,last_trade=False):
        return fetch_symbol(code,last_trade) if code in FUNDS else (code,stocks[code][int(last_trade)])
    halts=pd.DataFrame(False,index=path.dates,columns=path.members+FUNDS)
    # Confirmed full-day halt + CSMAR no trades + last raw mark unchanged. An absent archive
    # close without all three conditions still fails the normal engine's valuation test.
    verified=set().union(*(full_halts(y) for y in set(path.dates.year)))
    prev=raw.ffill().shift().loc[path.dates,path.members]
    for code in path.members:
        for day in path.dates:
            if (code,day) in verified and abs(raw.at[day,code]-prev.at[day,code])<.005:
                halts.at[day,code]=True
    return source|dict(minute_reader=reader,known_halts=halts,valuation_close=raw)


def main(year):
    ordinary=pd.read_csv(HERE/f"china_locked_eras_{year}.csv.gz").query(
        "names==50 and adv_band=='high' and cap_band=='large' and status in ['complete','minute source lacks a frozen security']")
    recorded=CACHE/"ordinary"/str(year)
    recorded.mkdir(parents=True,exist_ok=True)
    records=[]
    source=inputs(year)
    cash=CashDistributions.load()
    def group(a,c,d):
        return (g for g in matched_groups(a,c,d) if g[:3]==("high","large",50))
    for e,cov,p in prepared_books(cash_inputs=True,group_builder=group,fixed_signals=sorted(ordinary.signal),**source):
        out={k:e[k] for k in ("signal","names","adv_band","cap_band")}
        old=ordinary[ordinary.signal.eq(e["signal"])].iloc[0]
        out.update(method=old.method,phase=old.phase,year=year,initial_status=old.status)
        assert cash.reconcile(p)[0]=="complete"
        try:
            run_source=augment_source(p,source)
            out["documented_halt_cells"]=int(run_source["known_halts"].sum().sum())
            out.update(intraday_window(e,cov,p,run_source,True,partial(evaluate,method=old.method)),status="complete")
        except MissingObservations as exc:
            out.update(status=str(exc))
        except requests.HTTPError as exc:
            if exc.response.status_code!=404:raise
            out.update(status="source lacks security-year: "+exc.response.url.split("?")[0].split("/")[-1])
        records.append(out)
        print(year,e["signal"],out["status"],out.get("net_gain_bp"),flush=True)
        pd.DataFrame(records).to_csv(recorded/"partial.csv",index=False)
    assert len(records)==len(ordinary)
    pd.DataFrame(records).to_csv(HERE/f"china_alt_ordinary_{year}.csv",index=False)


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("years",type=int,nargs="+")
    for choice in cli.parse_args().years:
        main(choice)
