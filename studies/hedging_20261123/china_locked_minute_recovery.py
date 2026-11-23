"""Replay missing historical stock codes and preselected whole-book minute-source controls."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import hashlib
import json
from tempfile import NamedTemporaryFile
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_locked_eras import evaluate
from china_preclose_data import fetch_symbol
from china_preclose_pilot import intraday_window, MissingObservations
from provider_audit import OUT
from size_execution import FUNDS, matched_groups, prepared_books
from split_policy import HERE

REV="612b87db29be8cfef84e589b25d2920d1385e195"
BASE=f"https://huggingface.co/datasets/yuanbosz/a-share-minute-bars/resolve/{REV}"
CACHE=OUT/"china_locked_sources"/REV
OLD_CODES={"000043","300114"}


@lru_cache(2500)
def archive(code,year):
    folder=CACHE/str(year)
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(code+".parquet")
    meta=file.with_suffix(".json")
    url=f"{BASE}/tables/minute_bars/year={year}/archive-SZ.{code}.parquet?download=true"
    if not file.exists() or not meta.exists():
        for attempt in range(4):
            try:
                response=requests.get(url,timeout=(10,60))
                response.raise_for_status()
                break
            except requests.RequestException as error:
                if getattr(error.response,"status_code",None)==404 or attempt==3:
                    raise
                sleep(2**attempt)
        payload=response.content
        sha=hashlib.sha256(payload).hexdigest()
        head=response.history[0].headers.get("x-linked-etag","").strip('"') if response.history else ""
        if len(head)==64 and sha!=head:
            raise ValueError("Published source digest differs for "+url)
        with NamedTemporaryFile(dir=folder,delete=False) as staged:
            staged.write(payload)
        Path(staged.name).replace(file)
        meta.write_text(json.dumps(dict(url=url,sha256=sha,published_sha256=head)))
    info=json.loads(meta.read_text())
    assert info["url"]==url and hashlib.sha256(file.read_bytes()).hexdigest()==info["sha256"]
    columns=["trade_date","symbol","minute","close","volume_source","bar_type","trade_time_timezone"]
    parts=[]
    for batch in pq.ParquetFile(file).iter_batches(columns=columns):
        f=batch.to_pandas()
        assert f.symbol.eq("SZ."+code).all() and f.bar_type.eq("ohlc").all() and f.trade_time_timezone.eq("Asia/Shanghai").all()
        m=f.minute.astype(str).str.zfill(4)
        take=m.between("1400","1430") | m.eq("1500")
        f=f.loc[take]
        stamp=pd.to_datetime(f.trade_date.astype(str)+" "+m[take],format="%Y-%m-%d %H%M")
        parts.append(pd.DataFrame(dict(timestamp=stamp,close=f.close.astype(float),volume=f.volume_source.astype(float))))
    all_bars=pd.concat(parts,ignore_index=True).sort_values("timestamp")
    assert all_bars.timestamp.is_unique and all_bars.volume.ge(0).all()
    clock=all_bars.timestamp.dt.strftime("%H%M")
    marks=all_bars[clock.isin(["1430","1500"])]
    recent=all_bars[clock.le("1430")&all_bars.volume.gt(0)&all_bars.close.gt(0)]
    recent=recent.groupby(recent.timestamp.dt.normalize()).tail(1)
    return marks,recent


def documented_halts(path,source):
    # SZSE December 2021 suspension register and the issuer's Dec 20 notice.
    # Only this independently documented interval can use the previous close.
    if str(path.dates[0].date())!="2021-12-16":
        return {}
    code="002683"
    assert code in path.members
    dates=path.dates[path.dates>=pd.Timestamp("2021-12-20")]
    daily=pd.read_csv(OUT/"china_historical_universe/shenzhen_a_2021.csv",dtype={"stkcd":str},
                      usecols=["stkcd","trddt","filling","dnshrtrd","clsprc"])
    daily=daily[daily.stkcd.eq(code)].set_index(pd.to_datetime(daily.loc[daily.stkcd.eq(code),"trddt"]))
    observed=daily.loc[dates]
    assert len(dates)==9 and observed.filling.eq(1).all() and observed.dnshrtrd.eq(0).all()
    assert observed.clsprc.eq(daily.at[pd.Timestamp("2021-12-17"),"clsprc"]).all()
    values=source["panels"][6]
    masks=pd.DataFrame(False,index=path.dates,columns=path.members+FUNDS)
    masks.loc[dates,code]=True
    return dict(known_halts=masks,valuation_close=values)


def replay(mode):
    cash=CashDistributions.load()
    result=[]
    for year in range(2019,2024):
        old=pd.read_csv(HERE/f"china_locked_eras_{year}.csv.gz").query("names==50 and adv_band=='high' and cap_band=='large'").set_index("signal")
        if mode=="missing":
            chosen=old.index[old.status.eq("minute source lacks a frozen security")]
        else:
            available=old.index[old.status.eq("complete")].sort_values()
            chosen=available[[0,-1]]
        if not len(chosen):
            continue
        data=inputs(year)
        def group(a,c,d):
            return (g for g in matched_groups(a,c,d) if g[:3]==("high","large",50))
        for e,cov,p in prepared_books(cash_inputs=True,group_builder=group,fixed_signals=sorted(chosen),**data):
            day=e["signal"]
            original=old.loc[day]
            assert p is not None and cash.reconcile(p)[0]=="complete"
            raw=data["panels"][6]
            prior=raw.index[raw.index<=p.dates[0]][-120:]
            dates=prior.union(p.dates)
            years=sorted(set(dates.year))
            replacement=set(p.members) if mode=="controls" else OLD_CODES.intersection(p.members)
            assert len(replacement)==(50 if mode=="controls" else 1)
            def reader(code,last_trade=False):
                if code not in replacement:
                    return fetch_symbol(code,last_trade)
                return code,pd.concat([archive(code,y)[int(last_trade)] for y in years],ignore_index=True)
            out=dict(signal=day,year=year,names=50,adv_band="high",cap_band="large",phase=original.phase,
                     method=original.method,original_status=original.status,substituted=len(replacement),
                     symbols="whole stock book" if mode=="controls" else ",".join(sorted(replacement)))
            try:
                verified=[]
                pre_ticks=[]
                with ThreadPoolExecutor(5) as pool:
                    sources=dict(pool.map(reader,sorted(replacement)))
                for code,frame in sources.items():
                    df=frame.set_index("timestamp")
                    at=df.close.reindex(dates+pd.Timedelta(hours=15)).to_numpy()
                    base=raw.loc[dates,code].to_numpy()
                    finite=np.isfinite(at)&np.isfinite(base)
                    verified.append((int(finite.sum()),int((abs(at[finite]-base[finite])<.005).sum())))
                    if mode=="controls":
                        stamps=dates+pd.Timedelta(hours=14,minutes=30)
                        other=fetch_symbol(code)[1].set_index("timestamp")
                        l=df.reindex(stamps)
                        r=other.reindex(stamps)
                        mask=l.volume.gt(0)&r.volume.gt(0)
                        pre_ticks.extend(((l.close[mask]-r.close[mask]).abs()/.01).tolist())
                if pre_ticks:
                    ticks=np.array(pre_ticks)
                    out.update(signal_n=len(ticks),signal_same=int((ticks<.5).sum()),
                               signal_ticks_p99=np.quantile(ticks,.99))
                count,matched=np.sum(verified,axis=0)
                out.update(close_comparisons=count,close_matches=matched)
                # The scenario builder filters nonmatching historic dates across the entire book.
                # Every evaluation-date closing mark must pass the exact-tick check.
                extra=documented_halts(p,data) if mode=="controls" else {}
                out["documented_halt_cells"]=int(extra["known_halts"].sum().sum()) if extra else 0
                result_window=intraday_window(e,cov,p,data|extra|dict(minute_reader=reader),True,partial(evaluate,method=original.method))
                out.update(result_window,status="complete")
            except MissingObservations as exc:
                out.update(status=str(exc))
            except requests.HTTPError as exc:
                if exc.response.status_code!=404:
                    raise
                out.update(status="archive lacks required code-year: "+exc.response.url.split("?")[0].split("/")[-1])
            if mode=="controls":
                out.update(original_gain_bp=original.net_gain_bp,original_daily_loss_bp=original.daily_loss_bp,
                           original_alt_loss_bp=original.alt_loss_bp)
            result.append(out)
            pd.DataFrame(result).to_csv(HERE/f"china_locked_minute_{mode}.csv",index=False)
            print(mode,day,out["status"],out.get("net_gain_bp"),flush=True)
    assert len(result)==(7 if mode=="missing" else 10)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=["missing","controls"])
    replay(parser.parse_args().mode)
