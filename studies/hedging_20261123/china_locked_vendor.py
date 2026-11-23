"""Direct unadjusted BaoStock 30-minute replay of the two source-sensitive frozen books."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import importlib.metadata
import json
import socket
import sys

import numpy as np
import pandas as pd
from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_locked_eras import evaluate
from china_locked_minute_recovery import archive
from china_preclose_data import fetch_symbol
from china_preclose_pilot import intraday_window, MissingObservations
from provider_audit import OUT
from size_execution import FUNDS,matched_groups,prepared_books
from split_policy import HERE

ROOT=OUT/"china_locked_sources"
FIELDS="date,time,code,open,high,low,close,volume,amount,adjustflag"


def connect():
    wheel=ROOT/"baostock-0.9.4-py3-none-any.whl"
    if wheel.is_file():
        sys.path.insert(0,str(wheel))
    import baostock
    assert importlib.metadata.version("baostock")=="0.9.4"
    socket.setdefaulttimeout(12)
    login=baostock.login()
    if login.error_code!="0":
        raise ConnectionError(login.error_msg)


def download(job):
    code,start,end=job
    local=ROOT/"baostock"/(start+"_"+end)
    local.mkdir(parents=True,exist_ok=True)
    p=local/(code+".csv")
    manifest=p.with_suffix(".json")
    if not p.is_file() or not manifest.is_file():
        import baostock as bs
        r=bs.query_history_k_data_plus("sz."+code,FIELDS,start_date=start,end_date=end,frequency="30",adjustflag="3")
        if r.error_code!="0":
            raise ConnectionError(r.error_msg)
        df=r.get_data()
        if df.empty:
            return code,None
        assert df.code.eq("sz."+code).all() and df.adjustflag.eq("3").all()
        stage=p.with_suffix(".tmp")
        df.to_csv(stage,index=False)
        stage.replace(p)
        manifest.write_text(json.dumps(dict(host="public-api.baostock.com",package="0.9.4",code="sz."+code,
            fields=FIELDS,frequency="30",adjustflag=3,from_date=start,to_date=end,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(manifest.read_text())["sha256"]
    df=pd.read_csv(p,dtype={"time":str})
    t=pd.to_datetime(df.time,format="%Y%m%d%H%M%S%f")
    assert t.is_unique and t.dt.normalize().eq(pd.to_datetime(df.date)).all()
    return code,pd.DataFrame(dict(timestamp=t,close=df.close,volume=df.volume))


def main():
    control=pd.read_csv(HERE/"china_locked_minute_controls.csv").query("status=='complete'")
    changed=control[abs(control.net_gain_bp-control.original_gain_bp)>1e-7]
    assert set(changed.signal)=={"2020-12-21","2022-12-27"}
    result=[]
    distributions=CashDistributions.load()
    with ProcessPoolExecutor(3,initializer=connect) as pool:
        for row in changed.itertuples():
            src=inputs(row.year)
            def group(a,c,d):
                return (g for g in matched_groups(a,c,d) if g[:3]==("high","large",50))
            e,cov,p=next(prepared_books(cash_inputs=True,group_builder=group,fixed_signals=[row.signal],**src))
            assert distributions.reconcile(p)[0]=="complete"
            raw=src["panels"][6]
            days=raw.index[raw.index<=p.dates[0]][-120:].union(p.dates)
            start,end=str(days[0].date()),str(days[-1].date())
            bars=dict(pool.map(download,[(code,start,end) for code in p.members]))
            summary=dict(signal=row.signal,original_gain_bp=row.original_gain_bp,alternate_gain_bp=row.net_gain_bp,
                         original_daily_bp=row.original_daily_loss_bp,alternate_daily_bp=row.daily_loss_bp,
                         original_candidate_bp=row.original_alt_loss_bp,alternate_candidate_bp=row.alt_loss_bp,
                         returned_names=sum(frame is not None for frame in bars.values()),requested_names=len(p.members))
            if summary["returned_names"]<len(p.members):
                summary.update(status="missing direct vendor coverage",missing_codes="|".join(c for c,f in bars.items() if f is None))
            else:
                counts=np.zeros(6,dtype=int)
                stamps=days+pd.Timedelta(hours=14,minutes=30)
                for code,v in bars.items():
                    def signal(f):
                        z=f.set_index("timestamp").reindex(stamps)
                        return z.close.where(z.volume.gt(0))
                    direct=signal(v)
                    original=signal(fetch_symbol(code)[1])
                    secondary=signal(pd.concat([archive(code,y)[0] for y in sorted(set(days.year))]))
                    price=pd.concat([direct,original,secondary],axis=1).dropna().to_numpy()
                    a,b,c=price.T
                    m=abs(b-c)>=.005
                    counts += [len(a),(abs(a-b)<.005).sum(),(abs(a-c)<.005).sum(),m.sum(),
                               (abs(a[m]-b[m])<.005).sum(),(abs(a[m]-c[m])<.005).sum()]
                keys=["compared","match_original","match_alternate","disputed","disputed_match_original","disputed_match_alternate"]
                summary.update(dict(zip(keys,counts)))
                def reader(code,last_trade=False):
                    if code in FUNDS:
                        return fetch_symbol(code,last_trade)
                    x=bars[code]
                    if last_trade:
                        x=x[(x.timestamp.dt.hour==14)&(x.timestamp.dt.minute==30)&x.volume.gt(0)]
                    return code,x
                try:
                    summary.update(intraday_window(e,cov,p,src|dict(minute_reader=reader),True,partial(evaluate,method=row.method)),status="complete")
                except MissingObservations as exc:
                    summary.update(status=str(exc))
            result.append(summary)
            print(summary,flush=True)
            pd.DataFrame(result).to_csv(HERE/"china_locked_vendor.csv",index=False)


if __name__=="__main__":
    main()
