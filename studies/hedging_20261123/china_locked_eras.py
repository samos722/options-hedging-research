"""Replay the frozen 2024 choices on the earlier Shenzhen 14:30 calendar."""
from argparse import ArgumentParser
from functools import partial
import hashlib
import json

import numpy as np
import pandas as pd
import requests

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_intraday_styles import KEY
from china_preclose_pilot import MissingObservations, intraday_window
from china_two_session import BlockSelector
from conditional_tail_policy import Selector, top_mean
from provider_audit import OUT
from size_execution import CAPITALS, account, compare, prepared_books
from split_policy import HERE
from style_calendar_bounds import simultaneous


def evaluate(entry,cov,path,scenes,next_signal,execution,taxes,method):
    capital=CAPITALS["fixed_total"]
    args=(path,capital,1,np.zeros((2,len(path.members))),"lag_limits_long")
    settings=dict(sell_tax=taxes,execution=execution)
    states=[]
    daily=account(*args,state_history=states,**settings)
    logs=[]
    if method=="daily":
        candidate=daily
    else:
        selector=(BlockSelector(cov,scenes,states,"forced",path,next_signal) if method=="forced"
                  else Selector(cov,capital,scenes,states,method))
        candidate=account(*args,joint_policy=selector,**settings)
        logs=selector.rows if method=="forced" else selector.log
    result=compare(daily,candidate)
    result.setdefault("stamp_tax_saved_bp",0.)
    return result | dict(terminal=str(path.dates[-1].date()),method=method,decisions=len(logs),
        infeasible=sum(r["infeasible"] for r in logs),scenario_count=len(scenes[0].first_prices),
        recent_missing_stock_cells=(~path.preclose_tradable[1:,:len(path.members)]).sum())


def savedir():
    digest=hashlib.sha256()
    for f in ("china_locked_eras.py","style_year_transfer.csv","china_two_session.py","china_preclose_pilot.py",
              "china_preclose_data.py","china_transfer_lots.py","conditional_tail_policy.py","size_execution.py",
              "china_historical.py","china_cash_distributions.py","paired_orders.py"):
        digest.update((HERE/f).read_bytes())
    directory=OUT/"china_locked_eras"/digest.hexdigest()[:16]
    directory.mkdir(parents=True,exist_ok=True)
    return directory


def annual(year,methods,folder,cash):
    calendar=pd.read_csv(HERE/f"china_universe_{year}_coverage.csv").set_index(KEY)
    rows=[]
    paths=inputs(year)
    for entry,cov,path in prepared_books(cash_inputs=True,fixed_signals=sorted(calendar.index.unique("signal")),**paths):
        key=tuple(entry[f] for f in KEY)
        previous=calendar.loc[key]
        method=methods.loc[key[1:]]
        cache=folder/("_".join(map(str,key))+".json")
        if cache.exists():
            record=json.loads(cache.read_text())
        else:
            record=dict(zip(KEY,key)) | dict(year=year,phase=int(previous.phase),status=previous.status,method=method)
            if previous.status=="complete":
                assert path is not None and cash.reconcile(path)[0]=="complete"
                try:
                    record.update(intraday_window(entry,cov,path,paths,True,partial(evaluate,method=method)))
                except MissingObservations as exc:
                    record["status"]=str(exc)
                except requests.HTTPError as exc:
                    if exc.response.status_code!=404:
                        raise
                    record["status"]="minute source lacks a frozen security"
            tmp=cache.with_suffix(".tmp")
            tmp.write_text(json.dumps(record,default=lambda x:x.item(),allow_nan=False))
            tmp.replace(cache)
        rows.append(record)
        if len(rows)%40==0:
            print(year,len(rows),"/",len(calendar),flush=True)
    assert len(rows)==len(calendar)
    records=pd.DataFrame(rows).sort_values(KEY)
    assert not records.duplicated(KEY).any()
    if year in (2024,2025):
        old=pd.read_csv(HERE/f"china_intraday_styles_{year}_windows.csv.gz")
        for row in records.itertuples():
            matches=old[(old.signal==row.signal)&(old.names==row.names)&(old.adv_band==row.adv_band)&(old.cap_band==row.cap_band)]
            assert bool(len(matches))==(row.status=="complete")
            if matches.empty:
                continue
            if row.method=="daily":
                np.testing.assert_allclose(row.daily_loss_bp,matches.daily_loss_bp.iloc[0],atol=1e-8)
                assert abs(row.net_gain_bp)<1e-8
            else:
                original=matches[matches.method.eq(row.method)].iloc[0]
                for field in ("daily_loss_bp","alt_loss_bp","net_gain_bp","cost_saved_bp","daily_fills","alt_fills"):
                    np.testing.assert_allclose(getattr(row,field),original[field],atol=1e-8)
    records.to_csv(HERE/f"china_locked_eras_{year}.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print(year,"valued",records.status.eq("complete").sum(),"of",len(records),flush=True)


def summarize():
    c=pd.concat([pd.read_csv(HERE/f"china_locked_eras_{y}.csv.gz") for y in range(2019,2024)])
    w=c[c.status.eq("complete")].copy()
    np.testing.assert_allclose(w.net_gain_bp,w.cost_saved_bp-w.D_bp,atol=1e-8)
    np.testing.assert_allclose(w.cost_saved_bp,w[["commission_saved_bp","spread_saved_bp","impact_saved_bp",
        "stamp_tax_saved_bp","funding_saved_bp"]].sum(axis=1),atol=1e-8)
    rows=[]
    periods=[(str(y),part) for y,part in c.groupby("year")]+[("pooled",c)]
    for label,part in periods:
        for phase,formed in [("pooled",part),*((str(i),g) for i,g in part.groupby("phase"))]:
            for key,group in formed.groupby(KEY[1:]+["method"]):
                valid=group[group.status.eq("complete")].sort_values("signal")
                assert len(valid) and (valid.terminal.iloc[:-1].to_numpy()<=valid.signal.iloc[1:].to_numpy()).all()
                b,a=top_mean(valid[["daily_loss_bp","alt_loss_bp"]].to_numpy().T)
                rows.append(dict(zip(KEY[1:]+["method"],key)) | dict(period=label,phase=phase,scheduled=len(group),
                    windows=len(valid),tail_mass=.05*len(valid),net_gain_bp=valid.net_gain_bp.mean(),
                    cost_saved_bp=valid.cost_saved_bp.mean(),holding_gain_bp=-valid.D_bp.mean(),
                    daily_es95_bp=b,alt_es95_bp=a,es_change_bp=a-b,decisions=valid.decisions.sum(),
                    infeasible=valid.infeasible.sum(),daily_tickets=valid.daily_fills.mean(),alt_tickets=valid.alt_fills.mean(),
                    worst_relative_bp=valid.net_gain_bp.min(),**{col:valid[col].mean() for col in valid if col.endswith("_saved_bp") and col!="cost_saved_bp"}))
    pd.DataFrame(rows).to_csv(HERE/"china_locked_eras_summary.csv",index=False)
    bounds=pd.concat([simultaneous(w,c,k) for k in (3,6)])
    bounds.to_csv(HERE/"china_locked_eras_bounds.csv",index=False)
    print(bounds.query("block==6")[["names","adv_band","cap_band","method","windows","net_gain_bp","es_change_bp","joint_pass"]].round(3).to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("years",nargs="*",type=int)
    parser.add_argument("--summarize",action="store_true")
    args=parser.parse_args()
    methods=pd.read_csv(HERE/"style_year_transfer.csv").set_index(KEY[1:]).selected
    if args.years:
        folder=savedir()
        cash=CashDistributions.load()
        for year in args.years:
            annual(year,methods,folder,cash)
    if args.summarize:
        summarize()
