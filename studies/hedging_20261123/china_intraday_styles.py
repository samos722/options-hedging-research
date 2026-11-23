"""Same-clock comparisons across all frozen Shenzhen size and turnover cohorts."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_pilot import MissingObservations,intraday_window
from china_two_session import evaluate
from conditional_tail_policy import top_mean
from order_walkforward import resamples
from provider_audit import OUT
from size_execution import prepared_books
from split_policy import HERE

KEY=["signal","names","adv_band","cap_band"]
GROUP=["names","adv_band","cap_band","method"]


def cache_dir():
    digest=hashlib.sha256()
    for f in ["china_intraday_styles.py","china_two_session.py","china_preclose_pilot.py","china_preclose_data.py",
              "size_execution.py","conditional_tail_policy.py","paired_orders.py","china_transfer_lots.py",
              "china_cash_distributions.py","china_historical.py","two_session_protocol.md"]:
        digest.update((HERE/f).read_bytes())
    root=OUT/"china_intraday_styles"/digest.hexdigest()[:20]
    root.mkdir(exist_ok=True,parents=True)
    return root


def publish(year,rows):
    detail,books,decisions,attribution=[],[],[],[]
    for status,windows,log,diagnosis in rows:
        detail.append(status)
        for block,output in [(windows,books),(log,decisions),(diagnosis,attribution)]:
            output.extend(status|record for record in block)
    prefix=str(HERE/f"china_intraday_styles_{year}_")
    cov=pd.DataFrame(detail).sort_values(KEY)
    assert not cov.duplicated(KEY).any()
    cov.to_csv(prefix+"coverage.csv",index=False)
    for label,records in [("windows",books),("decisions",decisions),("attribution",attribution)]:
        if records:
            pd.DataFrame(records).to_csv(prefix+label+".csv.gz",index=False,compression={"method":"gzip","mtime":0})
    if books:
        w=pd.DataFrame(books)
        assert not w.duplicated(KEY+["method"]).any() and w.groupby(KEY).method.nunique().eq(4).all()
        np.testing.assert_allclose(w.net_gain_bp,w.cost_saved_bp-w.D_bp,atol=1e-8)
        for _,g in w.groupby(KEY):
            np.testing.assert_allclose(g.daily_loss_bp,g.daily_loss_bp.iloc[0],atol=1e-8)
        summarize(w,cov).to_csv(prefix+"summary.csv",index=False)


def summarize(w,coverage):
    summaries=[]
    for key,g in w.groupby(GROUP):
        g=g.sort_values("signal")
        assert (g.terminal.iloc[:-1].to_numpy()<=g.signal.iloc[1:].to_numpy()).all()
        count=coverage.groupby(GROUP[:-1]).size().loc[key[:-1]]
        base,alt=g.daily_loss_bp.to_numpy(),g.alt_loss_bp.to_numpy()
        b,a=top_mean(np.stack([base,alt]))
        gain=g.net_gain_bp.to_numpy()
        dates=g.signal.to_numpy()
        row=dict(zip(GROUP,key))|dict(formed=count,windows=len(g),positive=int((gain>1e-8).sum()),
            net_gain_bp=gain.mean(),cost_saved_bp=g.cost_saved_bp.mean(),gross_bp=-g.D_bp.mean(),
            daily_es95_bp=b,alt_es95_bp=a,es_change_bp=a-b,tail_mass=.05*len(g),
            daily_worst_date=dates[np.argmax(base)],alt_worst_date=dates[np.argmax(alt)],
            worst_relative_gain_bp=gain.min(),daily_tickets=g.daily_fills.mean(),alt_tickets=g.alt_fills.mean(),
            infeasible_share=g.infeasible.sum()/g.decision_count.sum())
        if len(g)>=20:
            ix=resamples(len(g))
            row["net_lo"],row["net_hi"]=np.quantile(gain[ix].mean(axis=1),[.025,.975])
            row["es_lo"],row["es_hi"]=np.quantile(top_mean(alt[ix])-top_mean(base[ix]),[.025,.975])
        summaries.append(row)
    return pd.DataFrame(summaries)


def annual(year):
    calendar=pd.read_csv(HERE/f"china_universe_{year}_coverage.csv").set_index(KEY)
    assert calendar.index.is_unique
    starts=sorted(calendar.index.unique("signal"))
    root=cache_dir()
    source=inputs(year)
    cash=CashDistributions.load()
    rows=[]
    for entry,cov,path in prepared_books(cash_inputs=True,fixed_signals=starts,**source):
        key=tuple(entry[f] for f in KEY)
        original=calendar.loc[key]
        status=dict(zip(KEY,key))|dict(year=year,phase=int(original.phase),status=original.status)
        file=root/("_".join(map(str,key))+".json")
        if file.is_file():
            record=json.loads(file.read_text())
        else:
            windows,logs,diagnosis=[],[],[]
            if original.status=="complete":
                assert path is not None and cash.reconcile(path)[0]=="complete"
                try:
                    windows,logs,diagnosis=intraday_window(entry,cov,path,source,True,evaluate)
                except MissingObservations as exc:
                    status["status"]=str(exc)
                except requests.HTTPError as exc:
                    if exc.response.status_code!=404:
                        raise
                    status["status"]="minute source lacks a frozen security"
            record=[status,windows,logs,diagnosis]
            stage=file.with_suffix(".tmp")
            stage.write_text(json.dumps(record,default=lambda v:v.item(),allow_nan=False))
            stage.replace(file)
        rows.append(record)
        if len(rows)%8==0:
            print(year,len(rows),"/",len(calendar),record[0]["signal"],flush=True)
    assert len(rows)==len(calendar)
    publish(year,rows)


def pool():
    years=[2024,2025]
    cov=pd.concat([pd.read_csv(HERE/f"china_intraday_styles_{y}_coverage.csv") for y in years])
    w=pd.concat([pd.read_csv(HERE/f"china_intraday_styles_{y}_windows.csv.gz") for y in years])
    assert not cov.duplicated(KEY).any() and not w.duplicated(KEY+["method"]).any()
    summarize(w,cov).to_csv(HERE/"china_intraday_styles_pooled_summary.csv",index=False)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("years",nargs="*",type=int,choices=[2024,2025])
    parser.add_argument("--pool",action="store_true")
    args=parser.parse_args()
    for y in args.years:
        annual(y)
    if args.pool:
        pool()
