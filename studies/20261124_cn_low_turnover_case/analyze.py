"""Explain one frozen WW rule on the low-turnover books using actual entering hedge positions."""
import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from timing import timing_cash, write_results

HERE = Path(__file__).resolve().parent
FEES = HERE.parent / "20261124_cn_fee_objective"
sys.path.insert(0, str(FEES))
from archived import menu
from paths import CACHE as FEE_CACHE
sys.path.insert(0, str(HERE.parent / "20261124_cn_winner_attribution"))
import trace as tr

RULE = "branch_WW_week_x2"
CACHE = tr.obj.ROOT/"outputs"/HERE.name/"cash_paths_with_timing"
SIDES = ["more_up","more_down","less_up","less_down"]
CASH = ["premium","payoff","stock","funding","cost"]
KEEP = ["holding","financing","linear","impact","skipped_sell","skipped_buy","last_fill_gap",*SIDES]
UNIT = 30000  # one basis point of 100 contracts at CNY 3m each


@lru_cache(maxsize=1)
def width_scale():
    return menu()[RULE][2]


def recorded(folder,rule,m):
    with np.load(FEE_CACHE/folder/f"{m}.npz") as reader:
        return reader["small"][:,reader["rules"].tolist().index(rule)]


def paired_month(z,m,market,quotes):
    books = next(b for group,b in tr.obj.memberships(z,m) if group=="small")
    assert books.shape==(500,100)
    ids,loc = np.unique(books,return_inverse=True)
    loc = loc.reshape(books.shape)
    prep = {k:z[k][ids] for k in ("S","sd","adv","lim","mk","dm")}
    args = tr.obj.calendar_inputs(prep,market)[4]
    spot,vol,adv,lim,week,delta,width,gamma,fix,opt,day = args
    raw = np.stack([quotes.stock(str(code))[0,np.maximum(d,0)] for code,d in zip(z["code"][ids],day,strict=True)])
    def path(kind,half,reference):
        hist,ends,cash = tr.positions(spot,vol,adv,lim,week,delta,half,gamma,fix,opt,day,raw,market.easing.to_numpy(),kind)
        assert (ends>0).all()
        np.testing.assert_allclose(cash[loc].sum(axis=1),reference[:,:2],atol=.002,rtol=0)
        np.testing.assert_allclose(hist[:,:,1].sum(axis=1)[loc].sum(axis=1)*tr.ex.NOTIONAL,reference[:,2],atol=.002,rtol=0)
        return hist,ends
    d = recorded("stock","daily",m)
    w = recorded("archived",RULE,m)
    daily,ed = path(0,width,d)
    ww,ew = path(4,width*width_scale(),w)
    return prep,ids,loc,raw,args,(daily,ed,d),(ww,ew,w)


def replay_month(z,m,market,quotes):
    prep,ids,loc,_,args,(daily,ed,d),(ww,ew,w) = paired_month(z,m,market,quotes)
    spot,vol,_,_,_,_,_,_,fix,opt,day = args
    ends = np.maximum(ed,ew)
    valid = day>=0
    dates = market.index.strftime("%Y%m").to_numpy(int)
    months,inv = np.unique(dates[day[valid]],return_inverse=True)
    month_ix = np.zeros_like(day)
    month_ix[valid] = inv
    flows = tr.components(spot,month_ix,daily,ww,ends,len(months))*10000
    flows = flows[:,:,[tr.METRICS.index(k) for k in KEEP[:-4]]]
    weights = np.bincount(loc.ravel(),minlength=len(ids))/loc.size
    monthly = np.einsum("i,imk->mk",weights,flows)
    valid_intervals = np.arange(1,day.shape[1])[None,:]<=ends[:,None]
    gap = (ww[:,1:,0]-daily[:,1:,0])[valid_intervals]
    move = np.diff(spot,axis=1)[valid_intervals]
    weights2 = np.broadcast_to(weights[:,None],valid_intervals.shape)[valid_intervals]
    cash = weights2*gap*move*10000
    bins = month_ix[:,1:][valid_intervals]
    side = [np.bincount(bins,weights=cash*(xgap & xmove),minlength=len(months))
            for xgap in (gap>0,gap<0) for xmove in (move>0,move<0)]
    monthly = np.column_stack([monthly,*side])
    np.testing.assert_allclose(monthly[:,0],monthly[:,-4:].sum(axis=1),atol=1e-7,rtol=0)
    np.testing.assert_allclose(monthly[:,0],monthly[:,4:7].sum(axis=1),atol=1e-7,rtol=0)
    per_book = flows.sum(axis=1)[loc].mean(axis=1)
    np.testing.assert_allclose(per_book[:,:4].sum(axis=1),(w[:,0]-d[:,0])/UNIT,atol=1e-7,rtol=0)
    np.testing.assert_allclose(per_book[:,2:4].sum(axis=1),(d[:,1]-w[:,1])/UNIT,atol=1e-7,rtol=0)
    np.testing.assert_allclose(per_book[:,2],(d[:,2]-w[:,2])/UNIT,atol=1e-7,rtol=0)
    # Reconcile the absolute seller cash ledger independently from the relative bridge.
    step = np.arange(1,day.shape[1])[None,:]
    before_close = step<=ew[:,None]
    before_fix = step<=fix[:,None]
    prior = np.where(before_close,spot[:,:-1],0.)
    nxt = np.where(before_close,spot[:,1:],0.)
    inv = np.where(before_close,ww[:,1:,0],0.)
    payoff = np.maximum(spot[np.arange(len(spot)),fix]-1,0)
    absolute = np.column_stack((opt+payoff, -payoff, (inv*(nxt-prior)).sum(axis=1),
                                -(inv*prior).sum(axis=1)*.02/252, -ww[:,:,1:].sum(axis=(1,2))))
    absolute = absolute[loc].mean(axis=1)*10000
    np.testing.assert_allclose(absolute.sum(axis=1),w[:,0]/UNIT,rtol=0,atol=1e-7)
    rel = np.ones_like(prior)
    np.divide(spot[:,1:],spot[:,:-1],out=rel,where=before_fix)
    variance = (np.log(rel)**2).sum(axis=1)
    tau,_ = tr.obj.tenor(prep["dm"])
    priced = vol[:,0]**2*252*tau[:,0]
    assert np.all(priced>0)
    ratio = variance[loc].sum(axis=1)/priced[loc].sum(axis=1)
    assert np.isfinite(ratio).all()
    timing = timing_cash(spot,day,month_ix,weights,daily,ww,ends)
    np.testing.assert_allclose(timing[2:5],monthly[:,4:7].sum(axis=0),atol=1e-7,rtol=0)
    tmp = CACHE/f"{m}.partial.npz"
    np.savez(tmp,months=months,flows=monthly,books=np.column_stack([d[:,0],w[:,0]])/UNIT,absolute=absolute,ratio=ratio,timing=timing)
    tmp.replace(CACHE/f"{m}.npz")


def describe(cash):
    daily,rule = cash.T
    diff = rule-daily
    k = len(diff)//20
    def worst(x):
        return np.partition(x,k-1)[:k].mean()
    return dict(books=len(rule),daily_mean=daily.mean(),rule_mean=rule.mean(),net=diff.mean(),
                daily_loss=(daily<0).mean(),rule_loss=(rule<0).mean(),underperform=(diff<0).mean(),
                loss_and_behind=((rule<0)&(diff<0)).mean(),paired_es=worst(diff),
                rule_es=worst(rule),daily_es=worst(daily),tail_gain=worst(rule)-worst(daily))


def save(frame,name,check):
    path = HERE/(name+".csv")
    if check:
        pd.testing.assert_frame_equal(frame.reset_index(drop=True),pd.read_csv(path),rtol=1e-10,atol=1e-7)
    else:
        frame.to_csv(path,index=False,lineterminator="\n",float_format="%.9f")


def analyze(check):
    files = sorted(CACHE.glob("??????.npz"))
    months = [y*100+i for y in range(2013,2026) for i in range(1,12 if y==2025 else 13)]
    assert [int(p.stem) for p in files]==months
    checked = pd.read_csv(HERE.parent/"20261124_cn_fee_annual_pnl"/"selected_annual.csv").query("group=='small'").set_index("year")
    entries,by_year,risk_rows = [],{},[]
    for f,m in zip(files,months,strict=True):
        with np.load(f) as z:
            part = pd.DataFrame(z["flows"],columns=KEEP)
            part["realized_month"],part["issued"] = z["months"],m
            entries.append(part)
            by_year.setdefault(m//100,[]).append(z["books"])
            b = pd.DataFrame(z["absolute"],columns=CASH)
            b["rule"],b["daily"] = z["books"][:,1],z["books"][:,0]
            b["ratio"] = z["ratio"]
            risk_rows.append(b)
    risk = pd.concat(risk_rows,ignore_index=True)
    bins = pd.cut(risk.ratio,[-np.inf,.75,1.,1.25,np.inf],right=False,
                  labels=["below_075","075_to_100","100_to_125","at_least_125"])
    scenarios = []
    for label,frame in risk.groupby(bins,observed=True):
        row = dict(band=label,books=len(frame),share=len(frame)/len(risk),
                   daily_mean=frame.daily.mean(),rule_mean=frame.rule.mean(),
                   rule_loss=(frame.rule<0).mean(),underperform=(frame.rule<frame.daily).mean(),
                   net=(frame.rule-frame.daily).mean())
        row.update(frame[CASH].mean().to_dict())
        scenarios.append(row)
    abs_risk = pd.DataFrame(scenarios)
    assert len(abs_risk)==4 and abs_risk.books.sum()==77500
    all_flows = pd.concat(entries)
    all_flows["year"] = all_flows.issued//100
    metrics = all_flows.groupby("year")[KEEP].sum().div([len(v) for v in by_year.values()],axis=0)
    annual = pd.DataFrame([dict(year=y,**describe(np.concatenate(lst))) for y,lst in by_year.items()]).set_index("year").join(metrics)
    np.testing.assert_allclose(annual[["net","tail_gain"]],checked.loc[annual.index,["gain_bp","tail_gain_bp"]],atol=1e-7,rtol=0)
    np.testing.assert_allclose(annual.linear+annual.impact,checked.loc[annual.index,"saved_bp"],atol=1e-7,rtol=0)
    np.testing.assert_allclose(annual[["holding","financing","linear","impact"]].sum(axis=1),annual.net,atol=1e-7,rtol=0)
    summary = describe(np.concatenate([np.concatenate(lst) for lst in by_year.values()]))
    summary.update(risk[CASH].mean().to_dict())
    summary.update((all_flows[KEEP].sum()/len(files)).to_dict())
    summary["issue_months"] = len(files)
    cohort = all_flows.groupby("issued")[KEEP].sum()
    cohort["net"] = cohort[["holding","financing","linear","impact"]].sum(axis=1)
    summary["losing_cohorts"] = int((cohort.net<0).sum())
    cal = all_flows.groupby("realized_month")[KEEP].sum()/12
    cal["net"] = cal[["holding","financing","linear","impact"]].sum(axis=1)
    px = pd.read_csv(tr.obj.ROOT/"data/prices/sh000300.csv",parse_dates=["date"]).sort_values("date")
    ix = px.groupby(px.date.dt.year*100+px.date.dt.month).close.last().pct_change()*100
    cal["csi300_pct"] = ix.reindex(cal.index).to_numpy()
    cal["full_window"] = cal.index.to_series().between(201401,202511)
    assert cal.loc[cal.full_window,"csi300_pct"].notna().all()
    assert abs(cal.holding.sum()*12/155-summary["holding"])<1e-7
    for name,frame in (("variance_risk",abs_risk),("annual",annual.reset_index()),("summary",pd.DataFrame([summary])),("calendar",cal.reset_index())):
        save(frame,name,check)
    write_results(files,annual,save,check)
    print("Reconciled 77,500 paired books, 155 issue months and all 13 annual net and tail ledgers.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--replay",action="store_true",help="Build missing monthly traces from the original price paths.")
    a = p.parse_args()
    if a.replay:
        tr.previous.run_months(CACHE,replay_month)
    analyze(a.check)
