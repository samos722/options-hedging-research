"""Previous-market-close decisions for the Step 317 random 100-stock book. AI-assisted."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from numba import njit, prange

from portfolio_methods import anniversary as av
from portfolio_methods import lagged_execution as le
from portfolio_methods import random100 as g
import split_policy as sp

HERE = Path(__file__).resolve().parents[1]


@njit
def requests(day, day_code, weekly, daily_only, ptr, closed, opened, pending, held,
             price_last, delta_last, quote_last, periods, phases, expiry, codes, returns,
             first_return, threshold):
    """Only previous-observation state, known expiry/schedule, and returns through day-1 enter."""
    n = len(ptr)
    requested = np.zeros(n)
    due = np.zeros(n, dtype=np.bool_)
    eligible = np.zeros(n, dtype=np.bool_)
    exposure = np.zeros(n)
    target = delta_last.copy()
    is_g = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        if ptr[i] == 0 or closed[i]:
            continue
        if day_code >= expiry[i]:
            target[i] = 0.
            requested[i] = -held[i]
            continue
        due[i] = (ptr[i] + phases[i]) % periods[i] == 0 or pending[i]
        if daily_only or not opened[i] or due[i] or (weekly and abs(target[i] - held[i]) > .075):
            requested[i] = target[i] - held[i]
        # The unfilled future batch is assumed executed solely in projecting risk; no
        # use of the coming close to reselect replacements. A stale holding still counts.
        exposure[i] = (held[i] + requested[i] - target[i]) * price_last[i]
        eligible[i] = weekly and opened[i] and quote_last[i] == day - 1 and requested[i] == 0.
    if weekly and not daily_only and np.any(eligible):
        lo = max(0, day - 60)
        width = day - lo
        if width:
            history = np.empty((n, width))
            for i in range(n):
                stock = codes[i]
                if day - max(first_return[stock], lo) < 20:
                    exposure[i] = 0.
                    if eligible[i] and abs(target[i] - held[i]) > .05:
                        requested[i] = target[i] - held[i]
                    eligible[i] = False
                total = 0.
                for j in range(width):
                    history[i, j] = returns[stock, lo+j]
                    total += history[i,j]
                for j in range(width):
                    history[i,j] -= total / width
            is_g = g.select_g(history, exposure, eligible, threshold)
            for i in range(n):
                if is_g[i]:
                    requested[i] = target[i] - held[i]
    return requested, due, target, is_g


@njit(parallel=True)
def simulate(members, periods, phases, spot, delta, sd, adv, limit, drop, life, dateidx,
             expiry, cal, weekly, codes, returns, first_return, threshold, daily_only,
             audit_day=-1, disturb=False):
    nb, n = members.shape
    outcome = np.zeros((nb,n,8))
    audit = np.zeros((nb,n,3))
    for b in prange(nb):
        ids = members[b]
        ptr = np.zeros(n, np.int64)
        closed = np.zeros(n, np.bool_)
        opened = np.zeros(n, np.bool_)
        pending = np.zeros(n, np.bool_)
        held = np.zeros(n)
        latest_price = np.zeros(n)
        latest_delta = np.zeros(n)
        latest_quote = np.full(n,-1,np.int64)
        first_day = np.min(dateidx[ids,0])
        last_day = first_day
        for i in range(n):
            last_day = max(last_day,dateidx[ids[i],life[ids[i]]-1])
        if audit_day >= 0:
            last_day = min(last_day, audit_day)
        for c in range(first_day,last_day+1):
            req,due,tgt,gs = requests(c,cal[c],weekly[c],daily_only,ptr,closed,opened,pending,
                held,latest_price,latest_delta,latest_quote,periods[b],phases[b],expiry[ids],
                codes[ids],returns,first_return,threshold)
            if c == audit_day:
                audit[b,:,0] = req
                audit[b,:,1] = gs
            for i in range(n):
                ix,t = ids[i],ptr[i]
                # Current availability and limit are used only after requests are frozen.
                if t >= life[ix] or dateidx[ix,t] != c or (disturb and c==audit_day and i%2==0):
                    if req[i] != 0.:
                        outcome[b,i,7] += 1
                    continue
                old = held[i]
                change = req[i]
                if change * limit[ix,t] > 0:
                    change = 0.
                if change != 0.:
                    held[i] = tgt[i]
                    opened[i] = True
                    outcome[b,i,4] += 1
                if c == audit_day:
                    audit[b,i,2] = change
                if t > 0:
                    pending[i] = due[i] and held[i] != tgt[i]
                    if cal[c] >= expiry[ix] and held[i] == 0.:
                        closed[i] = True
                size = abs(change)*spot[ix,t]
                rp = math.sqrt(size*3e6/adv[ix,t] + 1e-10)
                fee = size*(.0002 if change>0 else .0007)
                impact=size*.2*sd[ix,t]*rp*min(rp/math.sqrt(.001),1.)
                gross=0. if t==0 else old*(spot[ix,t]-spot[ix,t-1] - .02/252*spot[ix,t-1])
                outcome[b,i,0] += gross*1e4
                outcome[b,i,1] += fee*1e4
                outcome[b,i,2] += impact*1e4
                if not drop[ix,t]:
                    outcome[b,i,3] += (gross-fee-impact)*1e4
                outcome[b,i,6] += abs(held[i]-delta[ix,t])
                ptr[i] += 1
                latest_price[i] = spot[ix,t]
                latest_delta[i] = delta[ix,t]
                latest_quote[i] = c
        for i in range(n):
            outcome[b,i,4] = max(0.,outcome[b,i,4]-1)*252/life[ids[i]]
            outcome[b,i,5] = held[i]
            outcome[b,i,6] /= life[ids[i]]
    return outcome,audit


def run(part):
    data=le.load_part(part)
    ixdir=sp.P3/("final_book292" if part=="h1315" else "final_book283")
    with np.load(ixdir/f"cal_{part}.npz") as file:
        z=dict(file)
    a=data["paths"]
    dm=z["dm"]
    expiry=(pd.to_datetime(dm[:,0].astype(str))+pd.DateOffset(years=1)).strftime("%Y%m%d").astype(int).to_numpy()
    cal=z["cal"]
    market=pd.read_csv(sp.CMS/"data/prices/sh000300.csv",usecols=["date"],parse_dates=["date"]).date.sort_values().drop_duplicates()
    periods_market=market.dt.to_period("W-FRI")
    week_ends=market.loc[periods_market.ne(periods_market.shift(-1))].dt.strftime("%Y%m%d").astype(int).to_numpy()
    weekly=np.isin(cal,week_ends)
    life=a["mask"].sum(1).astype(int)
    ci=np.searchsorted(cal,dm).astype(np.int32)
    labels=data["labels"]
    freq=np.array([10,20,40])[np.searchsorted(g.cuts(),a["sd"][:,0])]
    rng=np.random.default_rng(g.SEED[part])
    with (sp.P3/"final_book283/calib.json").open() as f:
        threshold=.5*json.load(f)["100"]
    cohort_results=[]
    checks=[]
    for j,w in enumerate(labels):
        pool=np.flatnonzero(data["windows"]==w)
        ids=pool[np.argsort(rng.random((500,len(pool))),axis=1)[:200,:100]]
        periods=freq[ids]
        ph=np.zeros_like(periods)
        for period in (10,20,40):
            v=np.random.default_rng([9000,period,j]).integers(period,size=(500,100))[:200]
            ph[periods==period]=v[periods==period]
        args=(a["S"],a["delta"],a["sd"],a["adv"],a["lim"],a["drop"],life,ci,expiry,cal,weekly,z["cidx"],z["Rc"],z["first"],threshold)
        result,_=simulate(ids,periods,ph,*args,False)
        daily=data["lagged"][ids,sp.DAILY]
        if j==0:
            independent,_=simulate(ids[:10],periods[:10],ph[:10],*args,True)
            np.testing.assert_allclose(independent[:,:,:5],daily[:10],atol=1e-5,rtol=0)
        metrics=sp.aggregate(result[:,:,:5],daily)
        metrics["tracking"]=result[:,:,6].mean(1)
        metrics["daily_tracking"]=data["tracking"][ids,sp.DAILY].mean(1)
        metrics["open_names"]=(result[:,:,5]!=0).sum(1)
        metrics["missing_fill_attempts_per_name"]=result[:,:,7].mean(1)
        cohort_results.append(metrics)
        if part=="h1315" and w=="2015-05":
            audit_date=20150703
            ca=int(np.searchsorted(cal,audit_date))
            assert cal[ca]==audit_date and weekly[ca]
            sample=(ids[:10],periods[:10],ph[:10])
            _,before=simulate(*sample,*args,False,ca,False)
            # Replace every same-day quote with deliberately different price, delta and
            # buy limit, corrupt returns from today onward, and remove half today's quotes.
            changed_returns=z["Rc"].copy()
            changed_returns[:,ca:]=.5
            today=dm==audit_date
            s2,d2,l2=a["S"].copy(),a["delta"].copy(),a["lim"].copy()
            s2[today]*=.61
            d2[today]=.99
            l2[today]=1
            changed=(s2,d2,a["sd"],a["adv"],l2,a["drop"],life,ci,expiry,cal,weekly,z["cidx"],changed_returns,z["first"],threshold)
            _,after=simulate(*sample,*changed,False,ca,True)
            np.testing.assert_array_equal(before[:,:,:2],after[:,:,:2])
            fills_changed=np.count_nonzero(np.abs(before[:,:,2]-after[:,:,2])>1e-12)
            assert before[:,:,1].sum()>0 and fills_changed>0
            checks.append(dict(date=audit_date,books=10,name_slots=1000,signed_orders=np.count_nonzero(before[:,:,0]),
                               greedy_selected=int(before[:,:,1].sum()),different_requests=0,different_selections=0,
                               changed_actual_fills=fills_changed))
    values={k:np.stack([r[k] for r in cohort_results]) for k in cohort_results[0]}
    rows=[]
    for scope,keep in av.scopes(part,labels):
        saved={k:v[keep] for k,v in values.items()}
        b=data["budgets"][scope]
        row=sp.summarize("r100_G",part,0,scope,saved,labels[keep],b)
        if part in ("late","h1315"):
            av.independently_check_stress(saved,labels[keep],b,row)
        rows.append(row)
    return rows,checks


if __name__=="__main__":
    controls=pd.concat([pd.read_csv(HERE/f"random100_old_{p}.csv") for p in sp.PARTS])
    assert len(controls)==146 and controls[["V","Vx"]].max().max()<.05 and controls.Tr.max()<1e-6
    rows=[];checks=[]
    for part in sp.PARTS:
        new,diagnostics=run(part)
        rows.extend(new)
        checks.extend(diagnostics)
        print(part,flush=True)
    pd.DataFrame(rows).to_csv(HERE/"lagged_random100.csv",index=False)
    pd.DataFrame(checks).to_csv(HERE/"lagged_random100_causality.csv",index=False)
