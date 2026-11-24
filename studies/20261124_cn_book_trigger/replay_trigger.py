"""Replay lagged book-level decisions on the report 10 contract cash ledger."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from numba import get_num_threads, njit, prange, set_num_threads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_portfolio_uplift"))
from portfolio_paths import ex, obj, old
from inputs import P3
from dynamic import linear_fee

CACHE = obj.ROOT / "outputs" / HERE.name
RULES = ["branch_final", "branch_g025", "cum_gamma"]
NOTIONAL = ex.NOTIONAL


@lru_cache(maxsize=4)
def risk_archive(part):
    folder = "final_book292" if part == "h1315" else "final_book283"
    codes = np.unique(pd.read_csv(P3 / f"final_book314/feats_{part}.csv",
                                  usecols=["code"], dtype=str).code)
    with np.load(P3 / folder / f"cal_{part}.npz") as ar:
        return codes, ar["cal"], ar["Rc"], ar["first"]


def inputs(z, unique, market, prices, month):
    sub = {k: z[k][unique] for k in ("S","sd","adv","lim","mk","dm")}
    _, week, _, option, args, dates, first, ticks = obj.calendar_inputs(sub, market)
    spot, sd, adv, limit, _, delta, width, _, fix, _, day = args
    codes = z["code"][unique].astype(str)
    raw = np.stack([prices.stock(code)[0,np.maximum(d,0)] for code,d in zip(codes,day,strict=True)])
    # Cash inputs on the common market calendar. Non-trading names carry the last exposure.
    n, days = ticks.shape
    tick = np.full((days,n),-1,np.int16)
    data = np.zeros((days,n,9))
    gm = np.sqrt(width**3 * 300 / (1.5*.00045*np.maximum(spot,1e-20)))
    local_returns = np.zeros((n,days))
    for i in range(n):
        good = np.flatnonzero((day[i]>=0) & (np.arange(day.shape[1])>0))
        end = good[(good>=fix[i]) & (limit[i,good]>=0)]
        end = end[0] if len(end) else good[-1]
        ts = good[good<=end]
        c = day[i,ts]-first
        tick[c,i] = ts
        prev, today = spot[i,ts-1], spot[i,ts]
        valid = np.isfinite(raw[i,ts]) & np.isfinite(raw[i,ts-1])
        assert valid.all() and (prev>0).all() and (today>0).all()
        data[c,i,0] = np.where(ts>=fix[i],0.,delta[i,ts-1])
        data[c,i,1] = prev
        data[c,i,2] = today
        data[c,i,3] = NOTIONAL*prev/raw[i,ts-1]
        data[c,i,4] = NOTIONAL*today/raw[i,ts]
        data[c,i,5] = sd[i,ts]
        data[c,i,6] = adv[i,ts]
        data[c,i,7] = limit[i,ts]
        # When ordering at t, the last observable move is from t-2 to t-1.
        k = np.maximum(ts-2,0)
        data[c,i,8] = gm[i,k]*np.abs(prev-spot[i,k])
        local_returns[i,c] = today/prev-1
    size = np.flatnonzero((tick>=0).any(axis=1))[-1]+1
    tick, data, week = tick[:size], data[:size], week[:size]
    part = str(z.get("part","late"))
    if part=="supplement":
        part = "h1315" if month<201601 else "late"
    all_codes, calendar, rc, first_seen = risk_archive(part)
    ix = np.searchsorted(all_codes,codes)
    np.testing.assert_array_equal(all_codes[ix],codes)
    start = np.searchsorted(calendar,dates[first])
    assert calendar[start]==dates[first] and start>=60
    days_known = min(size,len(calendar)-start)
    np.testing.assert_array_equal(calendar[start:start+days_known],dates[first:first+days_known])
    returns = np.zeros((n,60+size))
    returns[:,:60+days_known] = rc[ix,start-60:start+days_known]
    returns[:,60+days_known:] = local_returns[:,days_known:size]
    weekends = np.flatnonzero(week)
    hists = np.empty((len(weekends),n,60))
    short = np.empty((len(weekends),n),dtype=np.bool_)
    for j,c in enumerate(weekends):
        trailing = returns[:,c:c+60]   # through c-1
        hists[j] = trailing - trailing.mean(axis=1,keepdims=True)
        short[j] = start+c-first_seen[ix] < 20
    wk = np.full(size,-1,np.int32)
    wk[weekends] = np.arange(len(weekends))
    period = np.select([sd[:,0]<.0223,sd[:,0]<.0289],[10,20],40)
    return (tick,data,wk,hists,short,fix,option),period,args,raw


@njit(cache=True,fastmath=True)
def select_risk(ids, hist, x, available, trigger, chosen):
    n = len(ids)
    portfolio = np.zeros(60)
    for i in range(n):
        if x[i]!=0.:
            for t in range(60):
                portfolio[t] += x[i]*hist[ids[i],t]
    # Sample covariance, including the 59 denominator.
    bound = (trigger*n)**2 * 59
    score = np.zeros(n)
    for iteration in range(10):
        if np.dot(portfolio,portfolio)<=bound:
            break
        for i in range(n):
            score[i] = x[i]*np.dot(hist[ids[i]],portfolio) if available[i] and not chosen[i] else 0.
        moved = False
        for _ in range((n+9)//10):
            i = np.argmax(score)
            if score[i]<=0.:
                break
            chosen[i] = True
            moved = True
            score[i] = 0.
            for t in range(60):
                portfolio[t] -= x[i]*hist[ids[i],t]
        if not moved:
            break


@njit(cache=True,parallel=True)
def replay(ids, phase, period, tick, data, wk, hists, short, fix, option, mode, trigger, split_fees=False):
    # Modes 0/1 are branch final/G025, 2 is literal cumulative gamma, 3/4 are cash controls.
    out = np.empty((len(ids),5 if split_fees else 4))
    for b in prange(len(ids)):
        members = ids[b]
        n = len(members)
        q = np.zeros(n)
        net = option[members].copy()
        costs = np.zeros(n)
        opened = np.zeros(n,np.bool_)
        done = np.zeros(n,np.bool_)
        pending = np.zeros(n,np.bool_)
        last_x = np.zeros(n)
        accumulated = np.zeros(n)
        last_fill = np.full(n,-1)
        linear = 0.0
        risk_orders = 0
        want = np.zeros(n,np.bool_)
        due = np.zeros(n,np.bool_)
        x = np.zeros(n)
        can = np.zeros(n,np.bool_)
        chosen = np.zeros(n,np.bool_)
        for c in range(len(tick)):
            j = wk[c]
            for i in range(n):
                a = members[i]
                t = tick[c,a]
                want[i], due[i], can[i], chosen[i] = False, False, False, False
                x[i] = last_x[i]
                if t<0 or done[i]:
                    continue
                target, prior = data[c,a,0],data[c,a,1]
                expiry = t>=fix[a]
                gap = target-q[i]
                if mode==0:
                    due[i] = (t+phase[b,i])%period[a]==0 or pending[i]
                    want[i] = due[i] or (j>=0 and abs(gap)>.075)
                elif mode==2:
                    if t-2>=last_fill[i]:
                        accumulated[i] += data[c,a,8]
                    want[i] = accumulated[i]>=.075
                elif mode==3:
                    want[i] = True
                elif mode==4:
                    want[i] = j>=0 and abs(gap)>.05
                want[i] = want[i] or expiry or not opened[i]
                if j>=0 and mode<=1:
                    if short[j,a]:
                        want[i] = want[i] or abs(gap)>.05
                    can[i] = not (want[i] or short[j,a])
                    x[i] = -gap*prior if can[i] else 0.0
            if j>=0 and mode<=1:
                # An inactive name with insufficient history is excluded from the variance too.
                for i in range(n):
                    if short[j,members[i]]:
                        x[i] = 0.
                select_risk(members,hists[j],x,can,trigger,chosen)
            for i in range(n):
                a = members[i]
                t = tick[c,a]
                if t<0 or done[i]:
                    continue
                row = data[c,a]
                target,prior,price = row[0],row[1],row[2]
                expiry = t>=fix[a]
                net[i] += q[i]*(price-prior-.02/252*prior)
                if want[i] or chosen[i]:
                    order = target-q[i]
                    if not expiry:
                        lots = np.sign(order)*np.floor(abs(order)*row[3]/100+.5)
                        lots = max(lots,-np.floor(q[i]*row[4]/100+1e-9))
                        order = 100*lots/row[4]
                    blocked = (order>0 and row[7]>0) or (order<0 and row[7]<0)
                    pending[i] = due[i] and blocked
                    if order!=0 and not blocked:
                        cost = ex.fee(order,price,row[5],row[6])
                        q[i] = target if expiry else q[i]+order
                        net[i] -= cost
                        costs[i] += cost
                        if split_fees:
                            linear += linear_fee(order,price)
                        opened[i] = True
                        accumulated[i] = 0.
                        last_fill[i] = t
                        risk_orders += int(chosen[i])
                done[i] = expiry and q[i]==0.
                last_x[i] = 0. if done[i] else (q[i]-target)*price
        out[b,0] = net.sum()*NOTIONAL
        out[b,1] = costs.sum()*NOTIONAL
        out[b,2] = done.sum()
        out[b,3] = risk_orders
        if split_fees:
            out[b,4] = linear*NOTIONAL
    return out


def monthly(z,m,market,prices):
    groups = {g:ids for g,ids in obj.memberships(z,m) if g in obj.GROUPS}
    assert set(groups)==set(obj.GROUPS)
    unique = np.unique(np.concatenate([a.ravel() for a in groups.values()]))
    grid,period,args,raw = inputs(z,unique,market,prices,m)
    spot,sd,adv,lim,week,delta,width,gamma,fix,option,day = args
    paths = np.arange(len(unique)).reshape(-1,1)
    blank = np.zeros_like(paths)
    base,_ = ex.replay_menu(spot,sd,adv,lim,week,week,delta,fix,option,day,raw,raw,
                            np.array([ex.DAILY,ex.WEEK]),np.array([0.,.05]),width,gamma,np.empty(0,np.bool_))
    controls = []
    for r in range(2):
        got = replay(paths,blank,period,*grid,r+3,0.)
        assert (got[:,2]==1).all()
        np.testing.assert_allclose(got[:,:2],base[:,1,r,:2],atol=1e-6,rtol=0)
        controls.append(got[:,:2])
    gam = replay(paths,blank,period,*grid,2,0.)
    assert (gam[:,2]==1).all()
    out = {}
    with np.load(old.CACHE/f"{m}.npz") as ref:
        for g in ["small"]+[g for g in groups if g!="small"]:
            ids = np.searchsorted(unique,groups[g])
            for r in range(2):
                np.testing.assert_allclose(controls[r][ids].sum(axis=1),ref[g][:,r,:],atol=.001,rtol=0)
            phase = np.zeros_like(ids)
            j = (m//100-2013)*12+m%100-1
            for n in (10,20,40):
                p = np.random.default_rng([9000,n,j]).integers(n,size=ids.shape)
                phase[period[ids]==n] = p[period[ids]==n]
            h0 = .0002508591232163414 if g=="r50" else .000220669181424236
            a = replay(ids,phase,period,*grid,0,h0*.5)
            b = replay(ids,phase,period,*grid,1,h0*.25)
            assert (a[:,2]==ids.shape[1]).all() and (b[:,2]==ids.shape[1]).all()
            out[g] = np.stack([a[:,:2],b[:,:2],gam[ids,:2].sum(axis=1)],axis=1)
            out[g+"_g_fills"] = np.stack([a[:,3],b[:,3]],axis=1).astype(np.int32)
    temp = CACHE/f"{m}.partial.npz"
    np.savez(temp,rules=RULES,signal_clock=2,**out)
    temp.replace(CACHE/f"{m}.npz")
    print(m,flush=True)


if __name__=="__main__":
    set_num_threads(min(14,get_num_threads()))
    CACHE.mkdir(parents=True,exist_ok=True)
    def missing(m):
        path = CACHE/f"{m}.npz"
        if path.exists():
            with np.load(path) as archive:
                return "signal_clock" not in archive or int(archive["signal_clock"])!=2
        return True
    market = obj.market_inputs()
    prices = ex.Quotes(obj.ROOT,market,ex.verified_table)
    for path in sorted(obj.base.MONTHS.glob("*.npz")):
        m = int(path.stem.replace("-",""))
        if missing(m):
            with np.load(path,allow_pickle=True) as z:
                monthly(dict(z),m,market,prices)
    for m,z in obj.base.prepare_2025(market,obj.GROUPS):
        if missing(m):
            monthly(z,m,market,prices)
        if m==202511:
            break
