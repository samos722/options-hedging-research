"""Physical replays of the 11/branch risk triggers, macro/calendar variants and companion index-proxy ledgers."""
import sys
from functools import lru_cache
import numpy as np
import pandas as pd
from numba import set_num_threads
from paths import CACHE, HERE, N, ex, obj, previous, old, prepared, save
sys.path.insert(0,str(HERE.parent/"20261124_cn_book_trigger"))
import replay_trigger as rt

@lru_cache(maxsize=1)
def policy_flags():
    prices = pd.read_csv(obj.ROOT/"data/china_epu_mainland.csv")
    index = pd.PeriodIndex.from_fields(year=prices.year,month=prices.month,freq="M")
    series = pd.Series(prices.EPU.to_numpy(),index=index)
    return series

def macro_masks(market):
    per = market.index.to_period("M")
    series = policy_flags()
    result = {}
    for name,p,lag in (("E1",.8,2),("E1q70",.7,2),("E1q90",.9,2),("E1l3",.8,3),("E1r60",.8,2)):
        known = series.reindex(per-lag).to_numpy()
        cut = (series.rolling(60).quantile(p).reindex(per-lag).to_numpy() if name=="E1r60"
               else series.loc["2016":"2020"].quantile(p))
        result[name] = (per>=pd.Period("2019-01","M")) & (known>cut)
    return result

def branch(z,m,market,prices):
    groups = {g:b for g,b in obj.memberships(z,m) if g in obj.GROUPS}
    ids = np.unique(np.concatenate([b.ravel() for b in groups.values()]))
    grid,period,args,raw = rt.inputs(z,ids,market,prices,m)
    s,sd,adv,lim,week,delta,width,gamma,fix,opt,day = args
    labels = rt.RULES+["E20"]
    other = {}
    dates = np.maximum(day,0)
    weekday = market.index.dayofweek.to_numpy()
    for key,dow in (("C2t",1),("C2h",3)):
        other[key] = (week | (weekday[dates]==dow),.05)
    for key,mask in macro_masks(market).items():
        other[key] = (week | mask[dates],.05)
    for key,h in (("week025",.025),("week075",.075),("week10",.1)):
        other[key] = (week,h)
    stocks = []
    for mask,h in other.values():
        o,_ = ex.replay_menu(s,sd,adv,lim,mask,week,delta,fix,opt,day,raw,raw,np.array([ex.WEEK]),np.array([h]),
                             width,gamma,np.empty(0,np.bool_),True)
        assert (o[:,1,0,3]==1).all()
        stocks.append(o[:,1,0][:,[0,1,4]])
    o = rt.replay(np.arange(len(ids)).reshape(-1,1),np.zeros((len(ids),1),int),period,*grid,2,0.,True)
    assert (o[:,2]==1).all()
    gam = o[:,[0,1,4]]
    j = (m//100-2013)*12+m%100-1
    packed = {}
    with np.load(rt.CACHE/f"{m}.npz") as ref:
        for g,books in groups.items():
            loc = np.searchsorted(ids,books)
            ph = np.zeros_like(loc)
            for n in (10,20,40):
                p = np.random.default_rng([9000,n,j]).integers(n,size=loc.shape)
                ph[period[loc]==n] = p[period[loc]==n]
                if n==20:
                    ph20 = p
            h0 = .0002508591232163414 if g=="r50" else .000220669181424236
            def run(phase,periods,mode,h):
                out = rt.replay(loc,phase,periods,*grid,mode,h,True)
                assert (out[:,2]==loc.shape[1]).all()
                return out[:,[0,1,4]]
            a = run(ph,period,0,h0*.5)
            b = run(ph,period,1,h0*.25)
            c = gam[loc].sum(axis=1)
            e = run(ph20,np.full_like(period,20),0,h0*.5)
            packed[g] = np.stack([a,b,c,e]+[stock[loc].sum(axis=1) for stock in stocks],axis=1)
            np.testing.assert_allclose(packed[g][:,:3,:2],ref[g],atol=.001,rtol=0)
    save(CACHE/"branch",m,labels+list(other),packed)

def overlay(z,m,market,prices):
    shared = obj.shared
    groups,ids,cal,units = prepared(z,m,market,prices)
    s,sd,adv,lim,week,delta,width,gamma,fix,opt,day = cal[4]
    valid = np.flatnonzero(z["dm"][:,0]==z["first_session"])
    pos = np.searchsorted(valid,ids)
    phase = np.random.default_rng([9100,m]).integers(0,420,len(valid))[pos]
    held,out = shared.positions(s,sd,adv,lim,week,delta,fix,opt,day,shared.KIND,shared.PARAM,phase,units)
    stock = out[:,:,[0,1,3]]*N
    first = cal[6]
    index = index_series(market)
    series = index[first:day.max()+1]
    gap,_ = shared.by_market_day(held,s,day,first,len(series))
    # The published equal-weight proxy uses the full opening cohort including names outside these books.
    dm = z["dm"][valid]
    marks = z["S"][valid].astype(float)
    d = cal[5].searchsorted(dm[:,1:]) - first
    live = (dm[:,1:]>0)&(dm[:,1:]<=cal[5][day.max()])
    ew = np.bincount(d[live],(marks[:,1:][live]/marks[:,:-1][live]-1),minlength=len(series))
    ew /= np.maximum(1,np.bincount(d[live],minlength=len(series)))
    history = z["history"][valid]
    betas = [shared.betas(history,history.mean(axis=0))[pos],shared.betas(history,index[first-60:first])[pos]]
    output = {}
    with np.load(old.CACHE/f"{m}.npz") as ref:
        for g,books in groups.items():
            loc = np.searchsorted(ids,books)
            np.testing.assert_allclose(stock[loc,0,:2].sum(axis=1),ref[g][:,0],atol=.001,rtol=0)
            n = books.shape[1]
            rows = []
            for k in range(3):
                base = stock[loc,k+1].sum(axis=1)
                exposures = [shared.book_mean(np.ascontiguousarray(b[:,None]*gap[k]),loc) for b in betas]
                for j,(b,returns,only) in enumerate(((exposures[0],ew,False),(exposures[1],series,False),(exposures[1],series,True))):
                    gain,turn = shared.overlay(b,returns,only)
                    charge = turn*(0 if j==0 else .0002)*n*N
                    rows.append(base+np.column_stack([gain*n*N-charge,charge,charge]))
            output[g] = np.stack(rows,axis=1)
    labels = [r+"_"+o for r in shared.SLOW for o in shared.OVERLAYS]
    save(CACHE/"overlay",m,labels,output)

_index = None
def index_series(market):
    global _index
    if _index is None:
        _index = obj.shared.index_returns(market)[0]
    return _index

if __name__=="__main__":
    set_num_threads(5)
    mode = sys.argv[1]
    previous.run_months(CACHE/mode,{"branch":branch,"overlay":overlay}[mode])
