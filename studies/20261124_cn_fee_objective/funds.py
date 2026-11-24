"""Screen archived ETF overlays on matched vintages where daily fund prices and prehistory exist."""
import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from paths import CACHE, N, ex, obj, old, previous, prepared, save
from fund_sources import DATA

TICKERS = ("159915","510300","510500","159845","159939")
FUND_DIR = "funds_verified"
PERIODS = (2,3,5,7,10,15,20,30,40,60)
NAMES = [f"every{n}" for n in PERIODS]+["open_close","no_stock"]
OVER = [(r,"daily",1,0.) for r in NAMES]
OVER += [(r,f"gap{h:02}",1,h/100) for r in NAMES for h in (1,2,3,5,10,20)]
OVER += [(f"every{p}",f"step{n}",n,0.) for p in (10,15,20) for n in (5,10,20)]
OVER += [(f"every{p}","weekend",0,0.) for p in (10,15,20)]
fund_cache = {}

def fund_data(code,market):
    if code in fund_cache:
        return fund_cache[code]
    df = pd.read_csv(DATA/f"{code}.csv",parse_dates=["date"]).set_index("date").reindex(market.index)
    df["r"] = df.adjusted.pct_change(fill_method=None)
    df["vol"] = df.r.rolling(20).std().shift()
    df["adv"] = df.amount.rolling(20).mean().shift()
    fund_cache[code] = df
    return df

@njit(cache=True,parallel=True)
def fund_ledger(targets,source,step,h,week,rr,raw,sd,adv,volume,split,unit):
    # targets are stock beta-gap observations at the previous close. Fund inventory is marked to total return.
    out = np.zeros((len(targets),len(source),3))
    for b in prange(len(targets)):
        for j in range(len(source)):
            market_value,net,cost,linear = 0.,0.,0.,0.
            last = len(rr)-1
            for t in range(1,len(rr)):
                net += market_value*rr[t]-abs(market_value)*(.02 if market_value>=0 else .08)/252
                market_value *= 1+rr[t]
                target = targets[b,source[j],t-1]*unit
                if step[j]==0 and not week[t]:
                    target = 0.
                before = market_value/(1+rr[t])
                if volume[t]<=0:
                    continue
                if t==last:
                    target = 0.
                elif (step[j]>1 and t%step[j]!=0) or abs(target-before)<=h[j]*unit:
                    continue
                if target==0.:
                    order = -market_value
                else:
                    # Specify ETF lots using yesterday's quoted price and pre-close inventory value.
                    order = np.sign(target-before)*np.floor(abs(target-before)*split[t]/(100*raw[t-1])+.5)*100*raw[t]
                if order:
                    root = np.sqrt(abs(order)/adv[t]+1e-10)
                    lin = abs(order)*(.0002 if order>0 else .0007)
                    paid = lin+abs(order)*.2*sd[t]*root*min(1.,root/np.sqrt(.001))
                    market_value += order
                    net -= paid
                    linear += lin
                    cost += paid
            out[b,j] = np.array([net,cost,linear])
    return out

def monthly(z,m,market,prices):
    groups,ids,cal,units = prepared(z,m,market,prices)
    s,sd,adv,lim,week,delta,width,gamma,fix,opt,day = cal[4]
    valid = np.flatnonzero(z["dm"][:,0]==z["first_session"])
    pos = np.searchsorted(valid,ids)
    phase = np.random.default_rng([9100,m]).integers(0,420,len(valid))[pos]
    shared = obj.shared
    kinds = np.array([shared.DAILY]+[shared.EVERY]*len(PERIODS)+[shared.BAND])
    params = np.array([0,*PERIODS,9.])
    held,stock = shared.positions(s,sd,adv,lim,week,delta,fix,opt,day,kinds,params,phase,units)
    # An unhedged short option has exactly its premium less its cash settlement.
    stock = np.concatenate([stock,np.column_stack([opt,np.zeros((len(opt),3))])[:,None]],axis=1)[:,:,[0,1,3]]*N
    first = cal[6]
    end_tick = np.where((np.arange(s.shape[1])>=fix[:,None])&(day>=0)&(lim>=0),day,np.iinfo(np.int32).max).min(axis=1)
    last = int(end_tick.max())+1
    length = last-first+1
    if last>=len(market):
        length = len(market)-first
    # Force a closing transaction after the last observable stock gap; explicitly require fund quotes then.
    all_held = np.concatenate([held,np.zeros_like(held[:1])])
    gap,_ = shared.by_market_day(all_held,s,day,first,int(day.max()-first+1))
    gap = np.pad(gap,((0,0),(0,0),(0,max(0,length-gap.shape[-1]))))[:,:,:length]
    marketweek = market.index.to_period("W-FRI")
    wk = np.r_[marketweek[1:]!=marketweek[:-1],True][first:first+length]
    extra = {}
    ctl = {}
    for g,books in groups.items():
        loc = np.searchsorted(ids,books)
        ctl[g] = stock[loc].sum(axis=1)
    with np.load(old.CACHE/f"{m}.npz") as ref:
        for g in groups:
            np.testing.assert_allclose(ctl[g][:,0,:2],ref[g][:,0],atol=.001,rtol=0)
    idx = np.array([NAMES.index(r) for r,_,_,_ in OVER])
    steps = np.array([p for _,_,p,_ in OVER])
    bands = np.array([h for _,_,_,h in OVER])
    for code in TICKERS:
        df = fund_data(code,market)
        pre = df.r.iloc[first-60:first].to_numpy()
        tape = df.iloc[first:first+length]
        if tape.volume.iloc[-1]<=0 or len(pre)!=60 or not np.isfinite(pre).all() or not np.isfinite(tape[["raw","r","vol","adv"]]).all().all() or (tape.adv<=0).any():
            continue
        beta = shared.betas(z["history"][ids],pre)
        for g,books in groups.items():
            if code=='159939' and g!='ind_elec':
                continue
            loc = np.searchsorted(ids,books)
            target = np.stack([shared.book_mean(np.ascontiguousarray(beta[:,None]*a),loc) for a in gap],axis=1)
            unit = N*books.shape[1]
            addition = fund_ledger(target,idx,steps,bands,wk,tape.r.to_numpy(),tape.raw.to_numpy(),
                                   tape.vol.to_numpy(),tape.adv.to_numpy(),tape.volume.to_numpy(),tape.split.to_numpy(),unit)
            extra[code+"_"+g] = ctl[g][:,idx+1]+addition
    stock_keys = ["no_stock","every30","every40","every60"]
    primary = {g:c[:,[NAMES.index(k)+1 for k in stock_keys]] for g,c in ctl.items()}
    slow_file = CACHE/"slow"/f"{m}.npz"
    if slow_file.exists():
        with np.load(slow_file) as prior:
            for g in groups:
                np.testing.assert_allclose(primary[g],prior[g],atol=.001,rtol=0)
    else:
        save(CACHE/"slow",m,stock_keys,primary)
    save(CACHE/FUND_DIR,m,[r+"_"+tag for r,tag,_,_ in OVER],extra)

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part",type=int,default=0)
    parser.add_argument("--parts",type=int,default=1)
    args = parser.parse_args()
    assert 0<=args.part<args.parts
    set_num_threads(4)
    (CACHE/"slow").mkdir(parents=True,exist_ok=True)
    previous.run_months(CACHE/FUND_DIR,monthly,lambda m:(12*(m//100)+m%100)%args.parts==args.part)
