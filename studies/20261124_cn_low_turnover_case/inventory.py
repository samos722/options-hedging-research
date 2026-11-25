"""Realized hedge inventories, delayed fills and stock/market correlation diagnostics."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

import analyze as a
from sources import csi300_closes

CACHE = a.CACHE.parent/"inventory_moments"
FEATURES = ["stock_prior5","index_prior5","stock_next","index_next"]


@lru_cache(maxsize=1)
def benchmark():
    return csi300_closes()


def moments(spot,dates,fix,ends,daily,band,index,members):
    # t is the close just traded. The signal used t-1. Next return starts at t.
    cross = np.zeros((1+len(FEATURES),1+len(FEATURES)))
    observations = 0
    for i,size in enumerate(members):
        t = np.arange(6,min(fix[i],ends[i]))
        t = t[(dates[i,t+1]-dates[i,t-6])==7]
        if len(t)<2:
            continue
        d = dates[i,t]
        gap = band[i,t+1,0]-daily[i,t+1,0]
        data = np.stack([spot[i,t-1]/spot[i,t-6]-1,index[d-1]/index[d-6]-1,
                         spot[i,t+1]/spot[i,t]-1,index[d+1]/index[d]-1])
        values = np.vstack((gap,data))
        values -= values.mean(axis=1,keepdims=True)
        cross += size*(values@values.T)
        observations += size*len(t)
    return cross,observations


def waiting(dates,ends,daily,band,members):
    histogram = np.zeros(1,dtype=np.int64)
    unobserved = 0
    for i,size in enumerate(members):
        at = np.arange(1,ends[i]+1)
        band_fills = at[band[i,at,1]>0]
        only_daily = at[(daily[i,at,1]>0)&(band[i,at,1]==0)]
        j = np.searchsorted(band_fills,only_daily,side="right")
        observed = j<len(band_fills)
        unobserved += size*int((~observed).sum())
        wait = dates[i,band_fills[j[observed]]]-dates[i,only_daily[observed]]
        assert (wait>0).all()
        if len(wait):
            bins = np.bincount(wait)
            if len(bins)>len(histogram):
                histogram = np.pad(histogram,(0,len(bins)-len(histogram)))
            histogram[:len(bins)] += size*bins
    return histogram,unobserved


def example(i,raw,args,market,base,band):
    spot,_,_,lim,week,delta,width,_,fix,_,day = args
    iso = market.index.strftime("%Y%m%d").to_numpy(int)
    ticket = np.flatnonzero(iso[day[i,:fix[i]]]==20240104).item()
    first_adjust = next(t for t in range(ticket+1,fix[i]) if band[i,t,1]>0)
    j = np.arange(max(15,first_adjust+2))
    assert j[-1]<fix[i]
    units = a.tr.ex.NOTIONAL*spot[i,j]/raw[i,j]
    prev = np.maximum(0,j-1)
    lag_unit = a.tr.ex.NOTIONAL*spot[i,prev]/raw[i,prev]
    daily_q,ww_q = base[i,j+1,0],band[i,j+1,0]
    shares = np.rint(np.column_stack((daily_q,ww_q))*units[:,None]).astype(int)
    gross = (band[i,j,0]-base[i,j,0])*a.tr.ex.NOTIONAL*(spot[i,j]-spot[i,prev])
    return pd.DataFrame(dict(date=iso[day[i,j]],price=raw[i,j],csi300=benchmark().to_numpy()[day[i,j]],
        signal_date=np.where(j>0,iso[day[i,prev]],0),target_delta=delta[i,prev],
        target_shares=delta[i,prev]*lag_unit,half_shares=width[i,prev]*a.width_scale()*lag_unit,
        week_check=week[i,j].astype(int),limit_flag=lim[i,j],daily_shares=shares[:,0],ww_shares=shares[:,1],
        daily_order=np.rint((daily_q-base[i,j,0])*units).astype(int),
        ww_order=np.rint((ww_q-band[i,j,0])*units).astype(int),gap_shares=shares[:,1]-shares[:,0],
        holding_difference_cny=gross,cumulative_cny=np.cumsum(gross)))


def replay(z,m,market,quotes):
    _,ids,loc,raw,args,(base,de,_),(band,we,_) = a.paired_month(z,m,market,quotes)
    spot,_,_,_,_,_,_,_,fix,_,day = args
    ends = np.maximum(de,we)
    ix = benchmark()
    assert ix.index.equals(market.index)
    members = np.bincount(loc.ravel(),minlength=len(ids))
    stats,n = moments(spot,day,fix,ends,base,band,ix.to_numpy(),members)
    durations,unobserved = waiting(day,ends,base,band,members)
    output = dict(moments=stats,intervals=n,wait=durations,unobserved=unobserved)
    if m==202401:
        i = np.flatnonzero(z["code"][ids].astype(str)=="300174").item()
        path = example(i,raw,args,market,base,band)
        output.update(path=path.to_records(index=False))
    tmp = CACHE/f"{m}.partial.npz"
    np.savez(tmp,**output)
    tmp.replace(CACHE/f"{m}.npz")


def distributions(files):
    total = np.zeros((1+len(FEATURES),1+len(FEATURES)))
    counts = []
    n = 0
    missing = 0
    for f in files:
        with np.load(f) as z:
            total += z["moments"]
            counts.append(z["wait"])
            n += int(z["intervals"])
            missing += int(z["unobserved"])
    corr = total / np.sqrt(np.outer(total.diagonal(),total.diagonal()))
    assert np.isfinite(corr).all() and (np.abs(corr)<=1+1e-12).all()
    coef = corr[0,1:]
    stock_next,market_next = 3,4
    partial = (corr[0,stock_next]-corr[0,market_next]*corr[stock_next,market_next])/np.sqrt(
        (1-corr[0,market_next]**2)*(1-corr[stock_next,market_next]**2))
    frequency = np.sum([np.pad(c,(0,max(map(len,counts))-len(c))) for c in counts],axis=0)
    cum = np.cumsum(frequency)
    q50,q90 = np.searchsorted(cum,np.ceil(cum[-1]*np.array([.5,.9])))
    row = dict(zip(FEATURES,coef,strict=True))
    return dict(**row,stock_reversal=corr[1,stock_next],market_adjusted_next=partial,weighted_intervals=n,matched_waits=int(cum[-1]),unmatched_waits=missing,
                median_sessions=q50,p90_sessions=q90,within5_share=frequency[:6].sum()/cum[-1])


def score(check):
    files = sorted(CACHE.glob("??????.npz"))
    expected = [y*100+j for y in range(2013,2026) for j in range(1,12 if y==2025 else 13)]
    assert [int(f.stem) for f in files]==expected
    with np.load(CACHE/"202401.npz") as z:
        path = pd.DataFrame.from_records(z["path"])
    path["limit_flag"] = path.limit_flag.astype(float)
    path["daily_filled_shares"] = path.daily_order.cumsum()
    path["ww_filled_shares"] = path.ww_order.cumsum()
    path["filled_gap"] = path.ww_filled_shares-path.daily_filled_shares
    t = path.set_index("date")
    assert (t.loc[20240104,["daily_order","ww_order","gap_shares"]].to_numpy()==[-1600,0,1600]).all()
    np.testing.assert_allclose(t.loc[20240105,"holding_difference_cny"],416,atol=.02,rtol=0)
    assert (path.ww_shares-path.daily_shares==path.gap_shares).all()
    rows = [dict(year=y,**distributions([f for f in files if int(f.stem)//100==y])) for y in range(2013,2026)]
    rows.append(dict(year=0,**distributions(files)))
    cal = pd.read_csv(a.HERE/"calendar.csv").query("full_window").copy()
    assert cal.realized_month.is_unique and cal.csi300_pct.notna().all()
    regimes = []
    for label,x in [("index_return",cal.csi300_pct),("index_absolute_return",cal.csi300_pct.abs())]:
        regimes.append(dict(feature=label,months=len(cal),pearson=x.corr(cal.holding),spearman=x.corr(cal.holding,method="spearman")))
    for frame,name in [(path,"inventory_path"),(pd.DataFrame(rows),"inventory_stats"),(pd.DataFrame(regimes),"market_correlations")]:
        a.save(frame,name,check)
    print("Reconciled the January ticket and scored 155 paired issuance months.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay",action="store_true")
    parser.add_argument("--check",action="store_true")
    opts = parser.parse_args()
    if opts.replay:
        a.tr.previous.run_months(CACHE,replay)
    score(opts.check)
