"""Pair pre-issuance stock correlations with the original hedge outcomes and replay the April case."""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import monthly as study

a = study.a
HERE = study.HERE


def book_correlations(history, members):
    """Sum of off-diagonal correlations using the squared norm of summed unit vectors."""
    ids, loc = np.unique(members,return_inverse=True)
    loc = loc.reshape(members.shape)
    h = np.asarray(history[ids],dtype=float)
    assert h.shape[1]==60
    h = h-h.mean(axis=1,keepdims=True)
    norm = np.linalg.norm(h,axis=1)
    valid = np.isfinite(norm) & (norm>0)
    unit = np.zeros_like(h)
    unit[valid] = h[valid]/norm[valid,None]
    n = valid[loc].sum(axis=1)
    assert np.all(n>=2)
    total = unit[loc].sum(axis=1)
    rho = (np.sum(total*total,axis=1)-n)/(n*(n-1))
    # Verify independently for one 100-name book in every cohort.
    one = h[loc[0][valid[loc[0]]]]
    mat = np.corrcoef(one)
    np.testing.assert_allclose(rho[0],mat[np.triu_indices(len(one),1)].mean(),atol=1e-11)
    return rho,n


@lru_cache(maxsize=1)
def earlier_archive():
    from inputs import P3
    records = pd.read_csv(P3/"final_book314/feats_h1315.csv",usecols=["code"],dtype=str)
    codes = np.unique(records.code)
    with np.load(P3/"final_book292/cal_h1315.npz") as arc:
        np.testing.assert_array_equal(codes[arc["cidx"]],records.code)
        return codes,arc["cal"],arc["Rc"],arc["first"]


def history_for(z,m,members,market):
    cached = z["history"]
    if m not in (201512,201601,201602,201603,201604,201605):
        assert not np.all(np.diff(cached,axis=1)==0,axis=0).any()
        return cached
    codes,cal,rc,first = earlier_archive()
    used = np.unique(members)
    names = z["code"][used].astype(str)
    idx = np.searchsorted(codes,names)
    np.testing.assert_array_equal(codes[idx],names)
    end = np.searchsorted(cal,m*100+1)
    calendar = market.index.strftime("%Y%m%d").to_numpy(int)
    t = np.searchsorted(calendar,m*100+1)
    np.testing.assert_array_equal(cal[end-60:end],calendar[t-60:t])
    h = rc[idx,end-60:end].astype(float)
    h -= h.mean(axis=1,keepdims=True)
    h[end-first[idx]<20] = 0
    if m in (201512,201605):
        np.testing.assert_allclose(h,cached[used],rtol=1e-6,atol=1e-8)
        return cached
    assert not np.all(np.diff(h,axis=1)==0,axis=0).any()
    corrected = cached.astype(float,copy=True)
    corrected[used] = h
    return corrected


def cross_section(z,m,target,market):
    members = next(b for group,b in a.tr.obj.memberships(z,m) if group=="small")
    assert members.shape==(500,100)
    rho,n = book_correlations(history_for(z,m,members,market),members)
    with np.load(a.CACHE/f"{m}.npz") as data:
        books = data["books"]
    assert books.shape==(500,2)
    overall = a.describe(books)
    np.testing.assert_allclose([overall["net"],overall["tail_gain"]],[target.mean_gain,target.tail_gain],atol=1e-8)
    order = np.argsort(rho,kind="stable")
    row = dict(issued=m,rho=rho.mean(),valid_names_min=int(n.min()),valid_names_mean=n.mean(),
               mean_gain=target.mean_gain,tail_gain=target.tail_gain)
    for key,s in (("low",order[:160]),("high",order[-160:])):
        scores = a.describe(books[s])
        row.update({key+"_rho":rho[s].mean(),key+"_mean_gain":scores["net"],key+"_tail_gain":scores["tail_gain"]})
    return row


def cohorts(market):
    ref = pd.read_csv(HERE/"monthly.csv").set_index("issued")
    out = {}
    for path in sorted(a.tr.obj.base.MONTHS.glob("*.npz")):
        m = int(path.stem.replace("-",""))
        if m in ref.index:
            with np.load(path,allow_pickle=True) as z:
                out[m] = cross_section(z,m,ref.loc[m],market)
    if len(out)<len(ref):
        for m,z in a.tr.obj.base.prepare_2025(market,a.tr.obj.GROUPS):
            if m in ref.index and m not in out:
                out[m] = cross_section(z,m,ref.loc[m],market)
            if m==202511:
                break
    assert sorted(out)==list(ref.index)
    frame = pd.DataFrame([out[m] for m in sorted(out)])
    frame["third"] = pd.qcut(frame.rho,3,labels=["low","middle","high"])
    return frame


def correlations(x,y):
    x = x-x.mean(axis=1,keepdims=True)
    y = y-y.mean(axis=1,keepdims=True)
    return (x*y).sum(axis=1)/np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))


def associations(frame):
    x = frame.rho.to_numpy()
    t = frame.tail_gain.to_numpy()
    m = frame.mean_gain.to_numpy()
    dt = (frame.high_tail_gain-frame.low_tail_gain).to_numpy()
    dm = (frame.high_mean_gain-frame.low_mean_gain).to_numpy()
    rng = np.random.default_rng(162023)
    n = len(frame)
    rows = []
    for block in [0,12,24]:
        if block:
            starts = rng.integers(0,n-block+1,size=(3000,int(np.ceil(n/block))))
            ix = (starts[:,:,None]+np.arange(block)).reshape(len(starts),-1)[:,:n]
        else:
            ix = np.arange(n)[None,:]
        vals = {"pearson_tail":correlations(x[ix],t[ix]),"spearman_tail":correlations(rankdata(x[ix],axis=1),rankdata(t[ix],axis=1)),
                "pearson_mean":correlations(x[ix],m[ix]),"spearman_mean":correlations(rankdata(x[ix],axis=1),rankdata(m[ix],axis=1)),
                "within_tail_bp":dt[ix].mean(axis=1),"within_mean_bp":dm[ix].mean(axis=1)}
        for metric,v in vals.items():
            lo,hi = np.quantile(v,[.025,.975])
            rows.append(dict(block_months=block,metric=metric,estimate=v.mean(),low=lo,high=hi))
    return pd.DataFrame(rows)


def april_case(market):
    m = 202308
    z = study.load_cohort(m,market)
    quotes = a.tr.ex.Quotes(a.tr.obj.ROOT,market,a.tr.ex.verified_table)
    _,ids,loc,_,args,(base,ed,d),(ww,ew,w) = a.paired_month(z,m,market,quotes)
    spot,*_,days=args
    stop=np.maximum(ed,ew)
    cohort=np.argsort(w[:,0],kind="stable")[:25]
    weights=np.bincount(loc[cohort].ravel(),minlength=len(ids))/loc[cohort].size
    focal=(z["code"][ids].astype(str)=="300641").nonzero()[0].item()
    assert abs(weights[focal]-.01)<1e-12
    dates=market.index
    april=np.flatnonzero((dates.year==2024)&(dates.month==4))
    axis=np.r_[april[0]-1,april]
    assert np.all(np.diff(axis)==1)
    px=np.zeros((len(axis),len(ids)))
    cash=np.zeros_like(px)
    for i in np.flatnonzero(weights):
        steps=np.arange(stop[i]+1)
        tick=days[i,steps]
        assert np.all(np.diff(tick)>0) and tick[0]<=axis[0]<=axis[-1]<=tick[-1]
        last=np.searchsorted(tick,axis,side="right")-1
        px[:,i]=spot[i,last]
        s=steps[(tick>=axis[0])&(tick<=axis[-1])]
        change=(ww[i,s,0]-base[i,s,0])*(spot[i,s]-spot[i,s-1])*10000
        cash[days[i,s]-axis[0],i]=weights[i]*change
    focal_px=px[:,focal]
    all_px=px@weights
    rest_px=(all_px-weights[focal]*focal_px)/(1-weights[focal])
    gross=cash.sum(axis=1)
    ref=pd.read_csv(HERE/"daily_path.csv",parse_dates=["date"]).set_index("date").loc[dates[axis]]
    np.testing.assert_allclose(gross,ref.holding,atol=1e-8,rtol=0)
    np.testing.assert_allclose(all_px*100,ref.basket,atol=1e-8,rtol=0)
    out=pd.DataFrame(dict(date=dates[axis],stock_index=100*focal_px/focal_px[0],
                          rest_index=100*rest_px/rest_px[0],csi300_index=100*ref.csi300.to_numpy()/ref.csi300.iloc[0],
                          stock_cash_bp=cash[:,focal],rest_cash_bp=gross-cash[:,focal],total_cash_bp=gross))
    out.loc[0,["stock_cash_bp","rest_cash_bp","total_cash_bp"]]=0  # March close provides the price base.
    example=pd.read_csv(HERE/"stock_example.csv").iloc[0]
    np.testing.assert_allclose(out.stock_cash_bp.sum(),example.stock_month_contribution_bp,atol=1e-8)
    return out


def case_stats(path):
    ret=path[["stock_index","rest_index","csi300_index"]].pct_change().iloc[1:]
    pnl=path.iloc[1:]
    return dict(sessions=len(ret),stock_rest_return_corr=ret.stock_index.corr(ret.rest_index),
                stock_index_return_corr=ret.stock_index.corr(ret.csi300_index),
                stock_rest_hedge_corr=pnl.stock_cash_bp.corr(pnl.rest_cash_bp),
                stock_return_pct=path.stock_index.iloc[-1]-100,rest_return_pct=path.rest_index.iloc[-1]-100,
                index_return_pct=path.csi300_index.iloc[-1]-100,stock_holding_bp=pnl.stock_cash_bp.sum(),
                rest_holding_bp=pnl.rest_cash_bp.sum(),total_holding_bp=pnl.total_cash_bp.sum())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    check=p.parse_args().check
    market=a.tr.obj.market_inputs()
    frame=cohorts(market)
    summary=associations(frame)
    path=april_case(market)
    for name,data in (("corr_months",frame),("corr_associations",summary),("corr_april",path)):
        study.save(name,data,check)
    print(case_stats(path))
    print(summary.round(3).to_string(index=False))
    print(frame.groupby("third",observed=True).agg(months=("issued","count"),lost=("tail_gain",lambda x:(x<0).sum()),
          min_corr=("rho","min"),max_corr=("rho","max"),mean_tail_bp=("tail_gain","mean")))
    print("Minimum usable names per book",frame.valid_names_min.min(),"average",frame.valid_names_mean.mean())
