"""Matched random-100 weekend replay; keep the original study data and ledgers read-only."""
import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits
from numba import set_num_threads
from gamma_replay import batch

HERE=Path(__file__).resolve().parent
CMS=HERE.parents[1]
sys.path.insert(0,str(CMS/"studies/20261125_cn_module96"))
from market44 import market_window,index_prices,stock_loadings,MARKET_LABELS,MARKET_OUT,prev

CAPS=np.array([10,10,25,25,50,50])
MODES=np.array([0,1,0,1,0,1])

def call(s,sd,tau):
    scale=np.maximum(sd*np.sqrt(252*np.maximum(tau,0.)),1e-12)
    d1=(np.log(s)+(.02+126*sd**2)*np.maximum(tau,0.))/scale
    return np.where(tau<=0,np.maximum(s-1.,0.),s*ndtr(d1)-np.exp(-.02*tau)*ndtr(d1-scale))

def inputs(z,gaps):
    data,wt,week,_=prev.make_inputs(z,gaps)
    end=z.p.ret_dates.get_indexer(z.p.dates[z.ii[wt]])
    assert np.all(end>=60)
    returns=np.ascontiguousarray(z.p.ret[(end[:,None]+np.arange(-60,0))[:,:,None],z.valid].transpose(0,2,1))
    valid=np.isfinite(z.gamma)&np.isfinite(z.mid)&np.isfinite(z.delta)
    idx=np.maximum.accumulate(np.where(valid,np.arange(len(z.ii))[None,:],0),axis=1)[:,wt]
    names=np.arange(len(z.valid))[:,None]
    cash_gamma=(z.gamma[names,idx]*z.mid[names,idx]**2).T
    curvature=-.5*cash_gamma[:,:,None]*returns**2
    # Friday-close to next-open gross stock + short call marks with Friday's last observed volatility.
    closing=pd.DataFrame(z.close.T).ffill().to_numpy()[wt]
    sd=pd.DataFrame(z.sd.T).ffill().to_numpy()[wt]
    opening=closing+data[:,wt,13].T
    tau=(z.ann-z.p.dates[z.ii[wt]]).days.to_numpy()[:,None]/365.
    next_tau=(z.ann-z.p.dates[z.ii[wt]+1]).days.to_numpy()[:,None]/365.
    opt=call(closing,sd,tau)-call(opening,sd,next_tau)
    assert np.isfinite(returns).all() and np.isfinite(curvature).all()
    return np.ascontiguousarray(data.transpose(1,0,2)),returns,np.ascontiguousarray(curvature),np.ascontiguousarray(opt),week

def run():
    set_num_threads(int(os.environ.get("GAMMA_THREADS","5")))
    panel=prev.load()
    assert (prev.OUT/"gaps.npy").is_file()
    gaps=prev.overnight_prices(panel)
    price=index_prices()
    dest=HERE/"monthly"
    dest.mkdir(exist_ok=True)
    months=list(map(int,sys.argv[1:])) if len(sys.argv)>1 else prev.MONTHS
    for m in months:
        file=dest/f"{m}.npz"
        if file.exists():
            continue
        start=time.perf_counter()
        z=prev.prepare(panel,m)
        tape,returns,curvature,marks,week=inputs(z,gaps)
        weights=stock_loadings(z.hist,market_window(z,price))
        args=(tape,returns,curvature,marks,week,z.phase,weights,z.dt-z.start)
        ids=z.books["r100"]
        if m in [201301,201910,202511] and (MARKET_OUT/f"{m}.npz").is_file():
            oldraw,oldwe=batch(*args,ids[:1],np.array([50]),np.array([2]))
            oldcash=prev.cash_parts(oldraw,z.option[ids[:1]].sum(axis=1,keepdims=True))
            with np.load(MARKET_OUT/f"{m}.npz") as official:
                j=MARKET_LABELS.index("15RW-1M")
                np.testing.assert_allclose(oldcash[:,0],official["r100"][:1,j],atol=.002,rtol=0)
                np.testing.assert_allclose(oldwe[:,0,:,0],official["r100_week"][:1,j],atol=1e-5,rtol=0)
            print("variance baseline verified",m,flush=True)
        small=int(os.environ.get("GAMMA_TEST_BOOKS", "0"))
        if small:
            ids=ids[:small]
        raw,we=batch(*args,ids,CAPS,MODES)
        cash=prev.cash_parts(raw,z.option[ids].sum(axis=1,keepdims=True))
        assert np.isfinite(cash).all() and np.isfinite(we).all()
        assert (we[:,:,:,2]<=CAPS[None,:,None]).all() and (we[:,:,:,3]<=we[:,:,:,2]).all()
        assert np.allclose(we[:,:,:,1]-we[:,0:1,:,1],we[:,:,:,0]-we[:,0:1,:,0],atol=.002)
        if not small:
            tmp=file.with_suffix(".tmp.npz")
            np.savez(tmp,cash=cash,we=we,dates=z.p.dates[z.ii[week>=0]].to_numpy())
            tmp.replace(file)
        print(m,len(ids),round(time.perf_counter()-start,2),"s",cash[:,:,0].mean(axis=0).round(0),flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        run()
