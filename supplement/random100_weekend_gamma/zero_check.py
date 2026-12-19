"""No discretionary weekend orders; retain regular and CSI-300 beta orders. Check selection against enumeration."""
import time
import numpy as np
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from gamma_experiment import HERE,prev,inputs,index_prices,stock_loadings,market_window,MARKET_LABELS,MARKET_OUT
from gamma_replay import batch,select

def check_ranking(hist,gamma):
    # Use the first real book's returns and stock gamma; generate both directions of test orders.
    rng=np.random.default_rng(4481)
    n=len(hist)
    for k in range(24):
        cap=(10,25,50)[k%3]
        x=rng.normal(0,.04,n)
        path=x@hist+(gamma if k%2 else 0.)
        delta=-x*rng.uniform(0,1,n)
        fee=abs(delta)*.00045
        chosen=np.zeros(n,bool)
        path_fast=path.copy()
        select(path_fast,hist,delta.copy(),delta,np.zeros(n),chosen,cap,fee.copy())
        # Brute-force exact ES after every available order and every round.
        used=np.zeros(n,bool)
        for _ in range(cap):
            old=np.partition(path,2)[:3].sum()
            trial=path[None,:]+delta[:,None]*hist
            score=np.partition(trial,2,axis=1)[:,:3].sum(axis=1)-old-3*fee
            score[used]=-np.inf
            i=int(np.argmax(score))
            if score[i]<=1.e-15: break
            path=trial[i]
            used[i]=True
        np.testing.assert_array_equal(chosen,used)
        np.testing.assert_allclose(path_fast,path,atol=1e-13,rtol=0)

if __name__=="__main__":
    set_num_threads(2)
    with threadpool_limits(limits=1,user_api="blas"):
        panel=prev.load()
        price=index_prices()
        original=prev.overnight_prices(panel)
        out=HERE/"zero"
        out.mkdir(exist_ok=True)
        for m in prev.MONTHS:
            target=out/f"{m}.npz"
            if target.exists(): continue
            z=prev.prepare(panel,m)
            tape,ret,curv,marks,week=inputs(z,original)
            weights=stock_loadings(z.hist,market_window(z,price))
            ids=z.books["r100"]
            if m==201301:
                check_ranking(ret[4,ids[0]],curv[4,ids[0]].sum(axis=0))
                print("24 exhaustive selection checks passed",flush=True)
            raw,we=batch(tape,ret,curv,marks,week,z.phase,weights,z.dt-z.start,ids,np.array([0]),np.array([0]))
            cash=prev.cash_parts(raw,z.option[ids].sum(axis=1,keepdims=True))
            if m in [201301,201501,201701,201910,202511] and (MARKET_OUT/f"{m}.npz").is_file():
                with np.load(MARKET_OUT/f"{m}.npz") as ref:
                    j=MARKET_LABELS.index("15RW-0M")
                    np.testing.assert_allclose(cash[:,0],ref["r100"][:,j],atol=.002,rtol=0)
                    np.testing.assert_allclose(we[:,0,:,0],ref["r100_week"][:,j],atol=1.e-5,rtol=0)
                print(m,"500 books match archived no-extra schedule",flush=True)
            assert np.isfinite(cash).all() and np.isfinite(we).all() and not np.any(we[:,:, :,2:])
            tmp=target.with_suffix(".tmp.npz")
            np.savez(tmp,cash=cash,we=we[:,:,:,:2])
            tmp.replace(target)
            if m%100==12: print(m,flush=True)
