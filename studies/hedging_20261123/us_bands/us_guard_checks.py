"""Check the stress identity, continuous upper bound and causal execution on an independent oracle."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import numpy as np

from us_bands.us_guard_optimizer import RULES, SHOCK, TradeProblem, choose, stress_values
from us_bands.us_guard_study import METHODS
from us_portfolios.us_joint_data import load
from us_joint_hedge import BP, Market, Scenarios, commission, full_order
from us_joint_run import Account, replay


def small_oracle():
    rng=np.random.default_rng(2026112351)
    cases=0
    for repeat in range(30):
        m=Market.__new__(Market)
        m.n=2
        m.net_notional=10000.
        m.dates=list(range(11))
        spot=np.array([97.,108.,65.,84.])
        half=np.array([.00032,.00045,.00002,.00004])
        ret=rng.normal(0,.017,(40,4))
        m.cov=np.cov(ret,rowvar=False); m.stock_cov=np.ascontiguousarray(m.cov[:2,:2])
        prior=SimpleNamespace(held=np.array([2.,1.,0.,0.]),cash=-240.,receivable=.2)
        book=SimpleNamespace(held=np.array([1.,2.,0.,0.]),cash=prior.cash-11.+[0.,3.,-5.][repeat%3],receivable=.2)
        inputs=(spot,np.array([3.,1.]),np.array([3.,3.,2.,2.]),half,True)
        ref_order=full_order(prior,inputs)
        liability=80.+100*np.maximum(ret[:,0]+ret[:,1],0)
        sc=Scenarios(np.broadcast_to(spot,(40,4)),(1+ret)*spot,liability,half,.0001,.0002)
        budget=sc.score(ref_order[None,:],prior)[0][0]
        for guard in [False,True]:
            p=TradeProblem(m,book,inputs,sc,budget,prior,ref_order,guard)
            all_orders=np.array(list(product(*(range(int(l),int(h)+1) for l,h in zip(p.low,p.high)))))
            all_orders=all_orders[p.admissible(all_orders)]
            risk,mu=sc.score(all_orders,book)
            stress,_,_=stress_values(book,prior,ref_order,spot,half,sc.first_rate,all_orders,1.)
            independent=[]
            for u in all_orders:
                cash=book.cash-.0001*max(-book.cash,0)-u@spot-commission(u)-abs(u)@(spot*(half+.0001))
                bank=prior.cash-.0001*max(-prior.cash,0)-ref_order@spot-commission(ref_order)-abs(ref_order)@(spot*(half+.0001))
                independent.append(min(cash-bank+book.receivable-prior.receivable+
                       (book.held+u-prior.held-ref_order)@(spot*(1+r)) for r in [-SHOCK,SHOCK]))
            np.testing.assert_allclose(stress,independent,atol=1e-9)
            violation=np.maximum(0,risk-budget)
            if guard:
                violation=np.maximum(violation,-stress)
            _,slack,bound=p.solve()
            assert slack <=min(violation)+1e-6
            feasible=violation<1e-7
            if feasible.any():
                assert bound+1e-6>=mu[feasible].max()
                cases+=1
            actual,log=choose(m,book,inputs,sc,budget,prior,ref_order,optimize=True,guarded=guard)
            idx=np.flatnonzero((all_orders==actual).all(axis=1))
            assert len(idx)==1 and (violation[idx[0]]<=1e-7)==(not log["infeasible"])
    assert 0<cases<60
    print("Verified 60 small exact integer enumerations; feasible original problems:",cases)


def capital_and_timing():
    z=load("2024-06-03",50)
    lots=np.arange(50)%4+1
    m=Market(z,initial_lots=lots)
    b=Account(m)
    np.testing.assert_array_equal(b.held[:50],np.floor(100*lots*z.delta.iloc[0].to_numpy()+.5))
    initial=100*lots@z.option_bid.iloc[0].to_numpy()-b.held@m.mid[0]-lots.sum()*1.65
    np.testing.assert_allclose(b.cash,initial)
    w,j,orders=replay(m,"preclose",True,additional=RULES,method_budgets=METHODS)
    for k in (1,4,9):
        changed=deepcopy(m)
        changed.mid[k:]*=1.03; changed.bid[k:]*=1.03; changed.ask[k:]*=1.03
        changed.stock_close[k:]*=.98; changed.half[k:]*=1.1
        changed.option_mid[k:]*=1.07; changed.option_bid[k:]*=1.07; changed.option_ask[k:]*=1.07
        changed.preclose[k+1:]*=.96; changed.iv[k:]*=1.1
        _,_,after=replay(changed,"preclose",True,additional=RULES,method_budgets=METHODS)
        for (day,label,u),(day2,label2,v) in zip(orders,after):
            assert (day,label)==(day2,label2)
            if day<=k:
                np.testing.assert_array_equal(u,v)
    daily=w[w.method.eq("daily")].iloc[0]
    np.testing.assert_allclose(w.nominal_usd,100*lots@m.mid[0,:50])
    assert daily.tickets>0 and j.relaxed_objective_gap_bp.dropna().ge(-1e-5).all()
    # Prior to terminal liquidation, the exact cost-free directional exposure bound is attained at an endpoint.
    print("Verified opening lot cash/units and all orders under three future-tape perturbations.")


if __name__=="__main__":
    small_oracle()
    capital_and_timing()
