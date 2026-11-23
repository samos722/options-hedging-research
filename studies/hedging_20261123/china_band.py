"""China close-auction stock benchmarks, a causal ES gate, and an independent daily reference."""
from dataclasses import replace

import numpy as np

from china_reentry import CAPITAL, EPS, known_next_cash
from conditional_tail_policy import top_mean
from size_execution import BP, account, compare

BANDS = {"band02": .02, "band05": .05, "band10": .10, "band05_es": .05}
METHODS = ("alternate", *BANDS)
COSTS = ("commission", "spread", "impact", "stamp_tax", "funding")


def outside(delta, held, weight, band):
    """Both delta and held are portfolio units. A one-delta move is one weight unit."""
    # Compare to the band endpoints. Subtracting 0.50 from 0.55 first would
    # turn a decimal boundary into 0.050000000000000044 and trigger an order.
    center=held/weight
    return (delta>weight*(center+band)) | (delta<weight*(center-band))


def plan(ex, want, held, cap):
    return ex.round_order(np.clip(want, -cap, cap), held, cap)


def known_scenes(p, scenes, announcements):
    distributions = known_next_cash(p, announcements)
    result = []
    for k, sc in enumerate(scenes, 1):
        today, tomorrow = distributions[k]
        # second_prices is cum-dividend. Holdings receive cash for exactly the
        # decline in stock value, but the short call is marked on the ex-price.
        ex_spot = sc.second_prices-tomorrow
        if (ex_spot<=0).any() or not np.isfinite(ex_spot).all():
            result.append(None)
            continue
        result.append(replace(sc, known_cash_per_unit=today,
                              option_value=p.option_value(ex_spot[:,:len(p.members)],k+1)))
    return result


class Policy:
    def __init__(self, method, ref, scenes, ex, weights):
        self.method, self.ref, self.scenes, self.ex = method, ref, scenes, ex
        self.weights = weights
        self.log = []

    def __call__(self, k, T, spot, held, delta, cap, adv, cash):
        full = np.r_[delta, 0., 0.]-held
        record = dict(k=k, outside=0, gate="off", different_orders=False)
        self.log.append(record)
        if k==T:
            record["gate"]="terminal"
            return full
        if self.method=="alternate":
            return full if k%2==0 else np.zeros_like(full)
        mask=outside(delta,held[:-2],self.weights,BANDS[self.method])
        want=np.r_[np.where(mask,full[:-2],0.),-held[-2:]]
        record["outside"]=int(mask.sum())
        if self.method!="band05_es":
            return want
        ref_held,ref_cash=self.ref[k-1]
        ref_order=plan(self.ex,np.r_[delta,0.,0.]-ref_held,ref_held,cap)
        fallback=ref_held+ref_order-held
        alt_order=plan(self.ex,want,held,cap)
        fallback_order=plan(self.ex,fallback,held,cap)
        record["different_orders"]=bool(np.any(np.rint((alt_order-fallback_order)/self.ex.units)))
        scene=self.scenes[k-1]
        if scene is None:
            record["gate"]="unsupported"
            return fallback
        def risk(order, previous, previous_cash):
            return top_mean(-scene.wealth_and_cost(order[None,:],previous,previous_cash,CAPITAL)[0])[0]
        ref_es=risk(ref_order,ref_held,ref_cash)
        proposed_es=risk(alt_order,held,cash)
        fallback_es=risk(fallback_order,held,cash)
        accepted=proposed_es<=ref_es+EPS
        record.update(gate="pass" if accepted else "veto",reference_es_bp=ref_es*BP,
                      proposal_excess_bp=(proposed_es-ref_es)*BP,
                      fallback_excess_bp=(fallback_es-ref_es)*BP)
        return want if accepted else fallback


def book(e, cov, p, scenes, ratio, ex, taxes, *, announcements, verifier=None):
    n=len(p.members)
    assert p.weights is None
    prior_weights=np.full(n,1./n)
    projected=known_scenes(p,scenes,announcements)
    setup=(p,CAPITAL,1,np.zeros((2,n)),"lag_limits_long")
    kwargs=dict(execution=ex,sell_tax=taxes)
    ref, ref_orders=[],[]
    daily=account(*setup,**kwargs,state_history=ref,audit=ref_orders)
    results, decisions=[],[]
    for method in METHODS:
        selector=Policy(method,ref,projected,ex,prior_weights)
        states, orders=[],[]
        candidate=account(*setup,**kwargs,joint_policy=selector,state_history=states,audit=orders)
        summary=compare(daily,candidate)
        for k,((want,fill),row) in enumerate(zip(orders,selector.log),1):
            held=states[k-1][0]
            spot=p.preclose_prices[k]
            cap=np.where(p.preclose_tradable[k],.01*p.adv[k-1]/(CAPITAL*spot),0.)
            submitted=plan(ex,want,held,cap)
            exposure=(states[k][0]-ref[k][0])*p.prices[k]
            q=np.rint(submitted/ex.units)
            dq=np.rint(fill/ex.units)
            np.testing.assert_allclose(fill/ex.units,dq,atol=1e-8,rtol=0)
            assert not (np.rint(held/ex.units)+dq<0).any() and not fill[-2:].any()
            row.update(method=method,date=str(p.dates[k].date()),
                       submitted=int(np.count_nonzero(q)),blocked=int(np.count_nonzero(q-dq)),
                       positive_capacity_lot_skips=int(((abs(want)>1e-14)&(cap>0)&(q==0)).sum()),
                       capacity_zero_requests=int(((abs(want)>1e-14)&(cap==0)).sum()),
                       smaller_by_capacity=int((np.floor(cap/ex.units) < np.floor(abs(want)/ex.units+.5)).sum()),
                       cash_gap_bp=(states[k][1]-ref[k][1])*BP,
                       signed_stock_gap_bp=exposure.sum()*BP,
                       absolute_stock_gap_bp=abs(exposure).sum()*BP)
            decisions.append(row)
        np.testing.assert_allclose(summary["net_gain_bp"],row["cash_gap_bp"]+row["signed_stock_gap_bp"],atol=1e-8)
        assert candidate["rejected"]==sum(r["blocked"] for r in selector.log)
        for name in COSTS:
            summary[name+"_bp"]=candidate[name]*BP
            summary["daily_"+name+"_bp"]=daily[name]*BP
        results.append(dict(method=method,terminal=str(p.dates[-1].date()),scenarios=len(scenes[0].first_prices),
                            paid_issuer_dates=int(np.count_nonzero(p.cash_dividends)),
                            terminal_cash_gap_bp=row["cash_gap_bp"],**summary))
        if verifier is not None:
            verifier(method,p,ex,taxes,ref,ref_orders,daily,states,orders,candidate,selector.log)
    return results,decisions
