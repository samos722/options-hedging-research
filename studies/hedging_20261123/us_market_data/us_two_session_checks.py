"""Causal and independent scalar checks on real active fixed-100 decision states."""
from copy import copy
from unittest.mock import patch

import numpy as np

from paired_orders import candidates
from us_joint_hedge import BP, EQUITY_SLIPPAGE, commission, full_order
from us_joint_run import Account
from us_risk.us_paired_style import synchronize
from us_two_session import StudyMarket, load_reconciled, new_policy, two_step


def poison(m,k):
    """Keep the clock and preclose observations, make today's EOD and every future tape cell unusable."""
    bad = copy(m)
    for name in ["mid","bid","ask","half","stock_close","option_bid","option_ask","option_mid","iv",
                 "strikes","adv","tradeable","lag_source_gamma","preclose","contracts","splits"]:
        arr = getattr(m,name).astype(float,copy=True)
        first = k+1 if name in ("preclose","contracts","splits") else k
        arr[first:] = np.nan
        setattr(bad,name,arr)
    bad.signals = {clock:arr.copy() for clock,arr in m.signals.items()}
    for arr in bad.signals.values():
        arr[k+1:] = np.nan
    bad.events = {}
    return bad


def scalar(m,book,info,scene,order,k):
    wealth,cost = [],[]
    prev = k-1
    gamma = np.where(np.isfinite(m.lag_source_gamma[prev])&(m.lag_source_gamma[prev]>=0),m.lag_source_gamma[prev],0.)
    spot,_,_,half,_ = info
    first_rate = scene.first_rate
    for r in range(len(scene.p2)):
        p1,p2 = scene.p1[r],scene.p2[r]
        # Executable dollar debits and credits after *each* leg, unlike the closed-form vector score.
        f1 = max(-book.cash,0.)*first_rate
        fee1 = commission(order)+abs(order)@(p1*(half+EQUITY_SLIPPAGE))
        cash1 = book.cash - f1 - order@p1 - fee1
        first_shares = book.held+order
        f2 = max(-cash1,0.)*scene.second_rate
        signal2 = np.clip(m.signals["preclose"][k]+gamma*(p2[:m.n]-spot[:m.n]),0.,1.)
        need = np.r_[np.floor(100*m.contracts[k]*signal2+.5),0.,0.]-first_shares
        capacity = np.floor(.01*m.adv[prev]/p2)
        q2 = np.clip(need,-capacity,capacity)
        fee2 = commission(q2)+abs(q2)@(p2*(half+EQUITY_SLIPPAGE))
        cash2 = cash1-f2-q2@p2-fee2
        wealth.append(cash2+(first_shares+q2)@p2+book.receivable-scene.liability[r]-book.origin)
        cost.append(f1+fee1+f2+fee2)
    # There are exactly 120 observations, hence the empirical 5% tail includes six worst scenarios.
    assert len(wealth) == 120
    return np.sort(-np.array(wealth))[-6:].mean(),np.mean(cost)


def main():
    checks = 0
    for start in ["2022-10-03","2022-11-01","2022-12-01"]:
        z = load_reconciled(start,100,"low","small")
        assert synchronize(start,z)==120
        lots = np.maximum(1,np.floor(5e6/(100*100*z.stock_mid.iloc[0].to_numpy())+.5))
        m = StudyMarket(z,lots)
        daily,b = Account(m),Account(m)
        for k in range(1,11):
            for bk in (daily,b):
                bk.held *= m.splits[k]
            info = m.context(k,"preclose")
            ref = full_order(daily,info)
            if k%2==1:
                alt = full_order(b,info)
                scene=m.scenario(k,info)
                bad=poison(m,k)
                later=bad.context(k,"preclose")
                for a,c in zip(later[:4],info[:4]):
                    np.testing.assert_array_equal(a,c)
                ps=bad.scenario(k,later)
                for attr in ("p1","p2","liability","half"):
                    np.testing.assert_array_equal(getattr(ps,attr),getattr(scene,attr))
                np.testing.assert_array_equal(ps.recourse.target,scene.recourse.target)
                np.testing.assert_array_equal(ps.recourse.limit,scene.recourse.limit)
                picked,log=new_policy(m,b,info,scene,None,daily,ref)
                p2,l2=new_policy(bad,b,later,ps,None,daily,ref)
                np.testing.assert_array_equal(p2,picked)
                assert l2 == log
                for possible,book in [(picked,b),(alt,b),(ref,daily)]:
                    es,cost,_=two_step(possible[None,:],book,scene)
                    np.testing.assert_allclose([es[0],cost[0]],scalar(m,book,info,scene,possible,k),
                                               atol=1e-6,rtol=1e-12)
                    checks += 1
                # Independently check the budget and the minimum across *all* feasible prefixes.
                value = alt[:m.n]*info[0][:m.n]
                charge = abs(value)*(info[3][:m.n]+EQUITY_SLIPPAGE)+np.maximum(.005*abs(alt[:m.n]),.35*(alt[:m.n]!=0))
                orders=candidates(alt,value,charge,m.stock_cov)
                risk,spend,_=two_step(orders,b,scene)
                budget=scalar(m,daily,info,scene,ref,k)[0]
                eligible=np.where(risk<=budget+1e-7*m.net_notional/BP)[0]
                if len(eligible):
                    assert log["pairs"] in eligible
                    assert spend[log["pairs"]] <= spend[eligible].min()+1.01e-10*m.net_notional/BP
                else:
                    assert log["infeasible"] and log["pairs"]==0
            else:
                picked=full_order(b,info)
            daily.record(m,k,ref)
            b.record(m,k,picked)
    print(f"Passed {checks} pathwise cost/ES comparisons and 15 future-tape poisoning checks.")
    return checks


if __name__ == "__main__":
    with patch("us_option_pilot.connect",side_effect=RuntimeError("Offline audit only")):
        main()
