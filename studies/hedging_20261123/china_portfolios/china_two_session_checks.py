"""Independent two-close cash simulation and parity attribution on the 2025 candidate."""
from copy import copy
import numpy as np
import pandas as pd
from scipy.special import ndtr

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_data import START
from china_preclose_pilot import intraday_window
from china_two_session import BlockSelector,CAPITAL,trade_cost
from conditional_tail_policy import top_mean
from paired_orders import candidates
from size_execution import BP,account,compare,matched_groups,prepared_books
from split_policy import HERE


def direct_score(menu,path,scene,ratio,inventory,cash,adv):
    """Post each hypothetical trade into cash, then mark the common option liability."""
    k=scene.decision
    valid=np.isfinite(ratio).all(1)&(ratio>0).all(1)
    p1,p2=scene.first_prices[valid],scene.second_prices[valid]
    next_signal=p2*ratio[valid]
    n=len(path.members)
    s=path.sigma[:n]*np.sqrt(path.expiry_days-k-1+30/240)
    delta=ndtr(np.log(next_signal[:,:n]/path.strike)/s+.5*s)/n
    target=np.pad(delta,((0,0),(0,2)))
    cap=.01*adv/(CAPITAL*next_signal)
    vals=[]
    for q in menu:
        first=trade_cost(q,p1,adv,path.sigma,scene.sell_tax,scene.execution,k).sum(axis=1)
        c1=(cash-max(-cash,0)*scene.first_rate+inventory@scene.known_cash_per_unit
            -(q*p1).sum(axis=1)-first)
        h1=inventory+q
        interest=np.maximum(-c1,0)*scene.second_rate
        next_order=scene.execution.round_order(target-h1,h1,cap)
        second=trade_cost(next_order,p2,adv,path.sigma,scene.sell_tax,scene.execution,k+1).sum(axis=1)
        c2=c1-interest-(next_order*p2).sum(axis=1)-second
        wealth=c2+((h1+next_order)*p2).sum(axis=1)-scene.option_value[valid]
        vals.append([top_mean(-wealth)[0],(first+interest+second).mean()])
    return np.array(vals)


def analyze(entry,cov,path,scenes,ratio,execution,taxes):
    n=len(path.members)
    args=(path,CAPITAL,1,np.zeros((2,n)),"lag_limits_long")
    common=dict(sell_tax=taxes,execution=execution)
    ref=[]
    daily=account(*args,state_history=ref,**common)
    info=[]
    for mode in ("forced","two_session"):
        select=BlockSelector(cov,scenes,ref,mode,path,ratio)
        states,audit=[],[]
        alt=account(*args,joint_policy=select,state_history=states,audit=audit,**common)
        gap=np.stack([a[0]-b[0] for a,b in zip(states[:-1],ref[:-1])])
        realized=(gap*(np.diff(path.prices,axis=0)+path.cash_dividends[1:])).sum(axis=1)*BP
        total=compare(daily,alt)
        np.testing.assert_allclose(realized.sum(),-total["D_bp"],atol=1e-9)
        info.append(dict(signal=entry["signal"],method=mode,
            after_deferral_bp=realized[1::2].sum(),after_catchup_bp=realized[::2].sum(),
            after_catchup_absolute_bp=np.abs(realized[::2]).sum(),net_gain_bp=total["net_gain_bp"]))
        if mode=="two_session" and entry["signal"]==START:
            for actual in select.rows:
                k=actual["k"]
                spot=path.preclose_prices[k]
                cap=np.where(path.preclose_tradable[k],.01*path.adv[k-1]/(CAPITAL*spot),0)
                h,cash=states[k-1]
                r,refcash=ref[k-1]
                target=np.r_[path.delta(spot[:n],k-30/240),0.,0.]
                full=execution.round_order(target-h,h,cap)
                base=execution.round_order(target-r,r,cap)
                tax=scenes[k-1].sell_tax
                charge=trade_cost(full,spot,path.adv[k-1],path.sigma,tax,execution,k)
                menu=candidates(full,(full*spot)[:n],charge[:n],cov[:n,:n])
                risk,cost=direct_score(menu,path,scenes[k-1],ratio,h,cash,path.adv[k-1]).T
                budget=direct_score(base[None,:],path,scenes[k-1],ratio,r,refcash,path.adv[k-1])[0,0]
                ok=np.flatnonzero(risk<=budget+1e-12)
                pick=ok[np.flatnonzero(cost[ok]<=cost[ok].min()+1e-14)[0]] if len(ok) else 0
                np.testing.assert_allclose(menu[pick],audit[k-1][0],atol=1e-15,rtol=0)
                np.testing.assert_allclose([risk[pick]-budget,cost[0]-cost[pick]],
                    [actual["forecast_excess_bp"]/BP,actual["expected_saved_bp"]/BP],atol=2e-15,rtol=0)
            # The entire day's closing tape may change after submission; orders already sent cannot.
            for k in (1,4,9):
                changed=copy(path)
                changed.prices=path.prices.copy()
                changed.prices[k:]*=1.08
                alt_ref,alt_audit=[],[]
                account(changed,*args[1:],state_history=alt_ref,**common)
                policy=BlockSelector(cov,scenes,alt_ref,mode,changed,ratio)
                account(changed,*args[1:],joint_policy=policy,audit=alt_audit,**common)
                for (old,_),(new,_) in zip(audit[:k],alt_audit[:k]):
                    np.testing.assert_array_equal(old,new)
    return info


def main():
    def target(adv,cap,day):
        return (g for g in matched_groups(adv,cap,day) if g[:3]==("low","small",100))
    clock=pd.read_csv(HERE/"china_preclose_2025_recent_coverage.csv")
    starts=clock.loc[clock.status=="complete","signal"].tolist()
    source=inputs(2025)
    distributions=CashDistributions.load()
    rows=[]
    for entry,cov,path in prepared_books(cash_inputs=True,fixed_signals=starts,group_builder=target,**source):
        assert distributions.reconcile(path)[0]=="complete"
        rows.extend(intraday_window(entry,cov,path,source,True,analyze))
    out=pd.DataFrame(rows)
    assert len(out)==2*len(starts)
    out.to_csv(HERE/"china_two_session_2025_holding.csv",index=False)
    print(out.groupby("method").mean(numeric_only=True).round(5).to_string())


if __name__=="__main__":
    main()
