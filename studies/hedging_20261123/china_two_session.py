"""Conditional two-rebalance stock costs and realized cancellation on fixed Shenzhen books."""
import numpy as np
import pandas as pd

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_pilot import intraday_window
from conditional_tail_policy import Selector,top_mean
from paired_orders import candidates
from size_execution import BP,CAPITALS,FUNDS,account,compare,matched_groups,prepared_books
from split_policy import HERE

CAPITAL=CAPITALS["fixed_total"]


def trade_cost(q,price,adv,sigma,tax,execution,k):
    """Asset-level cost per unit of initial book notional; accepts scenario arrays."""
    n=len(sigma)-len(FUNDS)
    value=q*price
    absolute=abs(value)
    linear=np.r_[np.full(n,.0005),[.0001,.0001]]
    return (absolute*(linear+.2*sigma*np.sqrt(absolute*CAPITAL/adv))+
            np.maximum(-value,0.)*tax+execution.per_asset_supplement(q,price,k))


class BlockSelector(Selector):
    def __init__(self,cov,scenes,reference,method,path,next_signal):
        super().__init__(cov,CAPITAL,scenes,reference,"paired_orders")
        self.rule,self.path,self.next_signal=method,path,next_signal
        self.rows=[]

    def __call__(self,k,T,spot,held,delta,capacity,adv,cash,receivable_gap=0.):
        full=np.clip(np.r_[delta,0.,0.]-held,-capacity,capacity)
        if k%2==0 or k==T:
            return full
        if self.rule=="forced":
            choice=super().__call__(k,T,spot,held,delta,capacity,adv,cash,receivable_gap)
            self.rows.append(dict(k=k,pairs=self.log[-1]["pairs"],infeasible=self.log[-1]["infeasible"]))
            return choice
        scene=self.scenes[k-1]
        execution=scene.execution
        full=execution.round_order(full,held,capacity)
        n=len(delta)
        first=trade_cost(full,spot,adv,self.path.sigma,scene.sell_tax,execution,k)
        orders=candidates(full,(full*spot)[:n],first[:n],self.stock_cov)
        valid=np.isfinite(self.next_signal).all(axis=1)&(self.next_signal>0).all(axis=1)
        if valid.sum()<60:
            self.rows.append(dict(k=k,pairs=0,infeasible=False,insufficient_scenarios=True))
            return full
        next_mark=scene.second_prices[valid]*self.next_signal[valid]
        next_delta=self.path.delta(next_mark[:,:n],k+1-30/240)
        next_target=np.pad(next_delta,((0,0),(0,2)))
        next_cap=.01*adv/(CAPITAL*next_mark)

        def catchup_fees(inventory):
            q=execution.round_order(next_target-inventory,inventory,next_cap)
            return trade_cost(q,scene.second_prices[valid],adv,self.path.sigma,scene.sell_tax,execution,k+1)

        def score(menu,inventory,balance):
            # Each stock in a prefix either executes its full first order or waits.
            # Second orders vary by scenario; separable fees allow all prefixes to share two arrays.
            wealth,cost=scene.wealth_and_cost(menu,inventory,balance,CAPITAL)
            paid=catchup_fees(inventory+menu[0])
            wait=catchup_fees(inventory)
            wait_mask=(menu!=menu[0])
            next_cost=paid.sum(axis=1)[None,:]+wait_mask.astype(float)@(wait-paid).T
            return top_mean(-wealth[:,valid]+next_cost),(cost[:,valid]+next_cost).mean(axis=1)

        ref_held,ref_cash=self.reference[k-1]
        ref_full=execution.round_order(np.r_[delta,0.,0.]-ref_held,ref_held,capacity)
        ref_es,_=score(ref_full[None,:],ref_held,ref_cash)
        ref_es=ref_es+receivable_gap
        risk,cost=score(orders,held,cash)
        passing=np.flatnonzero(risk<=ref_es[0]+1e-12)
        chosen=0
        if len(passing):
            chosen=passing[np.flatnonzero(cost[passing]<=cost[passing].min()+1e-14)[0]]
        self.rows.append(dict(k=k,pairs=int(chosen),infeasible=not len(passing),eligible_pairs=len(orders)-1,
            expected_saved_bp=(cost[0]-cost[chosen])*BP,forecast_excess_bp=(risk[chosen]-ref_es[0])*BP))
        return orders[chosen].copy()


def reversals(path,scenes,execution,taxes,reference,audit,cov):
    """Look forward for attribution only. Each counterfactual delays a single filled daily order."""
    selector=Selector(cov,CAPITAL,scenes,reference,"paired_orders")
    rows=[]
    n=len(path.members)
    for k in range(1,len(path.prices)-1,2):
        spot=path.preclose_prices[k]
        cap=np.where(path.preclose_tradable[k],.01*path.adv[k-1]/(CAPITAL*spot),0.)
        held,cash=reference[k-1]
        delta=path.delta(spot[:n],k-30/240)
        picked=selector(k,len(path.prices)-1,spot,held,delta,cap,path.adv[k-1],cash)
        x,z=audit[k-1][1],audit[k][1]
        single=x+z
        cap2=np.where(path.preclose_tradable[k+1],.01*path.adv[k]/(CAPITAL*path.preclose_prices[k+1]),0.)
        tradable=np.isclose(single,execution.round_order(single,held,cap2),atol=1e-13,rtol=0)
        tradable&=~(((single>1e-14)&~path.buy[k+1])|((single< -1e-14)&~path.sell[k+1]))
        tax=np.r_[np.full(n,taxes[k]),0.,0.]
        first=trade_cost(x,path.prices[k],path.adv[k-1],path.sigma,tax,execution,k)
        second=trade_cost(z,path.prices[k+1],path.adv[k],path.sigma,tax,execution,k+1)
        delayed=trade_cost(single,path.prices[k+1],path.adv[k],path.sigma,tax,execution,k+1)
        extra_cash=x*path.prices[k]+first
        cash_k=reference[k][1]
        financing=.03*path.calendar_days[k]/365*(max(-cash_k,0.)-np.maximum(-cash_k-extra_cash,0))
        gross=-x*(path.prices[k+1]-path.prices[k]+path.cash_dividends[k+1])
        for label,mask in [("all_daily_fills",x!=0),("selected_from_daily",(x!=0)&(picked==0))]:
            possible=mask&tradable
            scale=execution.units
            count=possible.sum()
            cancelled=(abs(x)+abs(z)-abs(single))/(2*scale)
            fees=(first+second-delayed)*BP
            rows.append(dict(k=k,scope=label,first_fills=int(mask.sum()),can_catch_up=int(count),
                reversals=int(((x*z<0)&possible).sum()),fully_offset=int(((cancelled>=abs(x)/scale-1e-7)&possible).sum()),
                first_lots=(abs(x)/scale)[possible].sum(),cancelled_lots=cancelled[possible].sum(),
                first_cost_bp=first[possible].sum()*BP,two_day_direct_saved_bp=fees[possible].sum(),
                marginal_funding_bp=financing[possible].sum()*BP,gross_bp=gross[possible].sum()*BP,
                isolated_net_bp=(fees[possible]+(gross[possible]+financing[possible])*BP).sum()))
    return rows


def evaluate(entry,cov,path,scenes,next_signal,execution,taxes):
    kwargs=dict(sell_tax=taxes,execution=execution)
    args=(path,CAPITAL,1,np.zeros((2,len(path.members))),"lag_limits_long")
    states,audit=[],[]
    daily=account(*args,state_history=states,audit=audit,**kwargs)
    diagnosis=reversals(path,scenes,execution,taxes,states,audit,cov)
    windows,decisions=[],[]
    for rule in ["forced","two_session","paired_orders","local_guard_etf"]:
        block=rule in ("forced","two_session")
        select=(BlockSelector(cov,scenes,states,rule,path,next_signal) if block else
                Selector(cov,CAPITAL,scenes,states,rule))
        alt_states=[]
        alt=account(*args,joint_policy=select,state_history=alt_states,**kwargs)
        result=compare(daily,alt)
        gaps=[np.abs((a[0]-b[0])*path.prices[k]).sum()*BP for k,(a,b) in
              enumerate(zip(states,alt_states)) if k and k%2==0]
        logs=select.rows if block else [dict(k=k+1)|r for k,r in enumerate(select.log)]
        windows.append(dict(method=rule,signal=entry["signal"],names=len(path.members),
            terminal=str(path.dates[-1].date()),pairs=sum(r.get("pairs",0) for r in logs),
            infeasible=sum(r["infeasible"] for r in logs),decision_count=len(logs),
            etf_decision_days=sum(bool(r.get("etf_order")) for r in logs),max_block_inventory_gap_bp=max(gaps))|result)
        decisions.extend(dict(method=rule,signal=entry["signal"])|r for r in logs)
    return windows,decisions,[dict(signal=entry["signal"])|r for r in diagnosis]


def main(year=2025):
    def target(adv,cap,day):
        return (g for g in matched_groups(adv,cap,day) if g[:3]==("low","small",100))
    covered=pd.read_csv(HERE/f"china_universe_{year}_coverage.csv").query(
        "adv_band=='low' and cap_band=='small' and names==100").set_index("signal")
    source=inputs(year)
    cash=CashDistributions.load()
    windows,decisions,attribution=[],[],[]
    for entry,cov,path in prepared_books(cash_inputs=True,group_builder=target,fixed_signals=sorted(covered.index),**source):
        if covered.loc[entry["signal"],"status"]!="complete":
            continue
        assert path is not None and cash.reconcile(path)[0]=="complete"
        w,d,a=intraday_window(entry,cov,path,source,True,evaluate)
        windows+=w
        decisions+=d
        attribution+=a
    result=pd.DataFrame(windows)
    existing=pd.read_csv(HERE/"china_preclose_2025_recent_windows.csv")
    for _,g in result.groupby("method"):
        check=g.merge(existing,on="signal",validate="one_to_one",suffixes=("","_base"))
        assert len(check)==len(existing)==len(g)
        for field in ("daily_loss_bp","daily_fills","daily_rejected"):
            np.testing.assert_allclose(check[field],check[field+"_base"],atol=1e-8)
    prefix=HERE/f"china_two_session_{year}"
    result.to_csv(str(prefix)+"_windows.csv",index=False)
    pd.DataFrame(decisions).to_csv(str(prefix)+"_decisions.csv",index=False)
    pd.DataFrame(attribution).to_csv(str(prefix)+"_attribution.csv",index=False)
    summaries=[]
    for name,g in result.groupby("method"):
        b,a=top_mean(np.stack([g.daily_loss_bp,g.alt_loss_bp]))
        summaries.append(dict(method=name,windows=len(g),gain_bp=g.net_gain_bp.mean(),saved_bp=g.cost_saved_bp.mean(),
            gross_bp=-g.D_bp.mean(),base_es95=b,alt_es95=a,es_change_bp=a-b,
            daily_tickets=g.daily_fills.mean(),alt_tickets=g.alt_fills.mean(),positive=int((g.net_gain_bp>1e-8).sum())))
    summary=pd.DataFrame(summaries)
    summary.to_csv(str(prefix)+"_summary.csv",index=False)
    print(summary.to_string(index=False))


if __name__=="__main__":
    main()
