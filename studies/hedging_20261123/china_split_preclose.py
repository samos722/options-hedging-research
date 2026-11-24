"""Source-verified share entitlements at the 2025 14:30 last-trade clock."""
from dataclasses import replace
from copy import copy
from unittest.mock import patch

import numpy as np
import pandas as pd

import china_preclose_data as tape
from china_action_audit import sources,verify
from china_historical import inputs
from china_preclose_pilot import MissingObservations,intraday_window
from china_split_terms import CAPITAL,DatedLots,check_contract
from china_market_data.china_split_universe import TARGET,award
from conditional_tail_policy import Selector,top_mean
from provider_audit import OUT
from order_walkforward import resamples
from size_execution import FUNDS,compare,matched_groups,prepared_books
from split_policy import HERE


def cache_links(assets,original,local):
    # Reuse verified public extracts. New symbols go to this run's own cache, independently of
    # the broader stock-style collector. Reuse completed file pairs only.
    for symbol in assets:
        version=tape.VERSIONS["etf" if symbol in FUNDS else "stock"]
        for sub in ("","recent"):
            src=original/version/sub
            dst=local/version/sub
            dst.mkdir(parents=True,exist_ok=True)
            if all((src/(symbol+ext)).exists() for ext in (".parquet",".json")):
                for ext in (".parquet",".json"):
                    target=dst/(symbol+ext)
                    if not target.exists():
                        target.symlink_to(src/(symbol+ext))


def account(p,cov,rows,schedule,scale,scenes,upper,reference=None,order_history=None):
    raw=p.raw_prices
    T,n=len(raw)-1,len(p.members)
    unit=raw[0]/CAPITAL
    rul=[DatedLots(p,a) for a in scale]
    initial=rul[0].initial(np.r_[p.delta(p.prices[0,:n],0),np.zeros(len(FUNDS))])
    shares=np.rint(initial/unit).astype(int)
    premium=p.option_value(p.prices[0,:n],0)
    cash=premium-shares@raw[0]/CAPITAL
    selector=Selector(cov,CAPITAL,scenes,reference,"paired_orders") if reference is not None else None
    baseline=[]
    gross=0.
    fees=dict(commission=0.,spread=0.,impact=0.,funding=0.,stamp_tax=0.)
    count=dict(fills=0,requested=0,clipped=0,rejected=0)
    owed={}
    receipts=accrual=etf_entitlement=0.
    events=[]
    for k,d in enumerate(p.dates[1:],1):
        prior=shares.copy()
        prior_cash=cash
        granted=[]
        for r in rows[rows.day.eq(str(d.date()))].itertuples():
            j=p.members.index(r.asset)
            assert r.record==str(p.dates[k-1].date()) and r.final_on<str(d.date())
            assert r.credit==r.listed==r.day and prior[j]%100==0
            added,exact=award(prior[j],r.physical_ratio,upper)
            shares[j]+=added
            granted.append((j,dict(day=r.day,asset=r.asset,record_shares=prior[j],exact=exact,credited=added)))
        earned=0.
        for j,pay,per in schedule.get(k,[]):
            amount=prior[j]*per/CAPITAL
            owed[pay]=owed.get(pay,0.)+amount
            earned+=amount
            if j>=n:
                etf_entitlement+=amount
        paid=owed.pop(d,0.)
        assert all(date>d for date in owed)
        receipts+=paid
        accrual+=earned
        held=shares*unit/scale[k]
        day_rate=.03*p.calendar_days[k-1]/365
        interest=max(-prior_cash,0.)*day_rate
        cash=prior_cash-interest+paid
        # Selector uses Scenarios.first_rate on decision_cash. Invert that single known carry
        # to pass exactly the currently available cash, including today's confirmed receipt.
        signal_cash=cash if cash>=0 else cash/(1+day_rate)
        np.testing.assert_allclose(signal_cash-max(-signal_cash,0.)*day_rate,cash,atol=2e-14)
        baseline.append((held.copy(),signal_cash))
        # The registered paired menu has no ETF overlay. Its due ETF cash is therefore exactly zero.
        assert shares[n:].sum()==0 and etf_entitlement==0
        assert abs(sum(owed.values()))<1e-13
        spot=p.preclose_prices[k]
        delta=p.delta(spot[:n],k-30/240)
        cap=np.where(p.preclose_tradable[k],.01*p.adv[k-1]/(CAPITAL*spot),0.)
        desired=np.r_[delta-held[:n],-held[n:]] if selector is None else selector(
            k,T,spot,held,delta,cap,p.adv[k-1],signal_cash)
        desired[abs(desired)<1e-14]=0.
        q=rul[k].round_order(np.clip(desired,-cap,cap),held,cap)
        orders=np.rint(q*scale[k]/unit).astype(int)
        assert (orders%100==0).all() and (shares+orders>=0).all()
        assert (orders[~p.preclose_tradable[k]]==0).all() and (orders[n:]==0).all()
        if order_history is not None:
            order_history.append(orders.copy())
        count["requested"]+=np.count_nonzero(desired)
        count["clipped"]+=np.count_nonzero(abs(desired-q)>1e-14)
        blocked=(orders>0)&~p.buy[k] | (orders<0)&~p.sell[k]
        count["rejected"]+=np.count_nonzero(blocked)
        orders[blocked]=0
        q=orders*unit/scale[k]
        count["fills"]+=rul[k].tickets(q,k)
        value=orders*raw[k]/CAPITAL
        absval=abs(value)
        charge=dict(commission=absval@np.r_[np.full(n,.0001),.00005,.00005]+
                        rul[k].extra(q[None,:],p.prices[k:k+1],k)[0,0],
                    spread=absval@np.r_[np.full(n,.0004),.00005,.00005],
                    impact=absval@(.2*p.sigma*np.sqrt(absval*CAPITAL/p.adv[k-1])),
                    stamp_tax=.0005*np.maximum(-value[:n],0.).sum())
        gross+=(shares@raw[k]-prior@raw[k-1])/CAPITAL+earned
        fees["funding"]+=interest
        for name,v in charge.items():
            fees[name]+=v
        cash-=value.sum()+sum(charge.values())
        shares+=orders
        for j,row in granted:
            events.append(row|dict(filled=orders[j],end_shares=shares[j]))
        net=cash+sum(owed.values())+shares@raw[k]/CAPITAL-p.option_value(p.prices[k,:n],k)
        np.testing.assert_allclose(net,gross+premium-p.option_value(p.prices[k,:n],k)-sum(fees.values()),atol=3e-13)
    np.testing.assert_allclose(accrual,receipts+sum(owed.values()),atol=2e-13)
    log=selector.log if selector is not None else []
    return (dict(net=net,gross=gross,exposure=shares*raw[-1]/CAPITAL,**fees,**count),baseline,events,
            dict(deferred_pairs=sum(x["pairs"] for x in log),eligible_pairs=sum(x["available_pairs"] for x in log),
                 etf_dividend_cny=etf_entitlement*CAPITAL,cash_dividend_cny=receipts*CAPITAL))


def one(entry,cov,p,source,terms,actions,quotes):
    check,_,_,sch=verify(p,actions,quotes)
    assert check["positive_sd"]==len(terms) and check["mismatch_cells"]==0
    assert check["delayed_ca"]==check["rights"]==check["other"]==0
    schedule={}
    paid_units=np.zeros_like(p.raw_prices)
    for k,j,pay,a in sch:
        cps=a*p.raw_prices[0,j]
        relevant=terms[terms.asset.eq((p.members+FUNDS)[j]) & terms.day.eq(str(p.dates[k].date()))]
        if len(relevant):
            assert abs(cps-relevant.iloc[0].cash)<1e-6
            cps=relevant.iloc[0].cash
        schedule.setdefault(k,[]).append((j,pay,cps))
        if pay==p.dates[k]:
            paid_units[k,j]+=cps/p.raw_prices[0,j]
    p.cash_dividends=paid_units
    scale=np.ones_like(p.raw_prices)
    for x in terms.itertuples():
        j=p.members.index(x.asset)
        scale[p.dates>=pd.Timestamp(x.day),j]*=1+x.physical_ratio
    def evaluate(e,c,p,original,next_signal,unused,taxes):
        p.preclose_prices*=scale
        p.prices=p.raw_prices*scale/p.raw_prices[0]
        check_contract(p,scale)
        scenes=[]
        n=len(p.members)
        for k,s in enumerate(original,1):
            a=scale[k]
            first,second=s.first_prices*a,s.second_prices*a
            scenes.append(replace(s,first_prices=first,second_prices=second,
                option_value=p.option_value(second[:,:n],k+1),trade_spread=s.trade_spread*a,
                impact_unit=s.impact_unit*a**1.5,execution=DatedLots(p,a),known_cash_per_unit=None))
        cases=("floor","ceil") if "003001" in set(terms.asset) else ("exact",)
        books,logs=[],[]
        for base in cases:
            baseline_orders=[]
            b,ref,events,bd=account(p,cov,terms,schedule,scale,scenes,base=="ceil",order_history=baseline_orders)
            for alt in cases:
                chosen_orders=[]
                v,_,ev,stats=account(p,cov,terms,schedule,scale,scenes,alt=="ceil",ref,chosen_orders)
                if "003001" in set(terms.asset) and base==alt=="floor":
                    # Neither the auction mark on the ex date nor a subsequent auction may
                    # influence either order submitted by 14:30 on the ex date.
                    ex=p.dates.get_loc(pd.Timestamp("2025-07-07"))
                    future=copy(p)
                    future.raw_prices=p.raw_prices.copy()
                    future.raw_prices[ex:]*=np.linspace(.9,1.1,scale.shape[1])
                    future.prices=future.raw_prices*scale/future.raw_prices[0]
                    perturbed_daily,perturbed_paired=[],[]
                    _,ref2,_,_=account(future,cov,terms,schedule,scale,scenes,False,order_history=perturbed_daily)
                    account(future,cov,terms,schedule,scale,scenes,False,ref2,perturbed_paired)
                    np.testing.assert_array_equal(perturbed_daily[:ex],baseline_orders[:ex])
                    np.testing.assert_array_equal(perturbed_paired[:ex],chosen_orders[:ex])
                assert b["requested"] and bd["etf_dividend_cny"]==stats["etf_dividend_cny"]==0
                meta=dict(signal=e["signal"],terminal=str(p.dates[-1].date()),daily_round=base,paired_round=alt)
                books.append(meta|compare(b,v)|stats|dict(eligible_scenarios=len(original[0].first_prices),
                        zero_volume_stock_decisions=int((~p.preclose_tradable[1:,:n]).sum())))
                logs.extend(meta|dict(method=m)|r for m,rr in (("daily",events),("paired_orders",ev)) for r in rr)
        return books,logs
    return intraday_window(entry,cov,p,source,last_trade=True,evaluator=evaluate)


def main():
    import requests
    original=tape.CACHE
    local=OUT/"china_split_preclose_minute"
    source=inputs(2025)
    events,q=sources(1)
    prior=pd.read_csv(HERE/"china_preclose_2025_recent_windows.csv").set_index("signal")
    cover=pd.read_csv(HERE/"china_preclose_2025_recent_coverage.csv").set_index("signal")
    terms=pd.read_csv(HERE/"china_split_universe_sources.csv",dtype={"asset":str})
    data,logs,coverage=[],[],[]
    def groups(adv,caps,day):
        return (g for g in matched_groups(adv,caps,day) if g[:3]==("low","small",100))
    with patch.object(tape,"CACHE",local):
        for e,c,p in prepared_books(cash_inputs=True,group_builder=groups,fixed_signals=sorted(cover.index),**source):
            date=e["signal"]
            assert p is not None and e["status"]=="evaluated"
            a=cover.loc[date]
            cache_links(p.members+FUNDS,original,local)
            sub=terms[terms.signal.eq(date)]
            try:
                records,ex=one(e,c,p,source,sub,events,q)
                status="original_control" if date in prior.index else "fractional_award" if len(records)>1 else "verified_action"
                if date in prior.index:
                    assert len(records)==1 and sub.empty
                    for col in ["daily_loss_bp","alt_loss_bp","net_gain_bp","D_bp","cost_saved_bp",
                                "daily_fills","alt_fills","daily_rejected","alt_rejected","deferred_pairs",
                                "eligible_scenarios","zero_volume_stock_decisions"]:
                        np.testing.assert_allclose(records[0][col],prior.loc[date,col],atol=2e-8,rtol=1e-10,err_msg=col)
                for block,items in [(data,records),(logs,ex)]:
                    block.extend(r|dict(phase=a.phase,status=status) for r in items)
            except MissingObservations as exc:
                status=str(exc)
            except requests.HTTPError as exc:
                if exc.response.status_code!=404:
                    raise
                status="frozen security unavailable in pinned minute source"
            coverage.append(dict(signal=date,phase=a.phase,original=a.status,status=status))
            pd.DataFrame(coverage).to_csv(HERE/"china_split_preclose_coverage.csv",index=False)
            print(date,status,flush=True)
    w=pd.DataFrame(data)
    w.to_csv(HERE/"china_split_preclose_windows.csv",index=False,float_format="%.12g")
    pd.DataFrame(logs).to_csv(HERE/"china_split_preclose_allocations.csv",index=False,float_format="%.12g")
    assert set(prior.index)==set(w[w.status.eq("original_control")].signal)
    slices=[("original18",w[w.status.eq("original_control")]),("exact",w[w.status.ne("fractional_award")])]
    cases=w[w.status.eq("fractional_award")]
    for r in cases.itertuples():
        slices.append((f"daily_{r.daily_round}__paired_{r.paired_round}",pd.concat([slices[1][1],w.loc[[r.Index]]])))
    out=[]
    for name,part in slices:
        part=part.sort_values("signal")
        assert part.signal.is_unique
        for phase,g in [(-1,part),*list(part.groupby("phase"))]:
            b,a=top_mean(np.stack([g.daily_loss_bp,g.alt_loss_bp]))
            ix=resamples(len(g))
            gg=g.net_gain_bp.to_numpy()
            lo,hi=np.quantile(gg[ix].mean(axis=1),[.025,.975])
            ul,uh=np.quantile(top_mean(g.alt_loss_bp.to_numpy()[ix])-top_mean(g.daily_loss_bp.to_numpy()[ix]),[.025,.975])
            np.testing.assert_allclose(gg,g.cost_saved_bp-g.D_bp,atol=1e-8)
            out.append(dict(sample=name,phase=phase,windows=len(g),net_gain_bp=gg.mean(),cost_saved_bp=g.cost_saved_bp.mean(),
                        holding_gain_bp=-g.D_bp.mean(),daily_es95_bp=b,paired_es95_bp=a,es_change_bp=a-b,
                        daily_worst_date=g.signal.iloc[g.daily_loss_bp.to_numpy().argmax()],
                        paired_worst_date=g.signal.iloc[g.alt_loss_bp.to_numpy().argmax()],gain_lo=lo,gain_hi=hi,
                        es_lo=ul,es_hi=uh,daily_tickets=g.daily_fills.mean(),paired_tickets=g.alt_fills.mean()))
    s=pd.DataFrame(out)
    s.to_csv(HERE/"china_split_preclose_summary.csv",index=False,float_format="%.12g")
    print(s[s.phase.eq(-1)][["sample","windows","net_gain_bp","es_change_bp","es_lo","es_hi"]].to_string(index=False))


if __name__=="__main__":
    with patch("us_option_pilot.connect",side_effect=RuntimeError("Requires existing authorized daily data")):
        main()
