"""Independent physical ledger, explicit forecast ES, and end-to-end order tape causality."""
from copy import copy
from functools import partial

import numpy as np
import pandas as pd
from scipy.special import ndtr

from china_band import book, known_scenes, outside
from china_preclose_pilot import intraday_window
from china_reentry import CAPITAL
from china_reentry_run import minute
from conditional_tail_policy import top_mean
from size_execution import FUNDS
from delta_bands import DATA


def commission(shares,prices,rates,ticket_size):
    # Explicitly sum the fees of each split physical ticket in CNY.
    dollars=np.zeros(prices.shape[:-1])
    for j in np.flatnonzero(shares):
        qty=abs(int(shares[j]))
        while qty:
            ticket=min(qty,int(ticket_size[j]))
            dollars+=np.maximum(5.,ticket*prices[...,j]*rates[j])
            qty-=ticket
    return dollars


def independent_target(p,normalized_spot,age):
    n=len(p.members)
    scale=p.sigma[:n]*np.sqrt(p.expiry_days-age)
    outright=ndtr(np.log(normalized_spot/p.strike)/scale+scale/2)
    U=CAPITAL/(n*p.raw_prices[0,:n])
    return outright,U


def call_liability(p, raw, k):
    # Per-name physical Black–Scholes calls; expiry convention is trading days.
    n=len(p.members)
    spot=raw[:n]
    K=p.raw_prices[0,:n]*p.strike
    scale=p.sigma[:n]*np.sqrt(p.expiry_days-k)
    d1=np.log(spot/K)/scale+.5*scale
    U=CAPITAL/(n*p.raw_prices[0,:n])
    return U@(spot*ndtr(d1)-K*ndtr(d1-scale))


def manual(p,ex,taxes,method,states,orders,actual,examples):
    n=len(p.members)
    S0=p.raw_prices[0]
    rates=np.r_[np.full(n,.0001),.00005,.00005]
    spread=np.r_[np.full(n,.0004),.00005,.00005]
    initial,U=independent_target(p,np.ones(n),0)
    held=np.r_[100*np.floor(initial*U/100+.5),0.,0.].astype(int)
    initial_call=call_liability(p,S0,0)
    cash=initial_call-held@S0
    original_cash=cash
    totals=dict(commission=0.,spread=0.,impact=0.,stamp_tax=0.,funding=0.)
    rows=[]
    got=set()
    ticket_cap=100*ex.ticket_lots
    for k in range(1,len(p.dates)):
        spot=p.preclose_prices[k]
        d,U=independent_target(p,spot[:n],k-.125)
        economic=held[:n]/U
        breach=abs(d-economic)>.05
        want=np.r_[U*d,0.,0.]-held
        if method=="band05" and k<len(p.dates)-1:
            want[:n]=np.where(breach,want[:n],0.)
        lot_want=np.sign(want)*np.floor(abs(want)/100+.5)
        cap=np.where(p.preclose_tradable[k],np.floor(.01*p.adv[k-1]/(spot*S0*100)),0.)
        submit=(100*np.clip(lot_want,-np.minimum(held//100,cap),cap)).astype(int)
        filled=np.where(((submit>0)&~p.buy[k])|((submit<0)&~p.sell[k]),0,submit)
        np.testing.assert_allclose(want,orders[k-1][0]*CAPITAL/S0,atol=2e-6,rtol=0)
        np.testing.assert_array_equal(filled,np.rint(orders[k-1][1]*CAPITAL/S0))
        if method=="band05" and k==1:
            for j in range(n):
                label="outside" if breach[j] else "inside"
                if label in got:
                    continue
                got.add(label)
                examples.append(dict(k=k,date=str(p.dates[k].date()),frozen_member_position=j+1,
                    status=label,one_delta_shares=U[j],actual_prior_shares=held[j],signal_delta=d[j],
                    inventory_delta=economic[j],absolute_deviation=abs(d[j]-economic[j]),
                    unrounded_target_shares=d[j]*U[j],requested_shares=want[j],submitted_shares=submit[j],
                    filled_shares=filled[j]))
        price=p.raw_prices[k]
        v=filled*price
        old_cash=cash
        direct=dict(commission=commission(filled,price,rates,ticket_cap[k]),spread=abs(v)@spread,
                    impact=(abs(v)*.2*p.sigma*np.sqrt(abs(v)/p.adv[k-1])).sum(),
                    stamp_tax=np.maximum(-v[:n],0.).sum()*taxes[k],
                    funding=max(-cash,0.)*.03*p.calendar_days[k-1]/365)
        distribution=held@(p.cash_dividends[k]*S0)
        cash+=distribution-v.sum()-sum(direct.values())
        held+=filled
        expected_cash=states[k][1]*CAPITAL
        np.testing.assert_allclose(cash,expected_cash,atol=.00002,rtol=0)
        np.testing.assert_array_equal(held,np.rint(states[k][0]*CAPITAL/S0))
        for name,value in direct.items():
            totals[name]+=value
        call=call_liability(p,price,k)
        wealth=cash+held@price-call
        rows.append(dict(method=method,k=k,date=str(p.dates[k].date()),opening_call_cny=initial_call,
            common_initial_cash_cny=original_cash,opening_cash_cny=old_cash,dividend_cny=distribution,
            net_stock_purchase_cny=v.sum(),ending_cash_cny=cash,stock_mv_cny=held@price,
            short_call_mark_cny=call,net_wealth_cny=wealth,cash_rebuild_error_cny=abs(cash-expected_cash),
            **{name+"_cny":value for name,value in direct.items()}))
    np.testing.assert_allclose(wealth,actual["net"]*CAPITAL,atol=.00002,rtol=0)
    np.testing.assert_allclose(list(totals.values()),[actual[c]*CAPITAL for c in totals],atol=.00002,rtol=0)
    return rows


def physical_risk(sc,own,q,cash,p,ex,k,taxes):
    """Forecast in actual CNY, with today's purchase and settlement explicitly entered."""
    S0=p.raw_prices[0]
    n=len(p.members)
    h=np.rint(own*CAPITAL/S0).astype(int)
    q=np.rint(q*CAPITAL/S0).astype(int)
    first=sc.first_prices*S0
    second=sc.second_prices*S0
    v=first*q
    comm=commission(q,first,np.r_[np.full(n,.0001),.00005,.00005],ex.ticket_lots[k]*100)
    fee=comm+abs(v)@np.r_[np.full(n,.0004),.00005,.00005]
    fee+=(abs(v)*.2*p.sigma*np.sqrt(abs(v)/p.adv[k-1])).sum(axis=1)
    fee+=np.maximum(-v[:,:n],0.).sum(axis=1)*taxes[k]
    cash=cash*CAPITAL-sc.first_rate*max(-cash*CAPITAL,0.)+h@(sc.known_cash_per_unit*S0)
    cash=cash-v.sum(axis=1)-fee
    wealth=cash-sc.second_rate*np.maximum(-cash,0.)+second@(h+q)-sc.option_value*CAPITAL
    return top_mean(-wealth/CAPITAL)[0]*1e4


class Audit:
    def __init__(self,ann,e):
        self.ann,self.e=ann,e
        self.examples,self.ledger,self.orders=[],[],{}
        self.checks=[]
        self.gate_inputs=None

    def __call__(self,method,p,ex,taxes,ref,ref_orders,daily,states,orders,candidate,log):
        self.orders[method]=[w.copy() for w,_ in orders]
        if method=="band05":
            self.ledger.extend(manual(p,ex,taxes,"daily",ref,ref_orders,daily,self.examples))
            self.ledger.extend(manual(p,ex,taxes,method,states,orders,candidate,self.examples))
        if method=="band05_es":
            self.gate_inputs=(ref,states,log,ex,taxes)

    def finish(self,p,source,cov,e):
        n=len(p.members)
        for b in (.02,.05,.10):
            targets=np.array([b,-b,np.nextafter(b,np.inf),np.nextafter(-b,-np.inf)])
            np.testing.assert_array_equal(outside(targets,np.zeros(4),np.ones(4),b),[False,False,True,True])
        for ntest in (1,50,100):
            weight=1./ntest
            endpoints=np.array([.45,.55,np.nextafter(.45,0.),np.nextafter(.55,1.)])
            np.testing.assert_array_equal(outside(weight*endpoints,np.full(4,.5*weight),
                np.full(4,weight),.05),[False,False,True,True])
        self.checks.append(dict(check="strict_boundary",cases=24,max_abs_error=0.,unit="decision"))
        def verify_es(e,cov,p,scenes,ratio,ex,tax):
            ref,states,log,ex,taxes=self.gate_inputs
            fixed=known_scenes(p,scenes,self.ann)
            residual=[]
            for k in (1,5,9):
                spot=p.preclose_prices[k]
                d=p.delta(spot[:n],k-.125)
                cap=np.where(p.preclose_tradable[k],.01*p.adv[k-1]/(CAPITAL*spot),0.)
                h,cash=states[k-1]; rh,rc=ref[k-1]
                rq=ex.round_order(np.r_[d,0.,0.]-rh,rh,cap)
                risk=physical_risk(fixed[k-1],rh,rq,rc,p,ex,k,taxes)
                desired=np.r_[np.where(abs(d*n-h[:n]*n)>.05,d-h[:n],0.),0.,0.]
                proposed=ex.round_order(desired,h,cap)
                fallback=ex.round_order(rh+rq-h,h,cap)
                f=physical_risk(fixed[k-1],h,fallback,cash,p,ex,k,taxes)
                a=physical_risk(fixed[k-1],h,proposed,cash,p,ex,k,taxes)
                r=log[k-1]
                residual.extend(np.abs(np.array([risk,a-risk,f-risk])-
                                       [r["reference_es_bp"],r["proposal_excess_bp"],r["fallback_excess_bp"]]))
            assert max(residual)<1e-8
            self.checks.append(dict(check="physical_scenario_es",cases=len(residual),
                                    max_abs_error=max(residual),unit="bp"))
        intraday_window(e,cov,p,source,True,verify_es)
        for k in (1,5,9):
            pp=copy(p)
            day=p.dates[k]
            begin=day+pd.Timedelta(hours=15)
            names=p.members+FUNDS
            shock=pd.Series(np.linspace(.85,1.15,len(names)),index=names)
            pp.raw_prices=p.raw_prices.copy();pp.raw_prices[k:]*=shock.to_numpy()
            pp.buy=p.buy.copy(); pp.buy[k:]=~p.buy[k:]
            pp.sell=p.sell.copy(); pp.sell[k:]=~p.sell[k:]
            pp.adv=p.adv.copy(); pp.adv[k:]*=4.
            raw=source["panels"][6].loc[:,names].copy()
            raw.loc[day:]*=shock
            panels=list(source["panels"]);panels[6]=raw
            def changed_reader(code,last_trade=False):
                _,bars=minute(code,last_trade)
                data=bars.copy()
                data.loc[data.timestamp.ge(begin),"close"]*=shock[code]
                return code,data
            def assess(method,p2,ex,tax,ref,rord,daily,states,orders,alt,log):
                err=max(np.max(abs(a-old)) for (a,_),old in zip(orders[:k],self.orders[method][:k]))
                assert err<1e-13
                self.checks.append(dict(check="causal_tape_"+method+"_k"+str(k),cases=k,
                                         max_abs_error=err,unit="portfolio inventory"))
            altered=source|dict(panels=panels,minute_reader=changed_reader)
            intraday_window(e,cov,pp,altered,True,partial(book,announcements=self.ann,verifier=assess))
        year=e["signal"][:4]
        assert len(self.examples)==2
        for items,label in [(self.examples,"hand_examples"),(self.ledger,"hand_ledger"),(self.checks,"checks")]:
            df=pd.DataFrame(items)
            for col in ("signal","names","adv_band","cap_band"):
                df[col]=e[col]
            df.to_csv(DATA/f"china_band_{label}_{year}.csv",index=False)
