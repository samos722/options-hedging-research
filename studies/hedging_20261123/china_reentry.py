"""Two-close stock/ETF deferrals, with a separate daily book and physical lots."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from conditional_tail_policy import etf_cover, top_mean
from paired_orders import candidates
from size_execution import BP, CAPITALS, FUNDS, account, compare

CAPITAL = CAPITALS['fixed_total']
EPS = 1e-12


@dataclass
class History:
    take: np.ndarray
    first_buy: np.ndarray
    first_sell: np.ndarray
    next_buy: np.ndarray
    next_sell: np.ndarray
    next_live: np.ndarray


def historical_states(path, source, scene, next_signal):
    # Each row preserves a particular pair of consecutive, pre-inception market dates.
    raw = source['panels'][6]
    prior = raw.index[raw.index<=path.dates[0]][-120:]
    names = path.members+FUNDS
    history = path.history_returns[1:]
    ratios = scene.second_prices/scene.first_prices-1
    distances,indices=cKDTree(history).query(ratios,k=2)
    assert np.all(distances[:,0]<1e-10) and np.all(distances[:,1]>1e-10)
    positions=indices[:,0]
    np.testing.assert_allclose(ratios,history[positions],rtol=0,atol=1e-12)
    assert (np.diff(positions)>0).all() and prior[-1]==path.dates[0]
    take = np.isfinite(next_signal).all(axis=1)&(next_signal>0).all(axis=1)
    pos = positions[take]
    day1,day2=prior[pos],prior[pos+1]
    buy,sell=source['panels'][3:5]
    stamps=day2+pd.Timedelta(hours=14,minutes=30)
    vol=np.column_stack([source['volume_at'](code,stamps) for code in names])
    return History(take, buy.loc[day1,names].to_numpy(), sell.loc[day1,names].to_numpy(),
                   buy.loc[day2,names].to_numpy(), sell.loc[day2,names].to_numpy(),vol>0)


def costs(q, price, adv, sigma, units, ticket_lots, commission, spread, tax):
    """Per-asset fees, in units of initial capital. q is a number of physical lots."""
    signed=q*units*price
    value=np.abs(signed)
    full,rem=np.divmod(abs(q),ticket_lots)
    fee_per_lot=units*price*commission
    supplement=(full*np.maximum(5/CAPITAL-ticket_lots*fee_per_lot,0.)+
                (rem>0)*np.maximum(5/CAPITAL-rem*fee_per_lot,0.))
    return (value*(commission+spread+.2*sigma*np.sqrt(value*CAPITAL/adv)) +
            tax*np.maximum(-signed,0.)+supplement)


def fill(order, buy, sell):
    return np.where(((order>0)&~buy)|((order<0)&~sell),0,order)


def cap_lots(order, inventory, cap):
    return np.clip(order,-np.minimum(inventory,cap),cap)


def menu(full,held,spot,cap,adv,path,cov,execution,tax,k):
    n=len(path.members)
    unit=execution.units
    delta_units=full*unit
    direct=costs(full,spot,adv,path.sigma,unit,execution.ticket_lots[k],execution.rate,
                 np.r_[np.full(n,.0004),.00005,.00005],tax)
    paired=candidates(delta_units,(delta_units*spot)[:n],direct[:n],cov[:n,:n])[1:4]
    orders=[full.copy()]
    labels=['daily']
    for j in np.flatnonzero(full[:n]):
        q=full.copy();q[j]=0
        orders.append(q);labels.append('single')
    for rank,p in enumerate(paired,1):
        q=np.rint(p/unit).astype(int)
        gap=(full[:n]-q[:n])*unit[:n]*spot[:n]
        cover=etf_cover(gap,cov[:n,n:],cov[n:,n:],np.zeros(2),cap[n:]*spot[n:])
        eft=execution.round_order(np.r_[p[:n],cover/spot[n:]-held[n:]],held,cap)
        overlay=np.rint(eft/unit).astype(int)
        orders.append(q);labels.append('pair'+str(rank))
        if np.any(overlay!=q):
            orders.append(overlay);labels.append('pair'+str(rank)+'_etf')
    q=np.array(orders)
    _,i=np.unique(q,axis=0,return_index=True)
    i=np.sort(i)
    return q[i],np.array(labels)[i]


class MissingForecast(Exception):
    pass


class Forecast:
    def __init__(self,path,history,scene,ratio,k,held,delta,spot,cap,adv,ref_cash,known_div,execution,tax):
        self.hist,self.execution,self.k=history,execution,k
        self.units=execution.units
        n=len(path.members)
        self.adv,self.sigma=adv,path.sigma
        self.commission=execution.rate
        self.spread=np.r_[np.full(n,.0004),.00005,.00005]
        self.tax1,self.tax2=(np.r_[np.full(n,x),0.,0.] for x in tax)
        self.h0=np.rint(held/self.units).astype(int)
        self.p1=scene.first_prices[history.take]
        today_cash,next_cash=known_div
        self.p2=scene.second_prices[history.take]-next_cash
        self.next_div=next_cash
        self.rate1,self.rate2=scene.first_rate,scene.second_rate
        next_spot=self.p2*ratio[history.take]
        if not (np.isfinite(next_spot)&(next_spot>0)).all():
            raise MissingForecast('nonpositive projected ex-dividend mark')
        self.cap2=np.where(history.next_live,np.floor(.01*adv/(CAPITAL*next_spot*self.units)),0).astype(int)
        self.first_order=np.rint(execution.round_order(np.r_[delta,0.,0.]-held,held,cap)/self.units).astype(int)
        self.r1=fill(self.first_order,history.first_buy,history.first_sell)
        self.rh1=self.h0+self.r1
        target=path.delta(next_spot[:,:n],k+1-30/240)
        want=np.pad(target,((0,0),(0,2)))-(self.rh1*self.units)
        requested=np.sign(want)*np.floor(abs(want)/self.units+.5)
        submitted=cap_lots(requested,self.rh1,self.cap2).astype(int)
        self.next_target=self.rh1+submitted
        self.r2=fill(submitted,history.next_buy,history.next_sell)
        self.ref_end=self.rh1+self.r2
        self.fee1=self.fee(self.r1,self.p1,k,self.tax1,slice(None))
        self.fee2=self.fee(self.r2,self.p2,k+1,self.tax2,slice(None))
        self.div1=held@today_cash
        self.ref_cash1=self.cash_before(ref_cash)-(self.r1*self.units*self.p1+self.fee1).sum(axis=1)
        self.ref_wealth=(self.ref_cash1-self.rate2*np.maximum(-self.ref_cash1,0.)+
             (self.rh1*self.units*(self.p2+next_cash)).sum(axis=1)-self.fee2.sum(axis=1)-
             path.option_value(self.p2[:,:n],k+1))
        self.ref_cash=ref_cash

    def cash_before(self,cash):
        return cash-self.rate1*max(-cash,0.)+self.div1

    def fee(self,q,p,k,tax,j):
        return costs(q,p,self.adv[j],self.sigma[j],self.units[j],self.execution.ticket_lots[k][j],
                     self.commission[j],self.spread[j],tax[j])

    def effects(self,new_order,j):
        """Additive changes by asset before the only portfolio-wide nonlinearity, financing."""
        h=self.hist
        q1=fill(new_order,h.first_buy[:,j],h.first_sell[:,j])
        held=self.h0[j]+q1
        q2_req=cap_lots(self.next_target[:,j]-held,held,self.cap2[:,j])
        q2=fill(q2_req,h.next_buy[:,j],h.next_sell[:,j])
        dfee1=self.fee(q1,self.p1[:,j],self.k,self.tax1,j)-self.fee1[:,j]
        dfee2=self.fee(q2,self.p2[:,j],self.k+1,self.tax2,j)-self.fee2[:,j]
        dq=(q1-self.r1[:,j])*self.units[j]
        cash_change=-dq*self.p1[:,j]-dfee1
        pnl=dq*(self.p2[:,j]+self.next_div[j]-self.p1[:,j])-dfee1-dfee2
        fail=(held+q2)!=self.ref_end[:,j]
        return cash_change,pnl,fail

    def metrics(self,orders,cash,*,return_means=False):
        # For stocks the only change from the reference is deleting its entire first order.
        # Compute each such asset once; only the paired variants use an ETF overlay.
        n=len(self.h0)-2
        idx=slice(0,n)
        changed=(orders[:,:n]!=self.first_order[:n]).astype(float)
        assert ((orders[:,:n]==0)|(orders[:,:n]==self.first_order[:n])).all()
        isolated=self.effects(np.zeros(n,dtype=int),idx)
        cash_gap,gross_gap,mismatch=(changed@a.T for a in isolated)
        j=slice(n,None)
        for i in np.flatnonzero((orders[:,j]!=self.first_order[j]).any(axis=1)):
            a,b,c=self.effects(orders[i,j],j)
            cash_gap[i]+=a.sum(axis=1);gross_gap[i]+=b.sum(axis=1);mismatch[i]+=c.sum(axis=1)
        prior_gap=self.cash_before(cash)-self.cash_before(self.ref_cash)
        def funded(previous):
            dq=previous+cash_gap
            financing=self.rate2*(np.maximum(-self.ref_cash1,0.)-np.maximum(-(self.ref_cash1+dq),0.))
            return previous+gross_gap+financing
        local=funded(0.)
        accumulated=funded(prior_gap)
        np.testing.assert_allclose(local[0],0.,rtol=0,atol=1e-14)
        assert not mismatch[0].any()
        ref_es=top_mean(-self.ref_wealth)[0]
        mean=local.mean(axis=1)
        mean_ok=(mean>EPS)&(accumulated.mean(axis=1)>EPS)
        es_ok=(top_mean(-self.ref_wealth-local)<=ref_es+EPS)&(top_mean(-self.ref_wealth-accumulated)<=ref_es+EPS)
        worst=np.minimum(local.min(axis=1),accumulated.min(axis=1))
        result = mean,mean_ok&es_ok,(mismatch==0).all(axis=1),worst,local.min(axis=1)
        return (*result, accumulated.mean(axis=1)) if return_means else result


class Selector:
    def __init__(self,rule,path,cov,ref,history,scenes,ratio,execution,taxes,future_div):
        self.rule,self.p,self.cov,self.ref,self.hist=rule,path,cov,ref,history
        self.scenes,self.ratio,self.ex,self.taxes,self.future_div=scenes,ratio,execution,taxes,future_div
        self.force_next=False
        self.log=[]

    def qualify(self,projection,orders,cash,spot,row):
        mean,any_pass,reach,worst,local_worst=projection.metrics(orders,cash)
        strict=any_pass&reach&(worst>=-EPS)
        passed=strict if self.rule=='all_scenarios' else any_pass
        return mean,any_pass,reach,worst,local_worst,strict,passed

    def __call__(self,k,T,spot,held,delta,cap,adv,cash):
        ref,ref_cash=self.ref[k-1]
        ex=self.ex
        same=np.array_equal(np.rint(held/ex.units),np.rint(ref/ex.units))
        full=ex.round_order(np.r_[delta,0.,0.]-ref,ref,cap)
        row=dict(k=k,matched_before=bool(same),kind='follow',menu=0,mean_es_pass=0,reachable=0,
                 strict_pass=0,action='daily',score_bp=0.,local_worst_bp=0.,whole_worst_bp=0.)
        self.log.append(row)
        if self.force_next or not same:
            self.force_next=False;row['kind']='catchup'
            return ref+full-held
        if k==T:
            row['kind']='terminal'
            return np.r_[delta,0.,0.]-held
        if self.hist.take.sum()<60:
            row['kind']='insufficient_history'
            return np.r_[delta,0.,0.]-held
        row['kind']='opportunity'
        try:
            projection=Forecast(self.p,self.hist,self.scenes[k-1],self.ratio,k,held,delta,spot,cap,adv,ref_cash,
                                self.future_div[k],ex,self.taxes[k:k+2])
        except MissingForecast as error:
            row.update(kind='unsupported_projection',reason=str(error))
            return np.r_[delta,0.,0.]-held
        orders,labels=menu(projection.first_order,held,spot,cap,adv,self.p,self.cov,ex,projection.tax1,k)
        mean,any_pass,reach,worst,local_worst,strict,passed=self.qualify(projection,orders,cash,spot,row)
        pick=0
        if passed.any():
            best=mean[passed].max()
            pick=np.flatnonzero(passed&(mean>=best-EPS))[0]
        row.update(menu=len(orders)-1,mean_es_pass=int(any_pass.sum()),reachable=int(reach[1:].sum()),
                   strict_pass=int(strict.sum()),action=labels[pick],score_bp=mean[pick]*BP,
                   local_worst_bp=local_worst[pick]*BP,whole_worst_bp=worst[pick]*BP,
                   best_alternative_worst_bp=float(worst[1:].max()*BP) if len(worst)>1 else None,
                   mean_es_reachable=int((any_pass&reach).sum()),zero_scenario_shortfall=int((worst[1:]>=-EPS).sum()))
        self.force_next=bool(pick)
        if not pick:
            return np.r_[delta,0.,0.]-held
        return orders[pick]*ex.units


def known_next_cash(path,announcements):
    # The event table is indexed by publication before any orders are scored.
    # A date-only announcement cannot be relied upon at 14:30 on its publication date.
    amounts=np.zeros((len(path.dates),2,len(path.sigma)))
    for k in range(1,len(path.dates)-1):
        for leg in (0,1):
            ex_date=path.dates[k+leg]
            for j,symbol in enumerate(path.members):
                events=announcements.get((symbol,ex_date), ())
                if events:
                    expected=sum(a for _,a in events)/path.raw_prices[0,j]
                    np.testing.assert_allclose(expected,path.cash_dividends[k+leg,j],rtol=0,atol=1e-12)
                    amounts[k,leg,j]=sum(a for ann,a in events if ann<path.dates[k])/path.raw_prices[0,j]
    return amounts


def run_book(entry,cov,path,source,announcements,scenes,ratio,ex,taxes,check_future=False,
             rules=("mean_es","all_scenarios"),selector_factory=Selector):
    hist=historical_states(path,source,scenes[0],ratio)
    future_div=known_next_cash(path,announcements)
    common=(path,CAPITAL,1,np.zeros((2,len(path.members))),'lag_limits_long')
    ref,ref_orders=[],[]
    daily=account(*common,state_history=ref,audit=ref_orders,sell_tax=taxes,execution=ex)
    windows=[dict(method='daily',**compare(daily,daily))]
    journals=[]
    for rule in rules:
        choose=selector_factory(rule,path,cov,ref,hist,scenes,ratio,ex,taxes,future_div)
        states,orders=[],[]
        alt=account(*common,joint_policy=choose,state_history=states,audit=orders,sell_tax=taxes,execution=ex)
        out=compare(daily,alt)
        after=np.array([np.abs((a[0]-b[0])*path.prices[i]).sum()*BP for i,(a,b) in enumerate(zip(states,ref))])
        cash_gap=np.array([a[1]-b[1] for a,b in zip(states,ref)])
        wealth_gap=cash_gap+np.array([(a[0]-b[0])@path.prices[i] for i,(a,b) in enumerate(zip(states,ref))])
        np.testing.assert_allclose(wealth_gap[-1]*BP,out['net_gain_bp'],atol=1e-8)
        np.testing.assert_array_equal(np.rint(states[0][0]/ex.units),np.rint(ref[0][0]/ex.units))
        adopted=0
        for row in choose.log:
            k=row['k'];taken=row['action']!='daily'
            adopted+=taken
            if taken:
                assert row['matched_before'] and choose.log[k]['kind']=='catchup'
                if rule=='all_scenarios':assert row['whole_worst_bp']>=-EPS*BP
            def blocked(desired,fill_q,position):
                sig=path.preclose_prices[k]
                capacity=np.where(path.preclose_tradable[k],.01*path.adv[k-1]/(CAPITAL*sig),0.)
                plan=ex.round_order(np.clip(desired,-capacity,capacity),position,capacity)
                return int(np.count_nonzero(np.abs(plan-fill_q)>1e-13))
            cfills=orders[k-1][1]
            rfills=ref_orders[k-1][1]
            assert np.all(np.rint((states[k-1][0]+cfills)/ex.units)>=0)
            for order,positions in [(cfills,states),(rfills,ref)]:
                np.testing.assert_allclose(order/ex.units,np.rint(order/ex.units),rtol=0,atol=1e-8)
                np.testing.assert_allclose(positions[k][0]-positions[k-1][0],order,atol=1e-14)
            failed=blocked(*orders[k-1],states[k-1][0])
            row.update(method=rule,scenarios=int(hist.take.sum()),gap_after_bp=after[k],matched_after=after[k]<1e-8,
                 rejected_stock_etf_orders=failed,daily_rejected=blocked(*ref_orders[k-1],ref[k-1][0]),
                 etf_fills=int(np.count_nonzero(cfills[-2:])),cash_gap_bp=cash_gap[k]*BP,
                 stock_etf_hold_gap_bp=(wealth_gap[k]-cash_gap[k])*BP,
                 actual_two_close_gain_bp=(wealth_gap[k+1]-wealth_gap[k-1])*BP if taken else None,
                 matched_next_after=bool(after[k+1]<1e-8) if taken else None)
            journals.append(row)
        windows.append(dict(method=rule,opportunities=sum(r['kind']=='opportunity' for r in choose.log),
                 adoptions=adopted,catchup_days=sum(r['kind']=='catchup' for r in choose.log),
                 terminal_cash_gap_bp=cash_gap[-1]*BP,max_inventory_gap_bp=after.max(),
                 terminal_inventory_gap_bp=after[-1],**out))
        if check_future:
            check_causality(choose,choose.log,path,cov,ref,hist,scenes,ratio,ex,taxes,future_div,states,orders,selector_factory)
    return windows,journals


def check_causality(original,logs,path,cov,ref,hist,scenes,ratio,ex,taxes,future_div,states,orders,selector_factory=Selector):
    from copy import copy
    # Reconstruct today's order after perturbing the current auction and all subsequent outcomes.
    k=next((r['k'] for r in logs if r['action']!='daily'),1)
    changed=copy(path)
    changed.prices=path.prices.copy();changed.prices[k:]*=np.linspace(.85,1.15,len(path.sigma))
    changed.buy=path.buy.copy();changed.sell=path.sell.copy()
    changed.buy[k:]=~changed.buy[k:];changed.sell[k:]=~changed.sell[k:]
    changed.adv=path.adv.copy();changed.adv[k:]*=4
    cut=ref[:k]
    other=selector_factory(original.rule,changed,cov,cut,hist,scenes,ratio,ex,taxes,future_div)
    held,cash=states[k-1];spot=path.preclose_prices[k];n=len(path.members)
    cap=np.where(path.preclose_tradable[k],.01*path.adv[k-1]/(CAPITAL*spot),0.)
    vel=other(k,len(path.dates)-1,spot,held,path.delta(spot[:n],k-30/240),cap,path.adv[k-1],cash)
    np.testing.assert_allclose(vel,orders[k-1][0],rtol=0,atol=1e-13)
