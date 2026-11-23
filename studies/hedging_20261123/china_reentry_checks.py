"""Compare the vectorized selector to two explicit cash-and-stock ledgers per historical outcome."""
from collections import defaultdict
from functools import partial
from copy import copy

import numpy as np
import pandas as pd

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_pilot import intraday_window
from china_reentry import CAPITAL,EPS,Forecast,Selector,historical_states,known_next_cash,menu
from china_reentry_run import KEY,minute,volumes
from conditional_tail_policy import top_mean
from size_execution import account, prepared_books
from split_policy import HERE


def true_leg(hold,cash,order,price,div,buy,sell,adv,sigma,ex,k,tax,days):
    """Execute all alternative books for this one scenario at the common auction."""
    units=np.where(((order>0)&~buy)|((order<0)&~sell),0.,order)
    filled=hold+units
    margin=-np.minimum(cash,0.)*.03*days/365
    trade=units*price
    absolute=abs(trade)
    rate=np.r_[np.full(len(price)-2,.0005),.0001,.0001]
    direct=absolute@rate
    direct+=ex.extra(units,price[None,:],k)[:,0]
    direct+=(absolute*.2*sigma*np.sqrt(absolute*CAPITAL/adv)).sum(axis=1)
    direct+=np.maximum(-trade[:,:-2],0.).sum(axis=1)*tax
    funding=cash-margin+hold@div
    cash_out=funding-trade.sum(axis=1)-direct
    return filled,cash_out


def explicit(f,p,orders,spot,k,in_cash,alt_cash,known,ratio,ex,taxes):
    n=len(p.members)
    g=f.hist
    order=orders*ex.units
    nchoices=len(order)
    all_wealth=[]
    mismatch=[]
    h0=np.tile(f.h0*ex.units,(nchoices,1))
    for j in range(len(f.p1)):
        first,second=f.p1[j],f.p2[j]
        today_cash=np.full(nchoices,alt_cash)
        today_cash[0]=in_cash
        h1,c1=true_leg(h0,today_cash,order,first,known[0],g.first_buy[j],g.first_sell[j],
                       f.adv,p.sigma,ex,k,taxes[k],p.calendar_days[k-1])
        signal=second*ratio[j]
        cap=np.where(g.next_live[j],.01*f.adv/(CAPITAL*signal),0.)
        target=np.r_[p.delta(signal[:n],k+1-30/240),0.,0.]
        daily_order=ex.round_order(np.clip(target-h1[0],-cap,cap),h1[0],cap)
        desired=h1[0]+daily_order
        catch=ex.round_order(np.clip(desired-h1,-cap,cap),h1,cap)
        np.testing.assert_allclose(catch[0],daily_order,atol=1e-13)
        h2,c2=true_leg(h1,c1,catch,second,known[1],g.next_buy[j],g.next_sell[j],
                       f.adv,p.sigma,ex,k+1,taxes[k+1],p.calendar_days[k])
        value=c2+h2@second-p.option_value(second[:n],k+1)
        all_wealth.append(value)
        mismatch.append((np.rint(h2/ex.units)!=np.rint(h2[0]/ex.units)).any(axis=1))
    w=np.array(all_wealth).T
    return w,(~np.array(mismatch)).all(axis=0)


def check_one(e,cov,p,sc,ratio,ex,taxes,*,source,ann):
    hist=historical_states(p,source,sc[0],ratio)
    assert hist.take.sum()>=60
    known=known_next_cash(p,ann)
    states=[]
    account(p,CAPITAL,1,np.zeros((2,len(p.members))),'lag_limits_long',execution=ex,sell_tax=taxes,state_history=states)
    k=1
    spot=p.preclose_prices[k];adv=p.adv[k-1];held,cash=states[k-1]
    delta=p.delta(spot[:len(p.members)],k-30/240)
    cap=np.where(p.preclose_tradable[k],.01*adv/(CAPITAL*spot),0.)
    f=Forecast(p,hist,sc[k-1],ratio,k,held,delta,spot,cap,adv,cash,known[k],ex,taxes[k:k+2])
    orders,_=menu(f.first_order,held,spot,cap,adv,p,cov,ex,f.tax1,k)
    local,reach=explicit(f,p,orders,spot,k,cash,cash,known[k],ratio[hist.take],ex,taxes)
    max_error=0.
    checked=0
    # Verify the real-account gate with a pre-existing surplus and a deficit.
    for change in (.00015,-.00015):
        alt,reach2=explicit(f,p,orders,spot,k,cash,cash+change,known[k],ratio[hist.take],ex,taxes)
        # Row zero in the explicit run is the independent reference. All vectorized
        # candidates, including its fallback proposal, start from the candidate cash.
        a,flag,reachable,worst,wlocal=f.metrics(orders,cash+change)
        difference=local-local[0]
        previous=alt-local[0]
        np.testing.assert_allclose(local[0],f.ref_wealth,rtol=0,atol=1e-13)
        np.testing.assert_allclose(a,difference.mean(axis=1),rtol=0,atol=1e-13)
        np.testing.assert_allclose(wlocal,difference.min(axis=1),rtol=0,atol=1e-13)
        np.testing.assert_allclose(worst[1:],np.minimum(difference.min(1),previous.min(1))[1:],rtol=0,atol=1e-13)
        np.testing.assert_array_equal(reachable,reach);np.testing.assert_array_equal(reach2,reach)
        good=(a>EPS)&(previous.mean(1)>EPS)&(top_mean(-local)<=top_mean(-local[0])[0]+EPS)&(top_mean(-alt)<=top_mean(-local[0])[0]+EPS)
        np.testing.assert_array_equal(flag[1:],good[1:])
        max_error=max(max_error, float(np.max(np.abs(a-difference.mean(axis=1)))))
        checked+=(len(orders)-1)*local.shape[1]
    perturbed=copy(p)
    perturbed.prices=p.prices.copy();perturbed.prices[k:]*=np.linspace(.75,1.25,len(p.sigma))
    perturbed.buy=p.buy.copy();perturbed.buy[k:]=~p.buy[k:]
    perturbed.sell=p.sell.copy();perturbed.sell[k:]=~p.sell[k:]
    perturbed.adv=p.adv.copy();perturbed.adv[k:]*=5
    perturbed.preclose_prices=p.preclose_prices.copy();perturbed.preclose_prices[k+1:]*=.7
    perturbed.preclose_tradable=p.preclose_tradable.copy();perturbed.preclose_tradable[k+1:]=False
    guards=0
    for rule in ('mean_es','all_scenarios'):
        original=Selector(rule,p,cov,states,hist,sc,ratio,ex,taxes,known)
        altered=Selector(rule,perturbed,cov,states[:k],hist,sc,ratio,ex,taxes,known)
        args=(k,len(p.dates)-1,spot,held,delta,cap,adv,cash)
        np.testing.assert_array_equal(original(*args),altered(*args))
        guards+=1
    return dict(actions=len(orders)-1,scenarios=local.shape[1],action_scenario_cash_cases=checked,
                max_mean_error=max_error,future_order_checks=guards)


def main():
    c=CashDistributions.load()
    ann=defaultdict(list)
    for r in c.equity[c.equity.disttyp.eq('CA')].itertuples():
        ann[(r.stkcd,r.Index)].append((pd.to_datetime(r.annodt,format='%Y%m%d',errors='coerce'),r.amount))
    checks=[]
    for year in (2024,2025):
        src=inputs(year)
        src=src|dict(minute_reader=minute,volume_at=lambda code,ts:volumes(code).reindex(ts).to_numpy())
        w=pd.read_csv(HERE/f'china_reentry_windows_{year}.csv.gz')
        d=pd.read_csv(HERE/f'china_reentry_decisions_{year}.csv.gz')
        old=pd.read_csv(HERE/f'china_intraday_styles_{year}_windows.csv.gz').query("method=='forced'")
        matched=w.merge(old[KEY+['daily_loss_bp','daily_fills']],on=KEY,validate='many_to_one',suffixes=('','_old'))
        assert len(matched)==3*len(old)==len(w)
        np.testing.assert_allclose(matched.daily_loss_bp,matched.daily_loss_bp_old,rtol=0,atol=1e-8)
        np.testing.assert_array_equal(matched.daily_fills,matched.daily_fills_old)
        np.testing.assert_allclose(w.net_gain_bp,w.cost_saved_bp-w.D_bp,atol=1e-8)
        np.testing.assert_allclose(w.net_gain_bp,w.daily_loss_bp-w.alt_loss_bp,atol=1e-8)
        assert not d.duplicated(KEY+['method','k']).any()
        for _,g in d.sort_values('k').groupby(KEY+['method']):
            mask=g.action.ne('daily')
            assert g.loc[mask,'matched_before'].all() and g.loc[mask,'kind'].eq('opportunity').all()
            assert g.kind.shift(-1)[mask].eq('catchup').all()
            np.testing.assert_array_equal(g.matched_after.to_numpy()[:-1],g.matched_before.to_numpy()[1:])
            assert not (~g.matched_before & ~g.kind.eq('catchup')).any()
            if g.method.iloc[0]=='all_scenarios':
                assert g.loc[mask,'whole_worst_bp'].ge(-EPS*1e4).all()
        select=old[(old.adv_band.eq('high')&old.cap_band.eq('large')&old.names.eq(50))|
                   (old.adv_band.eq('low')&old.cap_band.eq('small')&old.names.eq(100))]
        selected=select.sort_values('signal').groupby(['names','adv_band','cap_band']).head(1).set_index(KEY)
        for e,cov,p in prepared_books(cash_inputs=True,fixed_signals=sorted(selected.index.unique('signal')),**{
                k:src[k] for k in ('panels','cap_history','start_date')}):
            key=tuple(e[k] for k in KEY)
            if key not in selected.index:continue
            assert c.reconcile(p)[0]=='complete'
            fn=partial(check_one,source=src,ann=ann)
            rec=intraday_window(e,cov,p,src,True,fn)
            checks.append(dict(year=year,**dict(zip(KEY,key)),**rec))
    pd.DataFrame(checks).to_csv(HERE/'china_reentry_checks.csv',index=False)
    print(pd.DataFrame(checks).to_string(index=False))


if __name__=='__main__':
    main()
