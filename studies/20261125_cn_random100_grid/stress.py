"""Block new ETF buys at two limit-up closes; revalue inventory, later orders and execution charges."""

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

from grid import HERE, OUT, N, compare, old, sp, weights

DATES = pd.DatetimeIndex(["2024-09-30", "2024-10-08"])
SETTINGS = ((13,0), (15,1), (11,0))
SCENARIOS = ("original", "block_net_buys", "omit_two_gross_marks")
UNIT = 30_000.


def lower5(x):
    k=len(x)//20
    assert k and k*20==len(x)
    return np.partition(x,k-1)[:k].mean()


@njit(parallel=True, cache=True)
def overlay(goals, tape, which, restricted):
    books, cases, days=goals.shape
    cash=np.zeros((books,cases,4))
    # On the 2 stress dates record pre-mark value, gross price gain, submitted and filled notional, end value.
    events=np.zeros((books,cases,2,5))
    for b in prange(books):
        for k in range(cases):
            value=0.
            for t in range(days):
                ret, close, mid, prev, sd, adv, vol, week, can=tape[t]
                prior=value
                move=prior*ret if t else 0.
                cash[b,k,0]+=move
                cash[b,k,1]-=abs(prior)*(.08 if prior<0 else .02)/252 if t else 0.
                value+=move
                desire=fill=0.
                day=which[t]
                if vol>0 and (t==days-1 or (can and np.isfinite(mid))):
                    target=goals[b,k,t] if week and t<days-1 else 0.
                    before=prior/prev*mid
                    if t==days-1 or target!=before:
                        desire=(-value if target==0 else
                                np.sign(target-before)*np.floor(abs(target-before)/(100*mid)+.5)*100*close)
                        fill=0. if restricted and day>=0 and desire>0 else desire
                        if fill:
                            absolute=abs(fill)
                            root=np.sqrt(absolute/adv+1.e-10)
                            cash[b,k,2]+=absolute*(.0002 if fill>0 else .0007)
                            cash[b,k,3]+=absolute*.2*sd*root*min(1.,root/np.sqrt(.001))
                            value+=fill
                if day>=0:
                    events[b,k,day,0]=prior
                    events[b,k,day,1]=move
                    events[b,k,day,2]=desire
                    events[b,k,day,3]=fill
                    events[b,k,day,4]=value
            if abs(value)>=1.e-6:
                cash[b,k,0]=np.nan
    return cash,events


def month(z,fund):
    specs=[(2,1,0),*[(0 if ww else 3,p,2 if ww else 0) for p,ww in SETTINGS]]
    _,plan,_=old.stock_run(z,specs)
    beta,tape=old.fund_inputs(z,fund)
    days=len(tape)
    names=len(z.valid)
    books=weights(z.books['r100'],names)
    gap=(plan[:,0:1,:days]-plan[:,1:,:days])*(N*beta)[:,None,None]
    goals=(books@gap.reshape(names,-1)).reshape(500,3,days).clip(0.)
    dates=z.p.dates[z.ii[:days]]
    which=DATES.get_indexer(dates)
    base,ev0=overlay(goals,tape,which,False)
    stressed,ev1=overlay(goals,tape,which,True)
    assert np.isfinite(stressed).all() and np.isfinite(base).all()
    with np.load(OUT/f"{z.m}.npz") as f:
        money,etf_cost,daily=f["money"],f["etf_cost"],f["daily"]
    all_cases=[]
    checks=[]
    for k,(p,ww) in enumerate(SETTINGS):
        part=money[:,p-1,ww,1]
        cost=etf_cost[:,p-1,ww,1]
        expected=np.column_stack((part[:,4:],cost))
        checks.append(compare(base[:,k],expected))
        stocks=part[:,:4].sum(axis=1)
        observed=[]
        for eco in (base[:,k],stressed[:,k],base[:,k].copy()):
            price,carry,linear,impact=eco.T
            if len(observed)==2: price=price-ev0[:,k,:,1].sum(axis=1)
            observed.append(np.column_stack((stocks+price+carry-linear-impact,price,carry,linear,impact)))
        all_cases.append(np.stack(observed,axis=1))
    packets=[]
    for j in range(2):
        ticks=np.flatnonzero(which==j)
        if len(ticks): packets.append((j,tape[ticks[0]].copy(),ev0[:,:,j],ev1[:,:,j]))
    return np.stack(all_cases,axis=1),daily,checks,packets


def summarize(months, cash, daily):
    annual,summary=[],[]
    for k,(p,ww) in enumerate(SETTINGS):
        origin=cash[:,:,k,0,0]/UNIT
        for h,scenario in enumerate(SCENARIOS):
            x=cash[:,:,k,h,0]/UNIT
            base=daily/UNIT
            extra=x-origin
            a=[]
            for year in range(2013,2026):
                mask=months//100==year
                d=base[mask].ravel()
                gain=x[mask].ravel()
                daily_es=lower5(d)
                cand_es=lower5(d+gain)
                margin=cand_es-daily_es
                a.append(dict(period=p,ww=ww,scenario=scenario,year=year,books=len(d),gain_bp=gain.mean(),
                              net_change_vs_original_bp=extra[mask].mean(),daily_es_bp=daily_es,candidate_es_bp=cand_es,
                              es_margin_bp=margin,paired_es_bp=lower5(gain),passes=int(gain.mean()>=0 and margin>0)))
            annual.extend(a)
            weak=min(a,key=lambda v:v['es_margin_bp'])
            diff=cash[:,:,k,h]-cash[:,:,k,0]
            # Count changes beyond one cent per book. Ratios and means use all 77,000 books.
            summary.append(dict(period=p,ww=ww,scenario=scenario,books=x.size,gain_bp=x.mean(),
                                net_change_vs_original_bp=extra.mean(),changed_books=int((abs(extra)*UNIT>.01).sum()),
                                lower_books=int((extra*UNIT<-.01).sum()),higher_books=int((extra*UNIT>.01).sum()),
                                dual_years=sum(v['passes'] for v in a),weak_year=weak['year'],min_margin_bp=weak['es_margin_bp'],
                                failed_years=' '.join(str(v['year']) for v in a if not v['passes']),paired_es_bp=lower5(x.ravel()),
                                etf_price_change_bp=diff[...,1].mean()/UNIT,
                                etf_funding_change_bp=diff[...,2].mean()/UNIT,etf_cost_saved_bp=-diff[...,3:].sum(axis=-1).mean()/UNIT))
    return annual,summary


def main():
    set_num_threads(4)
    panel=sp.load_panel()
    fund=old.fund("159915")
    dates=sorted(int(f.stem) for f in OUT.glob("??????.npz"))
    results,bases,checks=[],[],[]
    packets={j:[] for j in range(2)}
    with threadpool_limits(limits=1,user_api='blas'):
        for m in dates:
            result,daily,errs,events=month(sp.cohorts.prepare(panel,m),fund)
            results.append(result)
            bases.append(daily)
            for (p,ww),err in zip(SETTINGS,errs): checks.append(dict(month=m,period=p,ww=ww,books=500,max_component_error_cny=err))
            for j,tape,base,stress in events: packets[j].append((m,tape,base,stress))
    assert len(dates)==154
    annual,summary=summarize(np.array(dates),np.stack(results),np.stack(bases))
    events=[]
    for j,all_windows in packets.items():
        original=np.concatenate([v[2] for v in all_windows])
        actual=np.concatenate([v[3] for v in all_windows])
        quotes=all_windows[0][1]
        for v in all_windows: np.testing.assert_array_equal(v[1],quotes)
        for k,(p,ww) in enumerate(SETTINGS):
            o=original[:,k]
            a=actual[:,k]
            # End-of-contract windows and openings count as live books on the day's calendar, with zeros as recorded.
            events.append(dict(period=p,ww=ww,date=DATES[j].date(),weekend=int(quotes[7]),close=quotes[1],
                               previous_raw=quotes[3],mid=quotes[2],adjusted_return=quotes[0],market_volume=quotes[6],
                               live_books=len(o),live_months=len(all_windows),original_buy_books=(o[:,3]>.01).sum(),
                               original_sell_books=(o[:,3]<-.01).sum(),original_buy_total_cny=np.maximum(o[:,3],0).sum(),
                               original_sell_total_cny=np.maximum(-o[:,3],0).sum(),stressed_buy_books=(a[:,3]>.01).sum(),
                               stressed_sell_books=(a[:,3]<-.01).sum(),denied_buy_books=(a[:,2]>.01).sum(),
                               denied_buy_cny=np.maximum(a[:,2],0).sum(),base_prior_value_total_cny=o[:,0].sum(),
                               stress_prior_value_total_cny=a[:,0].sum(),base_gross_all_books_bp=o[:,1].sum()/(77000*UNIT),
                               stress_gross_all_books_bp=a[:,1].sum()/(77000*UNIT),base_end_total_cny=o[:,4].sum(),
                               stress_end_total_cny=a[:,4].sum()))
    for rows,name in [(annual,"years"),(summary,"summary"),(events,"events"),(checks,"verification")]:
        pd.DataFrame(rows).to_csv(HERE/f"stress_{name}.csv",index=False,float_format="%.9f",lineterminator="\n")


if __name__=='__main__':
    main()
