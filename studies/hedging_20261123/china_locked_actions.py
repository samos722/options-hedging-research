"""Independent economic-unit replay for the locked 2019–23 local-guard ETF book."""
from dataclasses import replace
from functools import partial
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
import china_forward_replay as distribution
import china_preclose_data as tape
from china_action_audit import sources,verify
from china_locked_actions_sources import ROOT,target
from china_locked_actions_tape import paths
from china_preclose_pilot import MissingObservations,intraday_window
from china_split_terms import CAPITAL,DatedLots,check_contract
from china_split_preclose import cache_links
from size_execution import FUNDS
from provider_audit import OUT
from split_policy import HERE


class CalendarLots:
    """Previous-order execution with a physical board lot sized for each day's conversion."""
    def __init__(self,path,scale):
        self.lots=[DatedLots(path,a) for a in scale]
        self.k=0
        self.history=[]
        self.submitted=[]

    def initial(self,held):
        self.k=1
        self.history.append([])
        self.submitted.append([])
        return self.lots[0].initial(held)

    def round_order(self,q,held,cap):
        result=self.lots[self.k].round_order(q,held,cap)
        self.submitted[-1].append(np.rint(100*result/self.lots[self.k].units).astype(int))
        return result

    def tickets(self,q,k):
        assert k==self.k
        unit=self.lots[k].units/100
        qty=np.rint(q/unit).astype(int)
        assert np.all(qty%100==0)
        self.history[-1].append(qty)
        self.k+=1
        return self.lots[k].tickets(q,k)

    def extra(self,q,prices,k):
        return self.lots[k].extra(q,prices,k)


class ShareAccount(distribution.DistributionAccount):
    """Gross fractional delivery can differ from the model option multiplier."""
    def __init__(self,path,schedule,scale,mode,terminal_etf,registry):
        super().__init__(path.dates,schedule)
        self.path=path
        self.scale=scale
        self.mode=mode
        self.terminal_etf=terminal_etf
        self.registry=registry

    def accrue(self,k,held,cash):
        cash,signal_cash,earned,interest=super().accrue(k,held,cash)
        scale=self.scale
        initial=self.path.raw_prices[0]/CAPITAL
        bump=np.zeros(len(held))
        for j in np.flatnonzero(scale[k]!=scale[k-1]):
            old=held[j]*scale[k-1,j]/initial[j]
            assert abs(old-round(old))<1e-6
            entitlement=round(old)*(scale[k,j]/scale[k-1,j]-1)
            integral=abs(entitlement-round(entitlement))<1e-7
            if integral:
                credit=round(entitlement)
            elif self.terminal_etf and j==len(held)-2:
                credit=int(np.ceil(entitlement))
            else:
                if self.mode=='exact':
                    raise ValueError('noninteger entitlement requires a published fractional rule')
                credit=int(np.floor(entitlement) if self.mode=='floor' else np.ceil(entitlement))
            settled=round(old)+credit
            bump[j]=settled*initial[j]/scale[k,j]-held[j]
            self.registry.append(dict(day=str(self.dates[k].date()),asset=(self.path.members+FUNDS)[j],
                record_shares=round(old),exact_addition=entitlement,credited=credit,rounding=self.mode,
                actual_unit_change=bump[j]))
        held+=bump
        self.states[-1]=(held.copy(),signal_cash)
        # Only gross holding P&L uses the closing valuation of an awarded odd share.
        # The selector's holdings/cash and accrued cash claims contain no auction price.
        return cash,signal_cash,earned+float(bump@self.path.prices[k]),interest


def evaluate(e,c,p,scenes,next_signal,unused,taxes,*,scale,events,fractional,terminal_etf):
    n=len(p.members)
    np.testing.assert_array_equal(taxes,np.where(p.dates>=pd.Timestamp('2023-08-28'),.0005,.001))
    p.preclose_prices*=scale
    p.prices=p.raw_prices*scale/p.raw_prices[0]
    check_contract(p,scale)
    lots=CalendarLots(p,scale)
    adjusted=[]
    for k,s in enumerate(scenes,1):
        first,second=s.first_prices*scale[k],s.second_prices*scale[k]
        adjusted.append(replace(s,first_prices=first,second_prices=second,option_value=p.option_value(second[:,:n],k+1),
            trade_spread=s.trade_spread*scale[k],impact_unit=s.impact_unit*scale[k]**1.5,execution=lots.lots[k]))
    cases=['ceil','floor'] if fractional else ['exact']
    windows=[];audits=[]
    causality_checks=0
    for baseline_round in cases:
        for alt_round in cases:
            registries=[[],[]]
            modes=iter(zip([baseline_round,alt_round],registries))
            def ledger(dates,schedule):
                mode,reg=next(modes)
                return ShareAccount(p,schedule,scale,mode,terminal_etf,reg)
            with patch.object(distribution,'DistributionAccount',ledger):
                metric,journal=distribution.evaluate(e,c,p,adjusted,next_signal,lots,taxes,'local_guard_etf',events)
            np.testing.assert_allclose(metric['net_gain_bp'],metric['cost_saved_bp']-metric['D_bp'],atol=1e-8)
            if fractional and baseline_round==alt_round=='floor':
                # The issuer awards fractional new shares on the first post-inception
                # session. Revalue every future auction; both first-date physical
                # fills must agree under the same preclose signals and execution flags.
                from copy import copy
                changed=copy(p);changed.prices=p.prices.copy()
                changed.prices[1:]*=np.linspace(.85,1.15,len(p.members)+2)
                alternate=CalendarLots(p,scale)
                def changed_ledger(dates,schedule):
                    return ShareAccount(changed,schedule,scale,'floor',False,[])
                with patch.object(distribution,'DistributionAccount',changed_ledger):
                    distribution.evaluate(e,c,changed,adjusted,next_signal,alternate,taxes,'local_guard_etf',events)
                for original,perturbed,actual,changed_actual in zip(lots.submitted[-2:],alternate.submitted,lots.history[-2:],alternate.history):
                    np.testing.assert_array_equal(original[0],perturbed[0])
                    np.testing.assert_array_equal(actual[0],changed_actual[0])
                    causality_checks+=1
            cash_totals={}
            for name in ('daily','candidate'):
                daybook=pd.DataFrame([z for z in journal if z['book']==name])
                cash_totals[name+'_dividends_earned_bp']=daybook.earned.sum()*1e4
                cash_totals[name+'_dividends_paid_bp']=daybook.paid.sum()*1e4
                cash_totals[name+'_financing_bp']=daybook.interest.sum()*1e4
                assert abs(daybook.earned.sum()-daybook.paid.sum()-daybook.receivable.iloc[-1])<1e-13
            windows.append(metric|cash_totals|dict(signal=e['signal'],baseline_round=baseline_round,candidate_round=alt_round,
                changed_auctions_first_order_checks=causality_checks if fractional and baseline_round==alt_round=='floor' else 0,
                stock_zero_volume=int((~p.preclose_tradable[1:,:n]).sum())))
            for name,reg,trades in zip(['daily','candidate'],registries,lots.history[-2:]):
                for item in reg:
                    j=(p.members+FUNDS).index(item['asset'])
                    k=p.dates.get_loc(pd.Timestamp(item['day']))
                    actual=trades[k-1][j]
                    assert item['record_shares']+item['credited']+actual>=0
                    audits.append(dict(signal=e['signal'],book=name,baseline_round=baseline_round,candidate_round=alt_round,
                        real_fill_shares=int(actual),**item))
    return windows,audits


def replay(e,c,p,source,terms,actions,quotes):
    check,_,_,_=verify(p,actions,quotes)
    is_fund=e['signal']=='2022-08-15'
    if is_fund:
        assert check['reasons']=='terminal_etf_split' and check['mismatch_cells']==1
    else:
        assert not check['mismatch_cells'] and check['rights']==0
    real=terms[terms.asset.ne('510500')].copy()
    assert real.verified.all() and (pd.to_datetime(real.notice)<pd.to_datetime(real.day)).all()
    scale=np.ones_like(p.raw_prices)
    cash=real[real.issuer_cash.gt(0)].copy()
    events=[]
    for r in cash.itertuples():
        k=p.dates.get_loc(pd.Timestamp(r.day)); j=p.members.index(r.asset)
        assert pd.Timestamp(r.record)==p.dates[k-1]
        pays=set(r.source_pay.split('|'))
        assert len(pays)==1
        # Per economic unit present on record day, NOT per newly issued share.
        events.append(dict(symbol=r.asset,announcement=r.notice,record=r.record,ex=r.day,pay=pays.pop(),cash=r.issuer_cash))
    for r in real[real.stock_ratio.gt(0)].itertuples():
        assert r.listed==r.credit==r.day
        k=p.dates.get_loc(pd.Timestamp(r.day));j=p.members.index(r.asset)
        assert pd.Timestamp(r.record)==p.dates[k-1]
        scale[k:,j]*=1+r.issuer_ratio
    if is_fund:
        scale[-1,len(p.members)]*=1.14539
    for record in events:
        k=p.dates.get_loc(pd.Timestamp(record['ex']));j=p.members.index(record['symbol'])
        record['cash']*=scale[k-1,j]
    p.cash_dividends=np.zeros_like(p.raw_prices)
    events=pd.DataFrame(events,columns=['symbol','announcement','record','ex','pay','cash'])
    f=partial(evaluate,scale=scale,events=events,fractional=real.asset.eq('300232').any(),terminal_etf=is_fund)
    result=intraday_window(e,c,p,source,True,f)
    if any(terms.asset.eq('002460')):
        # The issuer explicitly identified shareholder value, amount, ex-date,
        # while a second dated source supplied the A-share listing date. The
        # only observed disposal fits the old, already freely tradable position.
        assert all(z['real_fill_shares']>=-z['record_shares'] for z in result[1] if z['asset']=='002460')
    return result


def run():
    raw_ann=pd.read_csv(OUT/'china_action_audit/2018-12-01/stock_actions.csv',dtype={'stkcd':str})
    announced=raw_ann[raw_ann.disttyp.eq('CA')].set_index(['stkcd','exdistdt']).annodt
    terms=pd.read_csv(HERE/'china_locked_actions_sources.csv',dtype={'asset':str})
    actions,quotes=sources(1)
    targets=target()
    wins=[];aud=[];coverage=[];controls=[]
    with patch.object(tape,'CACHE',ROOT/'minutes'):
        for year,t in targets.groupby('year'):
            full=pd.read_csv(HERE/f'china_locked_eras_{year}.csv.gz')
            match=full[full.adv_band.eq('high')&full.cap_band.eq('large')&full.names.eq(50)&full.status.eq('complete')].iloc[0]
            for e,c,p,data in paths(int(year),list(t.signal)+[match.signal]):
                sig=e['signal']
                cache_links(p.members+FUNDS,OUT/'china_preclose',ROOT/'minutes')
                if sig==match.signal:
                    # Use the original strict ordinary-stock treatment as the independent positive control.
                    from china_cash_distributions import CashDistributions
                    assert CashDistributions.load().reconcile(p)[0]=='complete'
                    sch=actions[actions.asset.isin(p.members)&actions.ex.between(p.dates[1],p.dates[-1])&actions.type.eq('CA')]
                    events=[dict(symbol=r.asset,announcement=pd.to_datetime(str(int(announced.loc[r.asset,str(r.ex.date())])),format='%Y%m%d'),record=p.dates[p.dates.get_loc(r.ex)-1],
                          ex=r.ex,pay=r.pay,cash=r.amount) for r in sch.itertuples()]
                    fn=partial(evaluate,scale=np.ones_like(p.raw_prices),events=pd.DataFrame(events),fractional=False,terminal_etf=False)
                    ww,_=intraday_window(e,c,p,data,True,fn)
                    fields=['net_gain_bp','alt_loss_bp','daily_loss_bp','cost_saved_bp','daily_fills','alt_fills']
                    np.testing.assert_allclose([ww[0][q] for q in fields],[match[q] for q in fields],atol=1e-8)
                    controls.append(dict(year=year,positive_control=sig,fields_checked=len(fields)))
                    continue
                rows=terms[terms.signal.eq(sig)]
                meta=dict(signal=sig,phase=int(t.set_index('signal').loc[sig].phase),year=year)
                if rows.rights.fillna(0).gt(0).any():
                    coverage.append(meta|dict(status='rights_subscription_and_contract_unresolved'))
                    continue
                try:
                    w,a=replay(e,c,p,data,rows,actions,quotes)
                    wins.extend(meta|z for z in w);aud.extend(meta|z for z in a)
                    status='fractional_scenarios' if len(w)>1 else 'complete'
                except MissingObservations as err:
                    status=str(err)
                coverage.append(meta|dict(status=status));print(sig,status,flush=True)
    for suffix,rr in [('coverage',coverage),('windows',wins),('allocations',aud),('controls',controls)]:
        pd.DataFrame(rr).to_csv(HERE/f'china_locked_actions_{suffix}.csv',index=False)
if __name__=='__main__':run()
