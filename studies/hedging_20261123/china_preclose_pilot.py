"""Replay frozen Shenzhen 100-name books with prices known before the auction."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from copy import copy

import numpy as np
import pandas as pd
import requests

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_data import START,fetch_symbol
from china_transfer_lots import LotExecution
from conditional_tail_policy import RATE,Scenarios,replay,top_mean
from size_execution import CAPITALS,FUNDS,matched_groups,prepared_books
from split_policy import HERE


class MissingObservations(Exception):
    pass


def intraday_window(entry,cov,path,source,last_trade=False,evaluator=None):
    assets=path.members+FUNDS
    raw=source["panels"][6].loc[:,assets]
    prior=raw.index[raw.index<=path.dates[0]][-120:]
    np.testing.assert_array_equal(prior[-1],path.dates[0])
    calendar=prior.union(path.dates)
    reader=source.get("minute_reader",fetch_symbol)
    with ThreadPoolExecutor(4) as executor:
        marks={code:bars.set_index("timestamp") for code,bars in executor.map(reader,assets)}
    def matrix(field,hour,minute):
        stamps=calendar+pd.Timedelta(hours=hour,minutes=minute)
        return pd.DataFrame({code:frame[field].reindex(stamps).to_numpy() for code,frame in marks.items()},
                            index=calendar)
    pre,vol,close=matrix("close",14,30),matrix("volume",14,30),matrix("close",15,0)
    tick=np.r_[np.full(len(path.members),.01),[.001,.001]]
    checked=(close-raw.loc[calendar]).abs().lt(tick/2)
    valuation_ok=checked.loc[path.dates].copy()
    frozen=pd.DataFrame(False,index=path.dates,columns=assets)
    if "known_halts" in source:
        frozen=source["known_halts"].reindex(index=path.dates,columns=assets,fill_value=False)
        assert frozen.notna().all().all() and not frozen.iloc[0].any()
        prior_marks=raw.ffill().shift().loc[path.dates]
        held_marks=source["valuation_close"].loc[path.dates,assets]
        np.testing.assert_allclose(held_marks.to_numpy(),path.raw_prices,atol=1e-9)
        repeated=(held_marks-prior_marks).abs().lt(tick/2)
        assert not (frozen & (~repeated | vol.loc[path.dates].gt(0))).any().any()
        valuation_ok |= frozen
    unresolved=int((~valuation_ok).sum().sum())
    if unresolved:
        raise MissingObservations(f"{unresolved} unverified auction closing marks")
    # Historical scenario: today's remaining half-hour, then the chronological
    # next full day's total return. Neither leg may overlap the evaluation period.
    first=(close/pre).loc[prior[:-1]].to_numpy()
    good=checked.loc[prior[:-1]].all(axis=1).to_numpy() & np.isfinite(first).all(axis=1) & (first>0).all(axis=1)
    second=first[good]*(1+path.history_returns[1:][good])
    first=first[good]
    if len(first)<60:
        raise MissingObservations(f"Only {len(first)} synchronized historical scenarios")
    stock_count=len(path.members)
    path.prices=path.raw_prices/path.raw_prices[0]
    signal=pre.loc[path.dates].to_numpy(copy=True)
    if frozen.to_numpy().any():
        signal=np.where(frozen,prior_marks,signal)
    if not (np.isfinite(signal)&(signal>0)).all():
        raise MissingObservations("Missing fixed-book evaluation signal")
    path.preclose_tradable=vol.loc[path.dates].gt(0).to_numpy()
    ages=[]
    if last_trade:
        missing=np.flatnonzero((~path.preclose_tradable[1:,:stock_count]).any(axis=0))
        with ThreadPoolExecutor(4) as executor:
            for code,recent in executor.map(reader,[assets[j] for j in missing],[True]*len(missing)):
                j=assets.index(code)
                recent=recent.set_index(recent.timestamp.dt.normalize())
                for k in np.flatnonzero(~path.preclose_tradable[1:,j])+1:
                    day=path.dates[k]
                    if day not in recent.index or frozen.loc[day,code]:
                        continue
                    mark=recent.loc[day]
                    age=int((day+pd.Timedelta(hours=14,minutes=30)-mark.timestamp).total_seconds()/60)
                    assert 0<age<=30 and mark.volume>0 and mark.close>0
                    signal[k,j]=mark.close
                    path.preclose_tradable[k,j]=True
                    ages.append(age)
    path.preclose_prices=signal/path.raw_prices[0]
    capital=CAPITALS["fixed_total"]
    rate=np.where(path.dates>=pd.Timestamp("2023-08-28"),.0005,.001)
    execution=LotExecution(path,capital)
    fees=np.r_[np.full(stock_count,.0005),[.0001,.0001]]
    scenes=[]
    for k in range(1,len(path.dates)-1):
        p1=first*path.preclose_prices[k]
        p2=second*path.preclose_prices[k]
        scenes.append(Scenarios(p1,p2,path.option_value(p2[:,:stock_count],k+1),p1*fees,
            p1**1.5*(.2*path.sigma/np.sqrt(path.adv[k-1])),
            sell_tax=np.r_[np.full(stock_count,rate[k]),0.,0.],execution=execution,decision=k,
            first_rate=RATE*path.calendar_days[k-1],second_rate=RATE*path.calendar_days[k],
            known_cash_per_unit=path.cash_dividends[k]))
    if evaluator is not None:
        next_signal=(pre/close).loc[prior[1:]].to_numpy()[good]
        priced=checked.loc[prior[1:]].all(axis=1).to_numpy()[good]
        next_signal[~priced]=np.nan
        return evaluator(entry,cov,path,scenes,next_signal,execution,rate)
    audits={}
    rows=replay(cov,path,capital,["paired_orders"],scenes=scenes,audits=audits,sell_tax=rate,execution=execution)
    for k,(_,filled) in enumerate(audits["paired_orders"],start=1):
        assert not filled[~path.preclose_tradable[k]].any()
    if entry["signal"]==START:
        # Change the auction and every later close. The order already submitted
        # that afternoon, and every earlier order, must remain identical.
        for k in (1,5,9):
            shocked=copy(path)
            shocked.prices=path.prices.copy()
            shocked.prices[k:]*=np.linspace(.88,1.12,len(assets))
            check={}
            replay(cov,shocked,capital,["paired_orders"],scenes=scenes,audits=check,
                   sell_tax=rate,execution=execution)
            for original,changed in zip(audits["paired_orders"][:k],check["paired_orders"][:k]):
                np.testing.assert_array_equal(original[0],changed[0])
    return entry|dict(clock="14:30 last trade" if last_trade else "14:30",eligible_scenarios=len(first),
        restored_stock_decisions=len(ages),max_staleness_minutes=max(ages,default=0),
        total_staleness_minutes=sum(ages),terminal=str(path.dates[-1].date()),
        zero_volume_stock_decisions=int((~path.preclose_tradable[1:,:stock_count]).sum()))|rows[0]


def run(all_dates=False,last_trade=False):
    def target(adv,cap,date):
        return (g for g in matched_groups(adv,cap,date) if g[:3]==("low","small",100))
    old=pd.read_csv(HERE/"china_universe_2025_windows.csv.gz").query(
        "adv_band=='low' and cap_band=='small' and names==100 and method=='paired_orders'")
    calendar=pd.read_csv(HERE/"china_universe_2025_coverage.csv").query(
        "adv_band=='low' and cap_band=='small' and names==100").set_index("signal")
    starts=sorted(calendar.index) if all_dates else [START]
    source=inputs(2025)
    distributions=CashDistributions.load()
    rows,coverage=[],[]
    prefix="china_preclose_2025_recent" if last_trade else "china_preclose_2025"
    for entry,cov,path in prepared_books(cash_inputs=True,group_builder=target,fixed_signals=starts,**source):
        date=entry["signal"]
        original=calendar.loc[date]
        state=original.status
        if path is not None and state=="complete":
            assert distributions.reconcile(path)[0]==state
            try:
                rows.append(intraday_window(entry,cov,path,source,last_trade)|dict(phase=original.phase))
            except MissingObservations as exc:
                state=str(exc)
            except requests.HTTPError as exc:
                if exc.response.status_code!=404:
                    raise
                state="minute source lacks a frozen security"
        coverage.append(dict(signal=date,phase=original.phase,status=state))
        print(date,state,flush=True)
        if all_dates:
            pd.DataFrame(coverage).to_csv(HERE/f"{prefix}_coverage.csv",index=False)
            if rows:
                pd.DataFrame(rows).to_csv(HERE/f"{prefix}_windows.csv",index=False)
    result=pd.DataFrame(rows)
    if START not in set(result.signal):
        raise RuntimeError("Could not reproduce the originally verified pilot")
    cols=["clock","daily_loss_bp","alt_loss_bp","net_gain_bp","cost_saved_bp","D_bp",
          "daily_fills","alt_fills","deferred_pairs","eligible_scenarios","zero_volume_stock_decisions"]
    comparison=pd.concat([old[old.signal.eq(START)].assign(clock="prior close"),result[result.signal.eq(START)]])
    if not last_trade:
        comparison[cols].to_csv(HERE/"china_preclose_pilot.csv",index=False)
    print(comparison[cols].to_string(index=False))
    if all_dates:
        assert set(calendar.index)==set(pd.DataFrame(coverage).signal)
        summarize_clocks(old,result,prefix)


def summarize_clocks(old,result,prefix="china_preclose_2025"):
    paired=old[old.signal.isin(result.signal)]
    assert len(paired)==len(result) and set(paired.signal)==set(result.signal)
    out=[]
    for label,dates in [("all",result.signal),("after_pilot",result.loc[result.signal.ne(START),"signal"])]:
        for clock,frames in [("prior close",paired),(result.clock.iloc[0],result)]:
            g=frames[frames.signal.isin(dates)].sort_values("signal")
            if g.empty:
                continue
            assert (g.terminal.iloc[:-1].to_numpy()<=g.signal.iloc[1:].to_numpy()).all()
            base,alt=top_mean(np.stack([g.daily_loss_bp,g.alt_loss_bp]))
            np.testing.assert_allclose(g.net_gain_bp,g.cost_saved_bp-g.D_bp,atol=1e-7)
            out.append(dict(sample=label,clock=clock,windows=len(g),positive=int((g.net_gain_bp>1e-8).sum()),
                net_gain_bp=g.net_gain_bp.mean(),cost_saved_bp=g.cost_saved_bp.mean(),gross_bp=-g.D_bp.mean(),
                daily_es95_bp=base,alt_es95_bp=alt,es_change_bp=alt-base,tail_mass=len(g)*.05,
                daily_fills=g.daily_fills.mean(),alt_fills=g.alt_fills.mean()))
    results=pd.DataFrame(out)
    results.to_csv(HERE/f"{prefix}_summary.csv",index=False)
    print(results.to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--all-2025",action="store_true")
    parser.add_argument("--last-trade",action="store_true")
    args=parser.parse_args()
    run(args.all_2025,args.last_trade)
