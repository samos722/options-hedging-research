"""Replay frozen Shenzhen 100-name books with prices known before the auction."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from china_cash_distributions import CashDistributions
from china_historical import inputs
from china_preclose_data import START,fetch_symbol
from china_transfer_lots import LotExecution
from conditional_tail_policy import RATE,Scenarios,replay
from size_execution import CAPITALS,FUNDS,matched_groups,prepared_books
from split_policy import HERE


class MissingObservations(Exception):
    pass


def intraday_window(entry,cov,path,source):
    assets=path.members+FUNDS
    raw=source["panels"][6].loc[:,assets]
    prior=raw.index[raw.index<=path.dates[0]][-120:]
    np.testing.assert_array_equal(prior[-1],path.dates[0])
    calendar=prior.union(path.dates)
    with ThreadPoolExecutor(4) as executor:
        marks={code:bars.set_index("timestamp") for code,bars in executor.map(fetch_symbol,assets)}
    def matrix(field,hour,minute):
        stamps=calendar+pd.Timedelta(hours=hour,minutes=minute)
        return pd.DataFrame({code:frame[field].reindex(stamps).to_numpy() for code,frame in marks.items()},
                            index=calendar)
    pre,vol,close=matrix("close",14,30),matrix("volume",14,30),matrix("close",15,0)
    tick=np.r_[np.full(100,.01),[.001,.001]]
    checked=(close-raw.loc[calendar]).abs().lt(tick/2)
    unresolved=int((~checked.loc[path.dates]).sum().sum())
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
    signal=pre.loc[path.dates].to_numpy()
    if not (np.isfinite(signal)&(signal>0)).all():
        raise MissingObservations("Missing fixed-book evaluation signal")
    path.preclose_prices=signal/path.raw_prices[0]
    path.preclose_tradable=vol.loc[path.dates].gt(0).to_numpy()
    capital=CAPITALS["fixed_total"]
    rate=np.full(len(path.dates),.0005)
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
    audits={}
    rows=replay(cov,path,capital,["paired_orders"],scenes=scenes,audits=audits,sell_tax=rate,execution=execution)
    for k,(_,filled) in enumerate(audits["paired_orders"],start=1):
        assert not filled[~path.preclose_tradable[k]].any()
    return entry|dict(clock="14:30",eligible_scenarios=len(first),terminal=str(path.dates[-1].date()),
        zero_volume_stock_decisions=int((~path.preclose_tradable[1:,:stock_count]).sum()))|rows[0]


def run(all_dates=False):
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
    for entry,cov,path in prepared_books(cash_inputs=True,group_builder=target,fixed_signals=starts,**source):
        date=entry["signal"]
        original=calendar.loc[date]
        state=original.status
        if path is not None and state=="complete":
            assert distributions.reconcile(path)[0]==state
            try:
                rows.append(intraday_window(entry,cov,path,source)|dict(phase=original.phase))
            except MissingObservations as exc:
                state=str(exc)
            except requests.HTTPError as exc:
                if exc.response.status_code!=404:
                    raise
                state="minute source lacks a frozen security"
        coverage.append(dict(signal=date,phase=original.phase,status=state))
        print(date,state,flush=True)
        if all_dates:
            pd.DataFrame(coverage).to_csv(HERE/"china_preclose_2025_coverage.csv",index=False)
            if rows:
                pd.DataFrame(rows).to_csv(HERE/"china_preclose_2025_windows.csv",index=False)
    result=pd.DataFrame(rows)
    if START not in set(result.signal):
        raise RuntimeError("Could not reproduce the originally verified pilot")
    cols=["clock","daily_loss_bp","alt_loss_bp","net_gain_bp","cost_saved_bp","D_bp",
          "daily_fills","alt_fills","deferred_pairs","eligible_scenarios","zero_volume_stock_decisions"]
    comparison=pd.concat([old[old.signal.eq(START)].assign(clock="prior close"),result[result.signal.eq(START)]])
    comparison[cols].to_csv(HERE/"china_preclose_pilot.csv",index=False)
    print(comparison[cols].to_string(index=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--all-2025",action="store_true")
    run(parser.parse_args().all_2025)
