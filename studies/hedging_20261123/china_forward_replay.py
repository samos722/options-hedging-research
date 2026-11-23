"""Apply the eight frozen hedge decisions to an independently reconstructed January 2026 book."""
from collections import defaultdict
from dataclasses import replace
from functools import partial

import numpy as np
import pandas as pd

from china_intraday_styles import KEY
from china_preclose_pilot import MissingObservations
from china_two_session import BlockSelector
from conditional_tail_policy import Selector
from size_execution import BP, CAPITALS, FUNDS, account, compare
from split_policy import HERE


class DistributionAccount:
    """Separate the right to cash on ex-date from financing cash on the actual payment date."""
    def __init__(self, dates, schedule):
        self.dates=dates
        self.schedule=schedule
        self.pending=defaultdict(float)
        self.states=[]
        self.claims=[]
        self.journal=[]

    @property
    def receivable(self):
        return sum(self.pending.values())

    def accrue(self,k,held,cash):
        previous,today=self.dates[k-1:k+1]
        earned=0.
        for asset,pay,unit_cash in self.schedule.get(today,[]):
            claim=held[asset]*unit_cash
            earned+=claim
            self.pending[pay]+=claim
        interest=paid=0.
        last=previous
        for pay in sorted({date for date in self.pending if date<=today} | {today}):
            assert previous<pay<=today
            charge=max(-cash,0.)*.03*(pay-last).days/365
            received=self.pending.pop(pay,0.)
            cash+=received-charge
            interest+=charge
            paid+=received
            last=pay
        # The legacy scenario scorer applies this period's financing once at the auction.
        # Invert the known carry so it starts with precisely the funded cash, excluding unpaid claims.
        rate=.03*(today-previous).days/365
        signal_cash=cash if cash>=0 else cash/(1+rate)
        self.states.append((held.copy(),signal_cash))
        self.claims.append(self.receivable)
        self.journal.append(dict(day=str(today.date()),earned=earned,paid=paid,receivable=self.receivable,
                                 cash_before_trade=cash,interest=interest))
        return cash,signal_cash,earned,interest


def event_schedule(path,events):
    assets=path.members+FUNDS
    plan=defaultdict(list)
    for r in events.itertuples():
        if r.symbol not in assets:
            continue
        ex,record,pay,ann=map(pd.Timestamp,(r.ex,r.record,r.pay,r.announcement))
        if not path.dates[0]<ex<=path.dates[-1]:
            continue
        k=path.dates.get_loc(ex)
        # Only a previous-close record date and an already public cash distribution are supported here.
        if record!=path.dates[k-1] or not ann<ex or not pay>=ex or not np.isfinite(r.cash) or r.cash<=0:
            raise MissingObservations("unsupported distribution timing or amount")
        j=assets.index(r.symbol)
        plan[ex].append((j,pay,r.cash/path.raw_prices[0,j]))
    return plan


def evaluate(entry,cov,path,scenes,next_signal,execution,taxes,method,events):
    capital=CAPITALS["fixed_total"]
    n=len(path.members)
    args=(path,capital,1,np.zeros((2,n)),"lag_limits_long")
    common=dict(sell_tax=taxes,execution=execution)
    schedule=event_schedule(path,events)
    scenes=[replace(s,known_cash_per_unit=None) for s in scenes]
    base=DistributionAccount(path.dates,schedule)
    daily_fills=[]
    daily=account(*args,distribution_account=base,audit=daily_fills,**common)
    alt=DistributionAccount(path.dates,schedule)
    if method=="forced":
        selector=BlockSelector(cov,scenes,base.states,"forced",path,next_signal)
    elif method!="daily":
        selector=Selector(cov,capital,scenes,base.states,method)
    def choose(k,T,spot,held,delta,capacity,adv,cash):
        return selector(k,T,spot,held,delta,capacity,adv,cash,receivable_gap=alt.receivable-base.claims[k-1])
    submitted=[]
    result=account(*args,distribution_account=alt,joint_policy=None if method=="daily" else choose,
                   audit=submitted,**common)
    metrics=compare(daily,result)
    metrics.setdefault("stamp_tax_saved_bp",0.)
    journal=[]
    for name,ledger,orders in (("daily",base,daily_fills),("candidate",alt,submitted)):
        state=pd.DataFrame(ledger.journal)
        np.testing.assert_allclose(state.earned.cumsum()-state.paid.cumsum(),state.receivable,atol=5e-14)
        for rec,(_,filled) in zip(ledger.journal,orders):
            journal.append({key:entry[key] for key in KEY} | dict(book=name,**rec,
                etf_fills=np.count_nonzero(filled[n:]),stock_fills=np.count_nonzero(filled[:n])))
    if method=="daily":
        np.testing.assert_allclose(metrics["net_gain_bp"],0,atol=1e-9)
        logs=[]
    else:
        logs=selector.rows if method=="forced" else selector.log
    return metrics | dict(method=method,terminal=str(path.dates[-1].date()),scenarios=len(scenes[0].first_prices),
        daily_unpaid_bp=base.receivable*BP,candidate_unpaid_bp=alt.receivable*BP,decisions=len(logs),
        infeasible=sum(r["infeasible"] for r in logs),etf_fills=sum(np.count_nonzero(q[n:]) for _,q in submitted)),journal


def main():
    from china_forward_source_panel import intraday, load
    choices=pd.read_csv(HERE/"style_year_transfer.csv")
    coverage=[]
    journals=[]
    for r in choices.itertuples():
        row=dict(signal="2026-01-05",names=r.names,adv_band=r.adv_band,cap_band=r.cap_band,method=r.selected)
        try:
            entry,cov,path,source=load(r.adv_band,r.cap_band,r.names,carry_halts=True)
            assert {k:entry[k] for k in KEY}=={k:row[k] for k in KEY}
            if path is None:
                raise MissingObservations(entry["status"])
            result,logs=intraday(entry,cov,path,source,partial(evaluate,method=r.selected,events=source["events"]))
            row.update(status="complete",known_halt_cells=int(source["known_halts"].to_numpy().sum()),**result)
            journals.extend(logs)
        except MissingObservations as error:
            row["status"]=str(error)
        coverage.append(row)
    frame=pd.DataFrame(coverage)
    frame.to_csv(HERE/"china_forward_replay_2026.csv",index=False)
    pd.DataFrame(journals).to_csv(HERE/"china_forward_replay_cash.csv",index=False)
    print(frame.to_string(index=False))


if __name__=="__main__":
    main()
