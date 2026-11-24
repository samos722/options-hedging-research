"""Independent dividend timing, lot-cap, and historical replay controls for the 2026 ledger."""
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd

from china_cash_distributions import CashDistributions
from china_forward_replay import DistributionAccount, evaluate
from china_historical import inputs
from china_intraday_styles import KEY
from china_preclose_pilot import intraday_window
from china_transfer_lots import LotExecution
from size_execution import prepared_books
from split_policy import HERE


def unit_checks():
    dates=pd.to_datetime(["2026-01-08","2026-01-09","2026-01-12","2026-01-13"])
    schedule={dates[1]:[(0,pd.Timestamp("2026-01-11"),.5),(1,dates[-1],.2)],
              dates[2]:[(0,pd.Timestamp("2026-01-21"),.4)]}
    ledger=DistributionAccount(dates,schedule)
    cash=-10.
    r=.03/365
    stock=[np.array([4.,3.]),np.array([2.,1.]),np.zeros(2)]
    cash,signal,e,i=ledger.accrue(1,stock[0],cash)
    np.testing.assert_allclose([cash,e,ledger.receivable,i],[-10-10*r,2.6,2.6,10*r])
    old=cash
    cash,signal,e,i=ledger.accrue(2,stock[1],cash)
    sunday=old-(-old)*2*r+2.
    expected=sunday-(-sunday)*r
    np.testing.assert_allclose([cash,e,ledger.receivable],[expected,.8,1.4])
    np.testing.assert_allclose(signal-max(-signal,0.)*3*r,cash)
    cash,signal,e,i=ledger.accrue(3,stock[2],cash)
    np.testing.assert_allclose([cash,ledger.receivable],[expected*(1+r)+.6,.8])
    dummy=SimpleNamespace(members=["301001","300001","000001"],raw_prices=np.ones((2,5)),
                          dates=pd.to_datetime(["2020-08-21","2020-08-24"]))
    lots=LotExecution(dummy,10_000_000.)
    order=lots.units*np.array([3001,3001,3001,0,0])
    assert lots.tickets(order,0)==3 and lots.tickets(order,1)==5
    assert lots.tickets(lots.units*np.array([3000,3000,3000,0,0]),1)==3


def historical():
    cash=CashDistributions.load()
    source=inputs(2025)
    w=pd.read_csv(HERE/"china_intraday_styles_2025_windows.csv.gz").set_index(KEY+["method"]).sort_index()
    covered=set(w.index.droplevel("method"))
    choices=pd.read_csv(HERE/"style_year_transfer.csv").set_index(KEY[1:]).selected
    count=events_seen=0
    for entry,cov,path in prepared_books(cash_inputs=True,fixed_signals=["2025-01-20","2025-03-25","2025-06-24"],**source):
        key=tuple(entry[k] for k in KEY)
        if key not in covered:
            continue
        assert cash.reconcile(path)[0]=="complete"
        equiv=[]
        for k,j in zip(*np.nonzero(path.cash_dividends)):
            symbol=path.members[j]
            day=path.dates[k]
            details=cash.equity.loc[[day]]
            known=details[details.stkcd.eq(symbol)].annodt.max()
            equiv.append(dict(symbol=symbol,announcement=pd.to_datetime(str(int(known)),format="%Y%m%d"),
                record=path.dates[k-1],ex=day,pay=day,cash=path.cash_dividends[k,j]*path.raw_prices[0,j]))
        ev=pd.DataFrame(equiv,columns=["symbol","announcement","record","ex","pay","cash"])
        method=choices.loc[key[1:]]
        test,_=intraday_window(entry,cov,path,source,True,partial(evaluate,method=method,events=ev))
        original=w.loc[(*key,"local_guard_etf" if method=="daily" else method)]
        np.testing.assert_allclose(test["daily_loss_bp"],original.daily_loss_bp,atol=1e-8)
        if method=="daily":
            assert abs(test["net_gain_bp"])<1e-9
        else:
            for metric in ("net_gain_bp","cost_saved_bp","alt_loss_bp","daily_fills","alt_fills"):
                np.testing.assert_allclose(test[metric],original[metric],atol=1e-8)
        events_seen+=len(ev)
        count+=1
    assert count>=16 and events_seen>0
    print("Reconciled",count,"forward-ledger controls and",events_seen,"same-day distribution book-events")


if __name__=="__main__":
    unit_checks()
    historical()
