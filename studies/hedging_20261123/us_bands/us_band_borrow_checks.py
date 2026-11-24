"""Independent integrated dollar ledger for each core signed book, including overnight claims."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_bands.us_band_borrow import optimum,packed
from us_joint_hedge import Market
from us_joint_run import Account
from us_market_data.us_reentry import panels


def full_account(m,meta,log,window):
    n=m.n
    initial=Account(m)
    held=initial.held.copy()
    cash=initial.cash
    collateral=claim=borrow=0.
    pending=defaultdict(float)
    err=0.
    for r in log.itertuples():
        k=r.k
        held*=m.splits[k]
        prior_short=-np.minimum(held[-2:],0.)@m.mid[k-1,-2:]
        for d in pd.date_range(m.dates[k-1]+pd.Timedelta(days=1),m.dates[k]):
            daily_fee=prior_short*.01/365
            cash-=max(-cash,0.)*.05/365+daily_fee
            borrow+=daily_fee
            if d==m.dates[k]:
                for i,pay,gross in m.events.get(d,()):
                    amt=held[i]*gross
                    pending[pay]+=amt
                    claim+=amt
            received=pending.pop(d,0.)
            cash+=received;claim-=received
        spot,target,cap,_,live=m.context(k,"preclose")
        center=held[:n]/(100*m.contracts[k])
        delta=m.signals["preclose" if live else "prior"][k]
        active=(delta<center-.05)|(delta>center+.05)
        if k==len(m.dates)-1:
            active[:]=True
        stock=np.where(active,np.clip(target-held[:n],-cap[:n],cap[:n]),0)
        assert packed(stock)==r.stock_order_hash
        orders=np.r_[stock,r.spy_order,r.qqq_order]
        fills=np.where(m.tradeable[k],orders,0.)
        assert packed(fills[:n])==r.stock_fill_hash
        paid=np.where(fills>0,fills*m.ask[k],fills*m.bid[k])
        com=np.where(fills!=0,np.maximum(abs(fills)*.005,.35),0.).sum()
        cash-=paid.sum()+com+abs(fills)@m.mid[k]*.0001
        held+=fills
        new_collateral=1.02*(-np.minimum(held[-2:],0.)@m.mid[k,-2:])
        cash+=collateral-new_collateral;collateral=new_collateral
        net=cash+collateral+claim+held@m.mid[k]-100*m.contracts[k]@m.option_mid[k]-initial.origin
        ob=cash*1e4/m.net_notional
        err=max(err,abs(ob-r.free_cash_bp),abs(collateral*1e4/m.net_notional-r.collateral_bp))
    np.testing.assert_allclose([net*1e4/m.net_notional,borrow*1e4/m.net_notional],
                               [window.pnl_bp,window.overlay_borrow_bp],atol=2e-8,rtol=0)
    assert err<1e-8
    return meta|dict(decisions=len(log),max_daily_free_cash_or_collateral_error_bp=err,
                     terminal_pnl_error_bp=abs(net*1e4/m.net_notional-window.pnl_bp))


def forced_check():
    m=SimpleNamespace(n=1,has_history=True,dates=range(11),net_notional=10000.,
                      cov=np.eye(3))
    info=(np.array([100.,10.,10.]),np.array([50.]),np.array([25,5,5]),None,True)
    q,force,_=optimum(m,info,np.array([0]),np.array([50]),np.array([-50,0]),2,"signed",.025)
    assert force and q[0]==5
    # At the terminal mark the same 5-share auction capacity still leaves a liability.
    q,_,_=optimum(m,info,np.array([0]),np.array([50]),np.array([-50,0]),10,"signed",.025)
    assert q[0]==5


def main():
    forced_check()
    journal=pd.read_csv(DATA/"us_band_borrow_orders.csv.gz").query("method=='signed'")
    windows=pd.read_csv(DATA/"us_band_borrow_windows.csv.gz").query("method=='signed'")
    rows=[]
    for y in (2020,2025):
        for e,z,lots in panels(y):
            w=windows[(windows.year==y)&(windows.start==e["start"])&(windows.names==e["names"])].squeeze()
            j=journal[(journal.year==y)&(journal.start==e["start"])&(journal.names==e["names"])].sort_values("k")
            rows.append(full_account(Market(z,lots,existing_mark=True),e,j,w))
    pd.DataFrame(rows).to_csv(DATA/"us_band_borrow_checks.csv",index=False)


if __name__=="__main__":
    main()
