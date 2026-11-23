"""Reconcile paid cash distributions against raw prices and independent daily returns."""
import numpy as np
import pandas as pd

from provider_audit import OUT
from size_execution import FUNDS
from us_option_pilot import cached


class CashDistributions:
    def __init__(self, equity, fund):
        equity=equity.copy()
        equity["stkcd"]=equity.stkcd.astype(str).str.zfill(6)
        equity["exdate"]=pd.to_datetime(equity.exdistdt)
        equity["paid"]=pd.to_datetime(equity.paydt.astype("Int64").astype(str),format="%Y%m%d",errors="coerce")
        self.equity=equity.set_index("exdate").sort_index()
        self.fund_dates=set(pd.to_datetime(fund.exdate.astype("Int64").astype(str),format="%Y%m%d"))

    @classmethod
    def load(cls,period=("2018-12-01","2025-12-31")):
        root=OUT/"china_hedge_cash_distributions"
        if period!=("2018-12-01","2025-12-31"):
            root=root/("_".join(period))
        stocks=cached("cash_and_share_events","""SELECT stkcd,disttyp,annodt,exdistdt,paydt,amount
            FROM csmar_trade.trdnew_cptl WHERE exdistdt BETWEEN %s AND %s
            AND markettype IN (4,16) ORDER BY exdistdt,stkcd,disttyp,paydt,amount""",period,root)
        funds=cached("fund_events","""SELECT symbol,secondaryexdividenddate AS exdate,
            secondarypaydate_dividend AS paydate,dividendpershare FROM csmar_funds.fund_funddividend
            WHERE symbol=ANY(%s) AND secondaryexdividenddate BETWEEN %s AND %s ORDER BY exdate,symbol""",
            (FUNDS,*(int(v.replace("-","")) for v in period)),root)
        return cls(stocks,funds)

    def reconcile(self,path):
        dates=path.dates
        raw=path.raw_prices
        n=len(path.members)
        selected=self.equity.loc[dates[1]:dates[-1]]
        selected=selected[selected.stkcd.isin(path.members)]
        meta=dict(distribution_rows=len(selected))
        if any(date in self.fund_dates for date in dates[1:]):
            return "etf_distribution",np.nan,meta
        if not np.isfinite(raw).all() or (raw<=0).any():
            return "invalid_raw_price",np.nan,meta
        if not selected.empty and (not selected.disttyp.eq("CA").all() or
                                   not selected.paid.eq(selected.index).all() or
                                   not selected.amount.gt(0).all() or not selected.index.isin(dates).all()):
            return "share_rights_or_payment_timing",np.nan,meta
        cash=np.zeros_like(raw)
        if not selected.empty:
            per_name=selected.groupby([selected.index,"stkcd"]).amount.sum()
            for (date,ticker),amount in per_name.items():
                cash[dates.get_loc(date),path.members.index(ticker)]=amount
        cash_yield=cash[1:]/raw[:-1]
        total=(raw[1:]+cash[1:])/raw[:-1]-1.
        reported=path.reported_total[1:]
        price_only=path.reported_price[1:]
        errors=[np.abs(total-(path.prices[1:]/path.prices[:-1]-1.)).max(),
                np.abs(reported-total[:,:n]).max(),
                np.abs(reported-price_only-cash_yield[:,:n]).max()]
        gap=float(np.max(errors))
        if not np.isfinite(gap) or gap>.0001:
            return "daily_returns_unreconciled",gap,meta
        path.cash_dividends=cash/raw[0]
        return "complete",gap,meta
