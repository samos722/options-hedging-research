"""Fixed stock orders and self-financing conditional long/short SPY and QQQ overlays."""
from collections import defaultdict
from hashlib import sha256

import numpy as np
import pandas as pd

from conditional_tail_policy import etf_cover
from delta_bands import DATA
from size_execution import BP
from us_band import band_trade
from us_joint_hedge import ANNUAL_FUNDING, EQUITY_SLIPPAGE, Market, commission, full_order
from us_joint_run import Account
from us_portfolios.us_joint_stress import CASES, shock
from us_market_data.us_reentry import panels

# Negative limits are assumed end-of-close exposures per fund relative to initial notional.
SPECS={"none":(0.,0.),"long":(0.,0.),"signed":(.025,.01),"low_fee":(.025,0.),
       "high_fee":(.025,.05),"zero_supply":(0.,.01),"tight_supply":(.0025,.01),"wide_supply":(.10,.01)}
PRIMARY=("none","long","signed")


def optimum(m,info,stock_requested,stock_before,held,k,method,short_limit):
    spot,target,limits,_,live=info
    fund_spot=spot[-2:]
    qtycap=limits[-2:].astype(int)
    terminal=k==len(m.dates)-1
    upper=np.floor(.10*m.net_notional/fund_spot).astype(int)
    lower=-np.floor(short_limit*m.net_notional/fund_spot).astype(int)
    if method=="none" or terminal or not (live and m.has_history):
        return np.clip(-held,-qtycap,qtycap),bool((held<lower).any()),np.zeros(2,int)
    # A lower supply limit may make the exposure bounds unreachable today. Give
    # forced covering priority while respecting the available daily order capacity.
    lo=np.maximum(lower,held-qtycap);hi=np.minimum(upper,held+qtycap)
    forced=held<lower
    above=lo>hi
    if above.any():
        closest=np.where(held<lower,held+qtycap,held-qtycap)
        lo[above]=hi[above]=closest[above]
    gap=(target-stock_before-stock_requested)*spot[:m.n]
    solution=etf_cover(gap,m.cov[:m.n,-2:],m.cov[-2:,-2:],lo*fund_spot,hi*fund_spot)
    shares=np.clip(np.floor(solution/fund_spot+.5).astype(int),lo,hi)
    demand=np.linalg.lstsq(m.cov[-2:,-2:],gap@m.cov[:m.n,-2:],rcond=None)[0]
    assert (abs(shares-held)<=qtycap).all()
    return shares-held,bool(forced.any()),(demand<-.000001).astype(int)


class Overlay:
    def __init__(self, rate):
        self.held=np.zeros(2,dtype=int)
        self.free=self.collateral=self.claim=0.
        self.due=defaultdict(float)
        self.rate=rate
        self.cost=dict(spread=0.,commission=0.,slippage=0.,funding=0.,borrow=0.)
        self.mark_pnl=self.dividends=0.
        self.tickets=self.rejected=self.short_calendar_days=0
        self.dividend_owed=0.
        self.lastwealth=0.

    def record(self,m,k,want,stock_cash,stock_paid):
        prev=m.mid[k-1,-2:];market=m.mid[k,-2:]
        previous_shares=self.held.copy()
        borrowed=np.maximum(-previous_shares,0)@prev
        np.testing.assert_allclose(self.collateral,1.02*borrowed,atol=1e-7)
        inc=dict.fromkeys(self.cost,0.)
        day_claim=0.
        for day in pd.date_range(m.dates[k-1]+pd.Timedelta(days=1),m.dates[k]):
            # The stock account and the full book pay from their own free cash.
            base_i=max(-stock_cash,0.)*ANNUAL_FUNDING/365
            full_i=max(-(stock_cash+self.free),0.)*ANNUAL_FUNDING/365
            funding=full_i-base_i
            fee=borrowed*self.rate/365
            self.free-=funding+fee
            inc["funding"]+=funding;inc["borrow"]+=fee
            self.short_calendar_days+=int(borrowed>0)
            stock_cash+=stock_paid.get(day,0.)-base_i
            if day==m.dates[k]:
                for j,pay,rate in m.events.get(day,()):
                    if j>=m.n:
                        claim=previous_shares[j-m.n]*rate
                        self.due[pay]+=claim
                        self.claim+=claim
                        self.dividends+=claim;day_claim+=claim
                        self.dividend_owed+=max(-claim,0.)
            paid=self.due.pop(day,0.)
            self.free+=paid;self.claim-=paid
        expected_stock_pretrade_cash=stock_cash
        fill=np.where(m.tradeable[k,-2:],want,0).astype(int)
        self.rejected+=np.count_nonzero(want-fill)
        self.tickets+=np.count_nonzero(fill)
        inc["spread"]=abs(fill)@((m.ask[k,-2:]-m.bid[k,-2:])/2)
        inc["commission"]=float(commission(fill))
        inc["slippage"]=abs(fill)@market*EQUITY_SLIPPAGE
        self.free-=fill@market+inc["spread"]+inc["commission"]+inc["slippage"]
        self.held+=fill
        collateral=1.02*(np.maximum(-self.held,0)@market)
        self.free+=self.collateral-collateral
        self.collateral=collateral
        self.mark_pnl+=previous_shares@(market-prev)
        for c in inc:self.cost[c]+=inc[c]
        wealth=self.free+collateral+self.claim+self.held@market
        np.testing.assert_allclose(wealth,self.mark_pnl+self.dividends-sum(self.cost.values()),atol=2e-7,rtol=0)
        self.lastwealth=wealth
        return inc,fill,expected_stock_pretrade_cash,day_claim


def packed(q):
    return sha256(np.asarray(q,dtype="<i8").tobytes()).hexdigest()[:16]


def simulate(m,meta,expected):
    n=m.n;scale=BP/m.net_notional
    daily,band=Account(m),Account(m)
    overlay={name:Overlay(fee) for name,(_,fee) in SPECS.items()}
    stress={name:dict.fromkeys(CASES,-np.inf) for name in ["daily",*SPECS]}
    stock_due=defaultdict(float)
    rows=[]
    def add_stress(k):
        for case in CASES:
            move,option=shock(m,k,case)
            for name,base in [("daily",daily),*((name,band) for name in SPECS)]:
                additional=0. if name=="daily" else overlay[name].lastwealth+overlay[name].held@move[-2:]
                value=base.pnl+base.held@move-option+additional
                stress[name][case]=max(stress[name][case],-value*scale)
    add_stress(0)
    for k in range(1,len(m.dates)):
        daily.held*=m.splits[k];band.held*=m.splits[k]
        assert (m.splits[k,-2:]==1.).all()
        info=m.context(k,"preclose");live=info[-1]
        daily_order=full_order(daily,info)
        stock_order=full_order(band,info)
        if k<len(m.dates)-1:
            signal=m.signals["preclose" if live else "prior"][k]
            stock_order[:n]=band_trade(signal,100*m.contracts[k],band.held[:n],stock_order[:n],.05)
        assert not stock_order[-2:].any()
        proposals={name:optimum(m,info,stock_order[:n],band.held[:n],o.held,k,name,short)
                   for name,(short,_) in SPECS.items() for o in [overlay[name]]}
        date=m.dates[k]
        for j,pay,rate in m.events.get(date,()):
            if j<n:stock_due[pay]+=band.held[j]*rate
        stock_open=band.cash
        band.record(m,k,stock_order);daily.record(m,k,daily_order)
        sf=np.where(m.tradeable[k],stock_order,0.)
        stock_pre=band.cash+sf@m.mid[k]+abs(sf)@((m.ask[k]-m.bid[k])/2)+abs(sf)@m.mid[k]*EQUITY_SLIPPAGE+commission(sf)
        for name,o in overlay.items():
            want,forced,demand=proposals[name]
            inc,fill,pre,div=o.record(m,k,want,stock_open,stock_due)
            np.testing.assert_allclose(pre,stock_pre,atol=1e-6,rtol=0)
            if name=="none":
                assert abs(o.lastwealth)<1e-10
            row=meta|dict(method=name,k=k,date=str(date.date()),stock_order_hash=packed(stock_order[:n]),
                   stock_fill_hash=packed(sf[:n]),spy_order=int(want[0]),qqq_order=int(want[1]),spy_fill=int(fill[0]),qqq_fill=int(fill[1]),
                   spy_held=int(o.held[0]),qqq_held=int(o.held[1]),short_mv_bp=o.collateral/1.02*scale,
                   collateral_bp=o.collateral*scale,free_cash_bp=(band.cash+o.free)*scale,
                   dividend_right_bp=div*scale,unsettled_signed_etf_dividend_bp=o.claim*scale,
                   supply_forced_cover=forced,unconstrained_negative=bool(demand.any()),
                   etf_rejected=int(np.count_nonzero(want-fill)),etf_tickets=int(np.count_nonzero(fill)),
                   etf_wealth_vs_no_fund_bp=o.lastwealth*scale,wealth_gain_vs_daily_bp=(band.pnl+o.lastwealth-daily.pnl)*scale,
                   **{c+"_delta_bp":v*scale for c,v in inc.items()})
            rows.append(row)
        assert np.array_equal(overlay["zero_supply"].held,overlay["long"].held)
        np.testing.assert_allclose(overlay["zero_supply"].lastwealth,overlay["long"].lastwealth,atol=1e-7)
        if k<len(m.dates)-1:add_stress(k)
    for name,account in [("daily",daily),("band05",band)]:
        w=expected.loc[name]
        np.testing.assert_allclose([account.pnl*scale,account.tickets,account.rejected],
                                   [w.alt_pnl_bp,w.tickets,w.rejected],rtol=0,atol=2e-8)
    funds=[]
    for name in ("daily",*SPECS):
        b=daily if name=="daily" else band
        o=Overlay(0.) if name=="daily" else overlay[name]
        total=b.pnl+o.lastwealth
        costs={k:v*scale for k,v in o.cost.items()}
        all_cost=sum(b.cost.values())+sum(o.cost.values())
        np.testing.assert_allclose(total,b.gross+o.mark_pnl+o.dividends-all_cost,atol=1e-6,rtol=0)
        funds.append(meta|dict(method=name,historical_risk=m.has_history,notional=m.net_notional,terminal=str(m.dates[-1].date()),
             pnl_bp=total*scale,loss_bp=-total*scale,cost_bp=all_cost*scale,
             stock_holding_bp=b.stock_gain*scale,etf_mark_gain_bp=o.mark_pnl*scale,etf_dividend_bp=o.dividends*scale,
             short_dividend_owed_bp=o.dividend_owed*scale,etf_gross_bp=(o.mark_pnl+o.dividends)*scale,
             ending_etf_shares_abs=int(abs(o.held).sum()),end_signed_etf_claim_bp=o.claim*scale,
             trading_tickets=b.tickets+o.tickets,etf_tickets=o.tickets,etf_rejected=o.rejected,
             short_calendar_days=o.short_calendar_days,
             **{"overlay_"+c+"_bp":v for c,v in costs.items()},**{case+"_worst_bp":v for case,v in stress[name].items()}))
    return funds,rows


def run():
    ws,ds=[],[]
    for year in (2020,2025):
        baseline=pd.read_csv(DATA/f"us_band_{year}_windows.csv.gz").query("method in ['daily','band05']")
        for meta,z,counts in panels(year):
            assert z.funds==["SPY","QQQ"]
            assert list(z.etf_permno)==[84398,86755],z.etf_permno
            target=baseline.loc[baseline.start.eq(meta["start"])&baseline.names.eq(meta["names"])].set_index("method")
            assert target.index.is_unique and len(target)==2
            a,b=simulate(Market(z,counts,existing_mark=True),meta,target)
            ws.extend(a);ds.extend(b)
        print(year,"finished",flush=True)
    windows=pd.DataFrame(ws);journal=pd.DataFrame(ds)
    assert len(windows)==60*9 and len(journal)==60*8*10
    assert journal.groupby(["year","start","names","k"])[["stock_order_hash","stock_fill_hash"]].nunique().eq(1).all().all()
    for frame,name in [(windows,"windows"),(journal,"orders")]:
        frame.to_csv(DATA/f"us_band_borrow_{name}.csv.gz",index=False,compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    run()
