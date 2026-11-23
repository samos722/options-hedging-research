"""Physical 100-share A-share hedge orders and minimum ticket charges on verified raw-price paths."""
from dataclasses import replace

import numpy as np
import pandas as pd

from china_transfer import CUTOFF, METHODS, summary
from conditional_tail_policy import RATE,replay,scenarios
from size_execution import CAPITALS,matched_groups,prepared_books
from split_policy import HERE


class LotExecution:
    def __init__(self,path,capital,*, stock_commission=.0001):
        self.units=100*path.raw_prices[0]/capital
        self.floor=5./capital
        fund_count=len(self.units)-len(path.members)
        self.rate=np.r_[np.full(len(path.members),stock_commission),np.full(fund_count,.00005)]
        chi=np.array([ticker.startswith(("300","301","302")) for ticker in path.members]+[False]*fund_count)
        self.ticket_lots=np.array([np.where(chi & (day>=pd.Timestamp("2020-08-24")),3000,10000)
                                   for day in path.dates])

    def initial(self,units):
        return np.floor(units/self.units+.5)*self.units

    def round_order(self,q,held,cap):
        proposed=np.sign(q)*np.floor(abs(q)/self.units+.5)
        limit=np.floor(cap/self.units)
        inventory=np.rint(held/self.units)
        result=np.clip(proposed,-np.minimum(inventory,limit),limit)*self.units
        return result

    def tickets(self,q,k):
        lots=np.rint(np.abs(q)/self.units).astype(int)
        return int(np.ceil(lots/self.ticket_lots[k]).sum())

    def extra(self,q,prices,k):
        # Full-size tickets only need a supplement if their proportional fee is below CNY 5.
        lots=np.rint(abs(q)/self.units).astype(int)
        cap=self.ticket_lots[k]
        full,last=np.divmod(lots,cap)
        perlot=prices*self.units*self.rate
        add=full@np.maximum(self.floor-perlot*cap,0.).T
        for j,rem in enumerate(last):
            use=rem>0
            add[j]+=np.maximum(self.floor-perlot[:,use]*rem[use],0.).sum(axis=1)
        return add

    def per_asset_supplement(self,order,price,k):
        lots=np.rint(abs(order)/self.units).astype(int)
        full,last=np.divmod(lots,self.ticket_lots[k])
        fee_per_lot=price*self.units*self.rate
        return (full*np.maximum(self.floor-fee_per_lot*self.ticket_lots[k],0.)+
                (last>0)*np.maximum(self.floor-fee_per_lot*last,0.))


def main(with_dividends=False,pair=False,historical=False,synchronized=False,universe_year=None):
    capital=CAPITALS["fixed_total"]
    rows,coverage=[],[]
    if with_dividends:
        from china_cash_distributions import CashDistributions
        distributions=CashDistributions.load(("2013-06-01","2015-12-31")) if historical else CashDistributions.load()
    inputs={}
    if historical or universe_year:
        from china_historical import inputs as historical_inputs
        inputs=historical_inputs(universe_year)
        inputs["synchronize_2015_halt"]=synchronized
    groups={("high","large"),("low","small")} if historical else {("high","large")}
    def target(adv,cap,day):
        return (g for g in matched_groups(adv,cap,day) if universe_year or g[:2] in groups)
    for phase in (0,10):
        if universe_year:
            calibration=pd.read_csv(HERE/f"china_transfer_phase{phase}_windows.csv.gz",usecols=["signal","terminal"])
            spans=calibration[calibration.signal.str.startswith(str(universe_year))].drop_duplicates().set_index("signal")
            if spans.empty:
                continue
            assert spans.index.is_unique
            inputs["fixed_signals"]=sorted(spans.index)
        for e,cov,path in prepared_books(phase=phase,cash_inputs=True,group_builder=target,**inputs):
            if not historical and e["signal"]<CUTOFF:
                continue
            meta=dict(signal=e["signal"],phase=phase,names=e["names"])
            if historical or universe_year:
                meta.update(adv_band=e["adv_band"],cap_band=e["cap_band"],eligible=e["eligible"])
            if path is None:
                coverage.append(meta|dict(status=e["status"]))
                continue
            raw=path.raw_prices
            if universe_year:
                assert path.dates[-1].strftime("%Y-%m-%d")==spans.loc[e["signal"],"terminal"]
            raw_ok=np.isfinite(raw).all() and (raw>0).all()
            gap=np.inf
            if raw_ok:
                gap=np.max(np.abs(raw[1:]/raw[:-1]-path.prices[1:]/path.prices[:-1]))
            clean=bool(path.no_equity_div[1:].all() and gap<=.0001)
            status="complete" if clean else "raw_or_corporate_action_unverified"
            if with_dividends:
                status,gap,meta_cash=distributions.reconcile(path)
                clean=status=="complete"
                meta.update(meta_cash)
            coverage.append(meta|dict(status=status,
                                      max_daily_return_gap=gap,stock_dividend_or_missing_cells=int((~path.no_equity_div[1:]).sum())))
            if not clean:
                continue
            path.prices=raw/raw[0]
            execution=LotExecution(path,capital)
            rate=np.where(path.dates>=pd.Timestamp("2023-08-28"),.0005,.001)
            n=e["names"]
            scene=[replace(s,sell_tax=np.r_[np.full(n,rate[k]),0.,0.],execution=execution,decision=k+1,
                    first_rate=RATE*path.calendar_days[k],second_rate=RATE*path.calendar_days[k+1])
                   for k,s in enumerate(scenarios(path))]
            methods=["paired_orders"] if pair else METHODS
            if historical or universe_year:
                methods=METHODS+["paired_orders"]
            for r in replay(cov,path,capital,methods,scenes=scene,sell_tax=rate,execution=execution):
                r.setdefault("stamp_tax_saved_bp",0.)
                rows.append(e|r|dict(phase=phase,terminal=path.dates[-1].date().isoformat()))
    cov=pd.DataFrame(coverage)
    prefix="china_transfer_lot_cash" if with_dividends else "china_transfer_lot"
    if pair:
        prefix+="_paired"
    if historical:
        prefix="china_2014_2015"
        if synchronized:
            prefix+="_synchronized"
    if universe_year:
        prefix=f"china_universe_{universe_year}"
    cov.to_csv(HERE/f"{prefix}_coverage.csv",index=False)
    w=pd.DataFrame(rows)
    if w.empty:
        if not universe_year or cov.status.eq("complete").any():
            raise ValueError("Unexpected absence of paired results")
        print("No complete books",universe_year,flush=True)
        return
    w.to_csv(HERE/f"{prefix}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    s=summary(w)
    s.to_csv(HERE/f"{prefix}_summary.csv",index=False)
    if not pair and not historical and not universe_year:
        matched_continuous(cov).to_csv(HERE/f"{prefix}_matched_continuous.csv",index=False)
    print(s[s.method.isin(["local_guard_etf","paired_orders"])][["phase","names","windows","gain_bp","saved_bp","es_change_bp","gain_lo","gain_hi","es_lo","es_hi"]].round(3).to_string(index=False))


def matched_continuous(coverage):
    keys = ["phase","names","signal"]
    samples = pd.concat([pd.read_csv(HERE/f"china_transfer_phase{p}_windows.csv.gz") for p in (0,10)])
    primary = samples.query("adv_band=='high' and cap_band=='large'")
    eligibility = coverage[keys+["status"]].rename(columns={"status":"physical_coverage"})
    matched = primary.merge(eligibility, on=keys, validate="many_to_one", how="left")
    assert matched.physical_coverage.notna().all()
    return pd.concat([summary(group).assign(physical_coverage=status)
                      for status,group in matched.groupby("physical_coverage")],ignore_index=True)


if __name__=="__main__":
    from argparse import ArgumentParser
    parser=ArgumentParser()
    parser.add_argument("--with-dividends",action="store_true")
    parser.add_argument("--paired",action="store_true")
    parser.add_argument("--historical",action="store_true")
    parser.add_argument("--synchronized",action="store_true")
    parser.add_argument("--universe-years",type=int,nargs="+",choices=range(2018,2026))
    args=parser.parse_args()
    if (args.paired or args.historical or args.universe_years) and not args.with_dividends:
        parser.error("This experiment requires the registered cash-dividend sample")
    if args.synchronized and not args.historical:
        parser.error("This additional risk history applies only to the April 2015 ETF halt")
    if args.universe_years and (args.paired or args.historical):
        parser.error("Full-universe dates and earlier historical dates are separate samples")
    if args.universe_years:
        for year in args.universe_years:
            main(with_dividends=True,universe_year=year)
    else:
        main(args.with_dividends,args.paired,args.historical,args.synchronized)
