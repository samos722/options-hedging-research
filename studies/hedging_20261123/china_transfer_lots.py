"""Physical 100-share A-share hedge orders and minimum ticket charges on verified raw-price paths."""
from dataclasses import replace

import numpy as np
import pandas as pd

from china_transfer import CUTOFF, METHODS, summary
from conditional_tail_policy import RATE,replay,scenarios
from size_execution import CAPITALS,matched_groups,prepared_books
from split_policy import HERE


class LotExecution:
    def __init__(self,path,capital):
        self.units=100*path.raw_prices[0]/capital
        self.floor=5./capital
        self.rate=np.r_[np.full(len(path.members),.0001),.00005,.00005]
        chi=np.array([ticker.startswith(("300","302")) for ticker in path.members]+[False,False])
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


def main(with_dividends=False):
    capital=CAPITALS["fixed_total"]
    rows,coverage=[],[]
    if with_dividends:
        from china_cash_distributions import CashDistributions
        distributions=CashDistributions.load()
    def target(adv,cap,day):
        return (g for g in matched_groups(adv,cap,day) if g[:2]==("high","large"))
    for phase in (0,10):
        for e,cov,path in prepared_books(phase=phase,cash_inputs=True,group_builder=target):
            if e["signal"]<CUTOFF:
                continue
            meta=dict(signal=e["signal"],phase=phase,names=e["names"])
            if path is None:
                coverage.append(meta|dict(status=e["status"]))
                continue
            raw=path.raw_prices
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
            for r in replay(cov,path,capital,METHODS,scenes=scene,sell_tax=rate,execution=execution):
                r.setdefault("stamp_tax_saved_bp",0.)
                rows.append(e|r|dict(phase=phase,terminal=path.dates[-1].date().isoformat()))
    cov=pd.DataFrame(coverage)
    prefix="china_transfer_lot_cash" if with_dividends else "china_transfer_lot"
    cov.to_csv(HERE/f"{prefix}_coverage.csv",index=False)
    w=pd.DataFrame(rows)
    w.to_csv(HERE/f"{prefix}_windows.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    s=summary(w)
    s.to_csv(HERE/f"{prefix}_summary.csv",index=False)
    matched_continuous(cov).to_csv(HERE/f"{prefix}_matched_continuous.csv",index=False)
    print(s.query("method=='local_guard_etf'")[["phase","names","windows","gain_bp","saved_bp","es_change_bp","gain_lo","gain_hi","es_lo","es_hi"]].round(3).to_string(index=False))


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
    main(parser.parse_args().with_dividends)
