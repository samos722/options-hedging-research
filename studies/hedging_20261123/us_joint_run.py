"""Pair US fixed-book daily, alternate-day and stock/ETF hedge accounts on the same tape."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from us_joint_hedge import BP, Market, choose, commission, full_order

HERE = Path(__file__).resolve().parent
COST = ["equity_spread", "commission", "slippage", "funding", "option_spread"]
METHODS = {"daily": 0, "alternate": 0, "joint": 0, "stocks": 0,
           "joint_plus5": 5, "joint_plus10": 10, "joint_plus25": 25}


class Account:
    def __init__(self, m):
        lots = m.contracts[0]
        self.held = np.zeros(len(m.assets))
        self.held[:m.n] = np.floor(100*lots*m.signals["prior"][0]+.5)
        self.cash = 100*(lots@m.option_bid[0]) - self.held@m.mid[0] - 1.65*lots.sum()
        self.receivable = 0.
        self.payments = defaultdict(float)
        self.cost = dict.fromkeys(COST, 0.)
        self.cost.update(option_spread=100*(lots@(m.option_mid[0]-m.option_bid[0])),
                         commission=.65*lots.sum(), slippage=lots.sum())
        if m.opening is not None:
            self.cash = float(m.opening.cash)
            self.held = np.array(m.opening.shares, dtype=float, copy=True)
            for day, amount in m.opening.payments:
                self.payments[pd.Timestamp(day)] += amount
                self.receivable += amount
        self.origin = 0.
        if m.existing_mark:
            self.origin = self.cash + self.receivable + self.held@m.mid[0] - 100*(lots@m.option_mid[0])
            self.cost = dict.fromkeys(COST,0.)
        if hasattr(m, "fill_impact"):
            self.cost["impact"] = 0.
        self.gross = 0.
        self.stock_gain = self.fund_gain = 0.
        self.tickets = self.etf_tickets = self.etf_days = self.infeasible = self.decisions = 0
        self.rejected = 0
        self.debt = []
        self.pnl = -sum(self.cost.values())

    def record(self, m, k, order):
        # Interest and already-earned payments accrue on calendar days including holidays.
        for date in pd.date_range(m.dates[k-1]+pd.Timedelta(days=1), m.dates[k]):
            financing_base = max(0., -self.cash)
            self.debt.append(financing_base)
            interest = financing_base*m.costs.annual_funding/365
            self.cash -= interest
            self.cost["funding"] += interest
            if date == m.dates[k]:
                for j, pay, rate in m.events.get(date, []):
                    div = self.held[j]*rate
                    self.receivable += div
                    self.payments[pay] += div
                    self.gross += div
                    if j < m.n:
                        self.stock_gain += div
                    else:
                        self.fund_gain += div
            payment = self.payments.pop(date, 0.)
            self.receivable -= payment
            self.cash += payment

        move = m.mid[k]-m.mid[k-1]/m.splits[k]
        self.stock_gain += self.held[:m.n] @ move[:m.n]
        self.fund_gain += self.held[m.n:] @ move[m.n:]
        self.gross += self.held@move + 100*(m.contracts[k-1]@m.option_mid[k-1] - m.contracts[k]@m.option_mid[k])
        self.rejected += np.count_nonzero(order[~m.tradeable[k]])
        order = np.where(m.tradeable[k], order, 0.)
        self.tickets += np.count_nonzero(order)
        self.etf_tickets += np.count_nonzero(order[m.n:])
        self.etf_days += bool(np.any(order[m.n:]))
        spread = np.abs(order)@((m.ask[k]-m.bid[k])/2)
        slip = np.abs(order)@m.mid[k]*m.costs.slippage_rate
        com = commission(order, m.costs)
        self.cost["equity_spread"] += spread
        self.cost["slippage"] += slip
        self.cost["commission"] += com
        impact = m.fill_impact(k, order) if "impact" in self.cost and hasattr(m, "fill_impact") else 0.
        if impact:
            self.cost["impact"] += impact
        self.cash -= order@m.mid[k] + spread + slip + com + impact
        self.held += order
        assert (self.held >= 0).all() and np.equal(self.held, np.rint(self.held)).all()
        option_value = -100*(m.contracts[k]@m.option_mid[k])
        if k == len(m.dates)-1 and not m.existing_mark:
            count = m.contracts[k].sum()
            self.cash -= 100*(m.contracts[k]@m.option_ask[k]) + 1.65*count
            self.cost["commission"] += .65*count
            self.cost["slippage"] += count
            self.cost["option_spread"] += 100*(m.contracts[k]@(m.option_ask[k]-m.option_mid[k]))
            option_value = 0.
        self.pnl = self.cash + self.receivable + self.held@m.mid[k] + option_value - self.origin
        np.testing.assert_allclose(self.pnl, self.gross - sum(self.cost.values()), rtol=1e-9, atol=1e-7)


def match_daily_inventory(book, benchmark, daily_order, limit):
    """Closest executable order to the independent daily account's reachable inventory."""
    return np.clip(benchmark.held + daily_order - book.held, -limit, limit)


def replay(m, clock, debug=False, fallback=False, additional=None, method_budgets=None, rejoin_methods=(),
           session_rules=None):
    if not (m.has_history or fallback):
        raise ValueError("incomplete risk history requires the registered daily fallback")
    budgets = METHODS if method_budgets is None else method_budgets
    books = {key: Account(m) for key in budgets}
    traces, journals = [], []
    for k in range(1, len(m.dates)):
        for book in books.values():
            book.held *= m.splits[k]
        info = m.context(k, clock)
        benchmark = books["daily"]
        daily_order = full_order(benchmark, info)
        terminal = k == len(m.dates)-1
        scene = None if terminal or fallback else m.scenario(k, info)
        budget = None if scene is None else scene.score(daily_order[None, :], benchmark)[0][0]
        # Compute all orders from the states preceding today's close. Only then recognize fills.
        orders, records = {}, {}
        for method, book in books.items():
            log = dict(stock="full", overlay="close", infeasible=False, forecast_excess_usd=0.)
            if not terminal and session_rules is not None and method in session_rules:
                order, log = session_rules[method](m, k, book, info, scene, budget, benchmark, daily_order)
                book.infeasible += int(log["infeasible"])
                book.decisions += int(log.get("risk_checked", False))
            elif terminal or method == "daily" or (fallback and method != "alternate") or (method == "alternate" and k%2 == 0):
                order = full_order(book, info)
            elif additional is not None and method in additional:
                if not info[-1]:
                    order = full_order(book, info)
                else:
                    order, log = additional[method](m, book, info, scene, budget, benchmark, daily_order)
                    book.infeasible += log["infeasible"]
                    book.decisions += 1
            elif method == "alternate":
                order = np.zeros_like(book.held)
                log["stock"] = "hold"
            else:
                allowance = m.net_notional * budgets[method] / BP
                order, log = choose(m, book, info, scene, budget+allowance, method != "stocks")
                book.infeasible += log["infeasible"]
                book.decisions += 1
            if method in rejoin_methods and (terminal or fallback or not info[-1]):
                order = match_daily_inventory(book, benchmark, daily_order, info[2])
            orders[method] = order
            if debug:
                traces.append((k, method, order.copy()))
            records[method] = dict(k=k, date=m.dates[k].date().isoformat(), method=method,
                                 stock_tickets=np.count_nonzero(order[:m.n]),
                                 etf_tickets=np.count_nonzero(order[m.n:]), **log)
        for method, book in books.items():
            book.record(m, k, orders[method])
            r = records[method]
            r.update(wealth_bp=book.pnl*BP/m.net_notional, cash_pct=book.cash*100/m.net_notional,
                     receivable_pct=book.receivable*100/m.net_notional)
            journals.append(r)
    b = books["daily"]
    mult = BP/m.net_notional
    out = []
    for method, book in books.items():
        costs = {key+"_bp":value*mult for key,value in book.cost.items()}
        saved = {key+"_saved_bp": (b.cost[key]-book.cost[key])*mult for key in b.cost}
        net = (book.pnl - b.pnl)*mult
        gross = (book.gross - b.gross)*mult
        stock_gain = (book.stock_gain-b.stock_gain)*mult
        fund_gain = (book.fund_gain-b.fund_gain)*mult
        np.testing.assert_allclose([net, stock_gain+fund_gain], [gross+sum(saved.values()), gross], atol=5e-8)
        out.append(dict(method=method, allowance_bp=budgets[method], nominal_usd=m.net_notional,
                        daily_pnl_bp=b.pnl*mult, alt_pnl_bp=book.pnl*mult, net_gain_bp=net,
                        gross_holding_gain_bp=gross, stock_gain_bp=stock_gain, etf_gain_bp=fund_gain, cost_saved_bp=sum(saved.values()), **saved, **costs,
                        daily_tickets=b.tickets, tickets=book.tickets, daily_rejected=b.rejected, rejected=book.rejected, etf_tickets=book.etf_tickets,
                        etf_days=book.etf_days, infeasible=book.infeasible, decisions=book.decisions,
                        daily_avg_debt_pct=100*np.mean(b.debt)/m.net_notional,
                        alt_avg_debt_pct=100*np.mean(book.debt)/m.net_notional,
                        daily_peak_debt_pct=100*np.max(b.debt)/m.net_notional,
                        alt_peak_debt_pct=100*np.max(book.debt)/m.net_notional,
                        end_remaining_shares=int(np.abs(book.held-b.held).sum())))
    return pd.DataFrame(out), pd.DataFrame(journals), traces


def summarize(windows):
    rows = []
    primary = windows[~windows.fallback]
    samples = {"heldout": primary[~primary.development], "june_dev": primary[primary.development],
               "heldout_normal_closes": primary[~primary.development & primary.normal_closes],
               "heldout_with_fallback": windows[~windows.development]}
    for sample, frame in samples.items():
        for key, g in frame.groupby(["names", "clock", "method"]):
            daily, alt = -g.daily_pnl_bp, -g.alt_pnl_bp
            assert len(g)*.05 < 1
            row = dict(sample=sample, names=key[0], clock=key[1], method=key[2], windows=len(g),
                       positive_windows=(g.net_gain_bp>1e-8).sum(), mean_net_gain_bp=g.net_gain_bp.mean(),
                       mean_gross_gain_bp=g.gross_holding_gain_bp.mean(), mean_cost_saved_bp=g.cost_saved_bp.mean(),
                       mean_stock_gain_bp=g.stock_gain_bp.mean(), mean_etf_gain_bp=g.etf_gain_bp.mean(),
                       tracking_rms_bp=np.sqrt(np.mean(g.gross_holding_gain_bp**2)),
                       daily_worst_loss_bp=daily.max(), alt_worst_loss_bp=alt.max(),
                       worst_loss_change_bp=alt.max()-daily.max(), worst_relative_gain_bp=g.net_gain_bp.min(),
                       worst_alt_start=g.loc[alt.idxmax(), "start"],
                       daily_mean_pnl_bp=g.daily_pnl_bp.mean(), alt_mean_pnl_bp=g.alt_pnl_bp.mean(),
                       infeasible_share=g.infeasible.sum()/g.decisions.sum() if g.decisions.sum() else np.nan)
            for col in [c+"_saved_bp" for c in COST] + ["daily_tickets", "tickets", "etf_tickets", "etf_days",
                        "daily_avg_debt_pct", "alt_avg_debt_pct", "daily_peak_debt_pct", "alt_peak_debt_pct", "rejected", "daily_rejected"]:
                row[col] = g[col].mean()
            if sample == "heldout_with_fallback":
                missing = 11-len(g)
                row["registered_windows"] = 11
                row["missing_windows"] = missing
                # Hypothetical unknown-window mean at which the eleven-window net gain is zero.
                row["missing_mean_break_even_bp"] = -g.net_gain_bp.sum()/missing if missing else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    from us_portfolios.us_joint_data import load, starts
    start_dates = starts() if callable(starts) else starts
    windows, journal, coverage = [], [], []
    for start in start_dates:
        for n in (50, 100):
            data = load(start, n)
            base = dict(start=str(start)[:10], names=n)
            base["development"] = base["start"][:7] == "2024-06"
            meta = dict(**base, status=data.status, history_complete=data.history_complete,
                        preclose_ready=data.preclose_ready, etf_preclose_ready=getattr(data, "etf_preclose_ready", False))
            coverage.append(meta)
            fallback = data.status == "history_incomplete" and data.market_status == "complete"
            if data.status != "complete" and not fallback:
                continue
            m = Market(data)
            if fallback:
                assert not m.has_history
            meta.update(normal_closes=m.regular[1:].all(),
                        preclose_used=int(np.asarray(data.preclose_used)[1:].sum()),
                        stock_days=(len(m.dates)-1)*n)
            for clock in ["prior", "preclose"]:
                if clock == "preclose" and not (data.preclose_ready and data.etf_preclose_ready):
                    continue
                w, j, _ = replay(m, clock, fallback=fallback)
                if fallback:
                    np.testing.assert_allclose(w.loc[~w.method.eq("alternate"), "net_gain_bp"], 0., atol=1e-9)
                extra = dict(**base, clock=clock, fallback=fallback, normal_closes=meta["normal_closes"])
                windows.append(w.assign(**extra))
                journal.append(j.assign(**extra))
    pd.DataFrame(coverage).to_csv(HERE/"us_joint_coverage.csv", index=False)
    if not windows:
        raise RuntimeError("No intact books with the required inputs")
    w = pd.concat(windows, ignore_index=True)
    assert not w.duplicated(["start", "names", "clock", "method"]).any()
    w.to_csv(HERE/"us_joint_windows.csv", index=False)
    pd.concat(journal, ignore_index=True).to_csv(HERE/"us_joint_journal.csv.gz", index=False,
                                                compression={"method":"gzip", "mtime":0})
    summary = summarize(w)
    summary.to_csv(HERE/"us_joint_summary.csv", index=False)
    print(summary.query("sample=='heldout' and method=='joint'")[["names", "clock", "windows",
          "mean_net_gain_bp", "mean_cost_saved_bp", "worst_loss_change_bp", "etf_tickets"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
