"""Independent checks on the original US development window and a perturbed future tape."""
from copy import deepcopy

import numpy as np
import pandas as pd

from split_policy import HERE
from us_portfolios.us_joint_data import load
from us_joint_hedge import BP, Market, commission, full_order, top_mean
from us_joint_run import Account, replay


def june_reference():
    reference = pd.read_csv(HERE/"us_preclose_results.csv")
    for n in (50, 100):
        data = load("2024-06-03", n)
        assert data.status == "complete" and data.preclose_ready
        market = Market(data)
        for clock, signal in [("prior", "prior_close"), ("preclose", "verified_map")]:
            out, _, _ = replay(market, clock)
            for frequency, method in [(1, "daily"), (2, "alternate")]:
                row = out[out.method.eq(method)].iloc[0]
                old = reference[reference.names.eq(n) & reference.signal.eq(signal)
                                & reference.frequency.eq(frequency)].iloc[0]
                corrected = row.alt_pnl_bp + row.commission_bp + row.slippage_bp + row.funding_bp
                np.testing.assert_allclose([corrected, row.equity_spread_bp, row.tickets],
                                           [old.terminal_buyback_pnl_bp, old.stock_spread_bp, old.tickets],
                                           atol=1e-7)
    return Market(load("2024-06-03", 50))


def check_orders(m):
    for clock in ["prior", "preclose"]:
        _, _, original = replay(m, clock, debug=True)
        for k in (1, 4, 8, 10):
            changed = deepcopy(m)
            # Alter the order date's closing tape, all subsequently released
            # Greeks, future NBBOs, and subsequent closes, but keep today's preclose.
            for a in (changed.bid, changed.ask, changed.mid, changed.stock_close,
                      changed.option_bid, changed.option_ask, changed.option_mid, changed.iv):
                a[k:] *= 1.03
            changed.preclose[k+1:] *= 1.04
            changed.adv[k:] *= .9
            for sig in changed.signals.values():
                sig[k+1:] *= .97
            _, _, future = replay(changed, clock, debug=True)
            for (day, name, x), (day2, name2, y) in zip(original, future):
                assert day == day2 and name == name2
                if day <= k:
                    np.testing.assert_array_equal(x, y)


def check_scenarios(m):
    b = Account(m)
    for clock in ["prior", "preclose"]:
        info = m.context(3, clock)
        scene = m.scenario(3, info)
        orders, _ = m.menu(b.held, info, True)
        risk, avg = scene.score(orders, b)
        for i in range(len(orders)):
            pnl = []
            for s1, s2, opt in zip(scene.p1, scene.p2, scene.liability):
                order = orders[i]
                cash = b.cash - max(0., -b.cash)*scene.first_rate
                cash -= order@s1 + commission(order) + abs(order)@(s1*(scene.half+.0001))
                cash -= max(-cash, 0)*scene.second_rate
                pnl.append(cash + (b.held+order)@s2 + b.receivable-opt)
            np.testing.assert_allclose([avg[i], risk[i]], [np.mean(pnl), top_mean(-np.array(pnl))[0]],
                                       rtol=1e-10, atol=2e-8)
        daily = full_order(b, info)
        assert (orders == daily).all(axis=1).any()
    changed = deepcopy(m)
    changed.regular[3] = False
    for a, b in zip(changed.context(3, "preclose"), changed.context(3, "prior")):
        np.testing.assert_array_equal(a, b)


def checked_company_actions():
    from collections import defaultdict
    from us_portfolios.us_joint_data_close import close_quotes
    from us_portfolios.us_joint_reconciled import reconcile

    proof = close_quotes()
    for start, n in [("2024-02-01",100), ("2024-05-01",50), ("2024-10-01",100), ("2024-12-02",100)]:
        z, reasons = reconcile(start,n,proof)
        assert reasons
        m = Market(z)
        for clock in ["prior", "preclose"] if z.preclose_ready and z.etf_preclose_ready else ["prior"]:
            row = replay(m,clock,fallback=not z.history_complete)[0].query("method=='daily'").iloc[0]
            holdings = np.floor(100*z.delta.iloc[0].to_numpy()+.5)
            cash = 100*z.option_bid.iloc[0].sum() - holdings@m.mid[0,:n] - 1.65*n
            unpaid = defaultdict(float)
            tickets = rejects = 0
            for k in range(1,len(m.dates)):
                date = m.dates[k]
                ratios = m.contracts[k]/m.contracts[k-1]
                holdings *= ratios
                # Turn each dated cash entitlement into an asset, released on the actual pay date.
                for e in z.distributions[z.distributions.ex_date.eq(date)].itertuples():
                    if e.asset in z.names:
                        unpaid[e.pay_date] += e.amount*holdings[z.names.index(e.asset)]
                for day in pd.date_range(m.dates[k-1]+pd.Timedelta(days=1),date):
                    cash -= max(-cash,0)*.05/365
                    cash += unpaid.pop(day,0.)
                signal = z.signal_preclose if clock=="preclose" and m.regular[k] else z.signal_lag
                target = np.floor(100*m.contracts[k]*signal.iloc[k].to_numpy()+.5)
                capacity = m.context(k,clock)[2][:n]
                orders = np.clip(target-holdings,-capacity,capacity)
                rejects += np.count_nonzero(orders[~m.tradeable[k,:n]])
                orders[~m.tradeable[k,:n]] = 0.
                execution = np.where(orders>0,m.ask[k,:n],m.bid[k,:n])
                tickets += np.count_nonzero(orders)
                cash -= orders@execution + abs(orders)@m.mid[k,:n]*.0001 + commission(orders)
                holdings += orders
            cash -= 100*(m.contracts[-1]@z.option_ask.iloc[-1].to_numpy()) + 1.65*m.contracts[-1].sum()
            value = cash + sum(unpaid.values()) + holdings@m.mid[-1,:n]
            np.testing.assert_allclose([value*BP/m.net_notional,tickets,rejects],
                                       [row.alt_pnl_bp,row.tickets,row.rejected], atol=1e-7)
if __name__ == "__main__":
    m = june_reference()
    check_orders(m)
    check_scenarios(m)
    checked_company_actions()
    print("Matched eight reference ledgers and checked pre-submission invariance, half-days and scalar scenario cash flows.")
