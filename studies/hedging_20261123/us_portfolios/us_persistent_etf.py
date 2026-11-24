"""Replay two fixed stock paths with and without persistent SPY inventory."""

from argparse import ArgumentParser
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from portfolio_methods.persistent_etf import choose_inventory
from us_fixed_book import endpoint_valuations
from us_bands.us_guard_study import risks
from us_joint_hedge import BP, DEFAULT_COSTS, full_order, interest_rate
from us_joint_run import replay
from us_risk.us_renewal import YEARS, source
from us_tail_fee import StockExecutionMarket, fees

STOCKS = {"band02": 0.02, "buy04": 0.04}
METHODS = ("daily", *STOCKS, *(s + "_spy" for s in STOCKS))


def save(tag, frame):
    frame.to_csv(
        DATA / f"us_persistent_etf_{tag}.csv", index=False, float_format="%.13g"
    )
    return frame


def rule(
    m,
    k,
    book,
    info,
    scene,
    budget,
    ref,
    daily,
    *,
    width,
    fund,
    history,
    fund_index,
    sell_width=0.02,
):
    spot, target, limit, half, live = info
    n = m.n
    q = full_order(book, info)
    center = book.held[:n] / (100 * m.contracts[k])
    delta = m.signals["preclose" if live else "prior"][k]
    q[:n] *= (delta > center + width) | (delta < center - sell_width)
    log = dict(
        stock="band", overlay="close", infeasible=False, forecast_excess_usd=np.nan
    )
    if not fund:
        return q, log
    if not live or history is None or not np.isfinite(m.preclose[k, fund_index]):
        return q, log | {"overlay": "unavailable"}
    price = spot[fund_index]
    held, capacity = int(book.held[fund_index]), int(limit[fund_index])
    if capacity == 0:
        return q, log | {"overlay": "capacity"}
    low = max(0, held - capacity)
    cap = int(0.10 * m.net_notional / price)
    high = max(low, min(held + capacity, cap))
    # Use only orders known by decision time; never use the later close fill flag.
    d = (target - book.held[:n] - q[:n]) * spot[:n]
    new = choose_inventory(
        history[:, :n] @ d,
        history[:, n] * price,
        held,
        low,
        high,
        minimum=m.costs.minimum,
        per_lot=m.costs.per_share,
        linear=price * (half[fund_index] + m.costs.slippage_rate),
        impact=m.eta
        * m.sigma[k, fund_index]
        * price
        * np.sqrt(price / m.adv[k - 1, fund_index]),
        carry=price * interest_rate(m.calendar_days[k], m.costs.annual_funding),
    )
    q[fund_index] = new - held
    gross = np.abs(d).sum()
    return q, log | {
        "overlay": "sized",
        "gap_netting": 1 - abs(d.sum()) / gross if gross else 0.0,
    }


def audit_fund(m, orders, base, overlay, *, fund_index=None):
    # Rebuild the fund ledger from actual fills, distributions and the terminal mark.
    n = m.n
    j_fund = n if fund_index is None else fund_index
    others = [i for i in range(n, len(m.assets)) if i != j_fund]
    cash, trading, held, fills, nights = 0.0, 0.0, 0.0, 0, 0
    for k in range(1, len(m.dates)):
        stock, fund = orders[k, base.name], orders[k, overlay.name]
        np.testing.assert_array_equal(stock[:n], fund[:n])
        assert not stock[n:].any() and not fund[others].any()
        for j, _, amount in m.events.get(m.dates[k], []):
            if j == j_fund:
                cash += held * amount
        assert m.splits[k, j_fund] == 1
        fill = fund[j_fund] if m.tradeable[k, j_fund] else 0.0
        if fill:
            price = m.mid[k, j_fund]
            spread = (m.ask[k, j_fund] - m.bid[k, j_fund]) / (2 * price)
            trading += fees(
                np.array([fill]),
                np.array([price]),
                np.array([spread]),
                np.array([m.sigma[k, j_fund]]),
                np.array([m.adv[k - 1, j_fund]]),
                m.costs,
                m.eta,
            ).item()
            fills += 1
        held += fill
        cash -= fill * m.mid[k, j_fund]
        nights += int(held > 0 and k < len(m.dates) - 1)
    gross = (cash + held * m.mid[-1, j_fund]) * BP / m.net_notional
    extra = trading * BP / m.net_notional
    funding = overlay.funding_bp - base.funding_bp
    np.testing.assert_allclose(
        [gross, gross - extra - funding, fills, overlay.stock_gain_bp],
        [
            overlay.etf_gain_bp,
            overlay.alt_pnl_bp - base.alt_pnl_bp,
            overlay.etf_tickets,
            base.stock_gain_bp,
        ],
        rtol=0,
        atol=2e-7,
    )
    return dict(
        fund_nights=nights,
        terminal_fund_shares=held,
        fund_trading_cost_bp=extra,
        incremental_funding_bp=funding,
        incremental_net_bp=gross - extra - funding,
    )


def make_rules(m, fund_name, *, stock_rules=STOCKS, suffix="_etf"):
    if fund_name not in m.assets[m.n :]:
        raise ValueError("chosen hedge fund must appear as an ETF in positions.csv")
    fund_index = m.assets.index(fund_name)
    raw = m.history[:, [*range(m.n), fund_index]]
    assert len(raw) == 120
    history = raw - raw.mean(axis=0) if np.isfinite(raw).all() else None
    return {
        s + (suffix if fund else ""): partial(
            rule, width=width, fund=fund, history=history, fund_index=fund_index
        )
        for s, width in stock_rules.items()
        for fund in (False, True)
    }


def book(z, qty, *, costs=DEFAULT_COSTS, stock_rules=STOCKS):
    assert (
        z.funds[0] == "SPY" and z.history_returns.columns.tolist() == z.names + z.funds
    )
    assert z.history_returns.index.max() <= z.dates[0] < z.dates[1]
    z.block_unknown_capacity = True
    m = StockExecutionMarket(z, qty, costs=costs)
    rules = make_rules(m, "SPY", stock_rules=stock_rules, suffix="_spy")
    w, j, trace = replay(
        m,
        "preclose",
        debug=True,
        fallback=True,
        method_budgets={m: 0 for m in METHODS if m == "daily" or m in rules},
        session_rules=rules,
    )
    w = w.merge(risks(m, j, trace), on="method", validate="one_to_one").set_index(
        "method"
    )
    shift = (
        endpoint_valuations(m, w.reset_index())
        .query("convention == 'both_ask'")
        .common_shift_bp
    )
    assert shift.nunique() == 1
    w["both_ask_shift_bp"] = shift.iloc[0]
    orders = {(k, method): q for k, method, q in trace}
    for s in stock_rules:
        method = s + "_spy"
        metrics = audit_fund(m, orders, w.loc[s], w.loc[method])
        entries = j[j.method.eq(method)]
        metrics.update(
            missing_clock_history_days=entries.overlay.eq("unavailable").sum(),
            blocked_capacity_days=entries.overlay.eq("capacity").sum(),
            gross_to_net_offset=entries.get(
                "gap_netting", pd.Series(dtype=float)
            ).mean(),
        )
        for col, x in metrics.items():
            w.loc[method, col] = x
    return w.reset_index()


def run(year):
    rows, coverage = [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("offline signed data only"),
    ):
        for meta, z, qty in source(year):
            keys = dict(
                start=str(meta["start"]),
                terminal=str(meta["terminal"]),
                names=meta["names"],
                year=year,
            )
            coverage.append(keys | {"status": meta["status"]})
            if meta["status"] == "complete":
                rows.append(book(z, qty).assign(**keys))
    c, w = pd.DataFrame(coverage), pd.concat(rows, ignore_index=True)
    assert (
        not c.duplicated(["start", "names"]).any()
        and len(w) == len(METHODS) * c.status.eq("complete").sum()
    )
    save(f"{year}_coverage", c)
    save(f"{year}_windows", w)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("year", type=int, choices=YEARS)
    run(parser.parse_args().year)
