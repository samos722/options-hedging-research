"""Replay two fixed stock paths with and without persistent SPY inventory."""

from argparse import ArgumentParser
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from persistent_etf import choose_inventory
from us_fixed_book import endpoint_valuations
from us_guard_study import risks
from us_joint_hedge import BP, full_order, interest_rate
from us_joint_run import replay
from us_renewal import YEARS, source
from us_tail_fee import StockExecutionMarket, fees

STOCKS = {"band02": 0.02, "buy04": 0.04}
METHODS = ("daily", *STOCKS, *(s + "_spy" for s in STOCKS))


def save(tag, frame):
    frame.to_csv(
        DATA / f"us_persistent_etf_{tag}.csv", index=False, float_format="%.13g"
    )
    return frame


def rule(m, k, book, info, scene, budget, ref, daily, *, width, fund, history):
    spot, target, limit, half, live = info
    n = m.n
    q = full_order(book, info)
    center = book.held[:n] / (100 * m.contracts[k])
    delta = m.signals["preclose" if live else "prior"][k]
    q[:n] *= (delta > center + width) | (delta < center - 0.02)
    log = dict(
        stock="band", overlay="close", infeasible=False, forecast_excess_usd=np.nan
    )
    if not fund:
        return q, log
    if not live or history is None or not np.isfinite(m.preclose[k, n]):
        return q, log | {"overlay": "unavailable"}
    price = spot[n]
    held, capacity = int(book.held[n]), int(limit[n])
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
        linear=price * (half[n] + m.costs.slippage_rate),
        impact=m.eta * m.sigma[k, n] * price * np.sqrt(price / m.adv[k - 1, n]),
        carry=price * interest_rate(m.calendar_days[k], m.costs.annual_funding),
    )
    q[n] = new - held
    gross = np.abs(d).sum()
    return q, log | {
        "overlay": "sized",
        "gap_netting": 1 - abs(d.sum()) / gross if gross else 0.0,
    }


def audit_fund(m, orders, base, overlay):
    # Rebuild the fund ledger from actual fills, distributions and the terminal mark.
    n = m.n
    cash, trading, held, fills, nights = 0.0, 0.0, 0.0, 0, 0
    for k in range(1, len(m.dates)):
        stock, fund = orders[k, base.name], orders[k, overlay.name]
        np.testing.assert_array_equal(stock[:n], fund[:n])
        assert not stock[n:].any() and not fund[n + 1 :].any()
        for j, _, amount in m.events.get(m.dates[k], []):
            if j == n:
                cash += held * amount
        assert m.splits[k, n] == 1
        fill = fund[n] if m.tradeable[k, n] else 0.0
        if fill:
            price = m.mid[k, n]
            spread = (m.ask[k, n] - m.bid[k, n]) / (2 * price)
            trading += fees(
                np.array([fill]),
                np.array([price]),
                np.array([spread]),
                np.array([m.sigma[k, n]]),
                np.array([m.adv[k - 1, n]]),
                m.costs,
                m.eta,
            ).item()
            fills += 1
        held += fill
        cash -= fill * m.mid[k, n]
        nights += int(held > 0 and k < len(m.dates) - 1)
    gross = (cash + held * m.mid[-1, n]) * BP / m.net_notional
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


def book(z, qty):
    assert (
        z.funds[0] == "SPY" and z.history_returns.columns.tolist() == z.names + z.funds
    )
    assert z.history_returns.index.max() <= z.dates[0] < z.dates[1]
    z.block_unknown_capacity = True
    m = StockExecutionMarket(z, qty)
    raw = m.history[:, : m.n + 1]
    assert len(raw) == 120
    history = raw - raw.mean(axis=0) if np.isfinite(raw).all() else None
    rules = {
        s + ("_spy" if fund else ""): partial(
            rule, width=width, fund=fund, history=history
        )
        for s, width in STOCKS.items()
        for fund in (False, True)
    }
    w, j, trace = replay(
        m,
        "preclose",
        debug=True,
        fallback=True,
        method_budgets=dict.fromkeys(METHODS, 0),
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
    for s in STOCKS:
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
