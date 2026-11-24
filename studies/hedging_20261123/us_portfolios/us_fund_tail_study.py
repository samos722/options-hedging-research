"""Pair ten-session ETF admission accounts and independently settle one-night proposals."""

from argparse import ArgumentParser
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_fixed_book import endpoint_valuations
from us_portfolios.us_fund_tail import METHODS, TailPolicy
from us_portfolios.us_fund_tail_data import on_history
from us_bands.us_guard_study import risks
from us_joint_hedge import BP
from us_joint_run import Account, replay
from us_portfolios.us_persistent_etf import audit_fund
from us_risk.us_renewal import YEARS, source
from us_tail_fee import StockExecutionMarket


def save(tag, frame):
    frame.to_csv(DATA / f"us_fund_tail_{tag}.csv", index=False, float_format="%.13g")
    return frame


def read(tag):
    return pd.read_csv(DATA / f"us_fund_tail_{tag}.csv")


def one_night(m, journal, orders, j):
    native = Account(m)
    rows = []
    method = "band02_spy"
    notes = journal.set_index(["method", "k"])
    for k in range(1, len(m.dates)):
        native.held *= m.splits[k]
        q = orders[k, method]
        row = notes.loc[method, k]
        if row.overlay == "proposal":
            other = deepcopy(native)
            holding = deepcopy(native)
            low = int(row.reachable_floor)
            zero_order = q.copy()
            zero_order[j] = low - native.held[j]
            for branch, order in ((holding, q), (other, zero_order)):
                branch.record(m, k, order)
                branch.held *= m.splits[k + 1]
                exit_order = orders[k + 1, "band02"].copy()
                limit = m.context(k + 1, "preclose")[2][j]
                exit_order[j] = -min(branch.held[j], limit)
                branch.record(m, k + 1, exit_order)
            np.testing.assert_array_equal(holding.held[: m.n], other.held[: m.n])
            scale = BP / m.net_notional
            profit, gross = (
                (holding.pnl - other.pnl) * scale,
                (holding.fund_gain - other.fund_gain) * scale,
            )
            costs = (
                sum(holding.cost[key] - other.cost[key] for key in holding.cost) * scale
            )
            np.testing.assert_allclose(profit, gross - costs, rtol=0, atol=2e-7)
            base_loss = (
                notes.loc[("band02", k), "wealth_bp"]
                - notes.loc[("band02", k + 1), "wealth_bp"]
            )
            rows.append(
                dict(
                    session=m.dates[k].date().isoformat(),
                    next_session=m.dates[k + 1].date().isoformat(),
                    flat_pass=bool(row.pass_flat),
                    both_pass=bool(row.pass_both),
                    vix_observed=bool(row.vix_observed),
                    proposed_lots=row.proposal,
                    reachable_floor=low,
                    flat_es_bp=row.flat_es_usd * scale,
                    vix_es_bp=row.vix_es_usd * scale,
                    expected_cost_bp=row.extra_cost_usd * scale,
                    flat_tail_gross_bp=row.flat_tail_gross_usd * scale,
                    vix_tail_gross_bp=row.vix_tail_gross_usd * scale,
                    flat_reordering_bp=row.flat_reordering_usd * scale,
                    vix_reordering_bp=row.vix_reordering_usd * scale,
                    base_next_loss_bp=base_loss,
                    fund_next_net_bp=profit,
                    fund_next_gross_bp=gross,
                    fund_next_cost_bp=costs,
                    entry_filled=bool(m.tradeable[k, j]),
                    remaining_difference=holding.held[j] - other.held[j],
                )
            )
        native.record(m, k, q)
        np.testing.assert_allclose(
            native.pnl * BP / m.net_notional, row.wealth_bp, atol=1e-7, rtol=0
        )
    return pd.DataFrame(rows)


def book(z, qty, *, fund="SPY", iv_loading=1.0):
    assert fund in z.funds and z.history_returns.columns.tolist() == z.names + z.funds
    z.block_unknown_capacity = True
    m = StockExecutionMarket(z, qty)
    policy = TailPolicy(m, fund, on_history(z), iv_loading=iv_loading)
    w, j, trace = replay(
        m,
        "preclose",
        debug=True,
        fallback=True,
        method_budgets=dict.fromkeys(METHODS, 0),
        session_rules=policy.rules(),
    )
    w = w.merge(risks(m, j, trace), on="method", validate="one_to_one").set_index(
        "method"
    )
    mark = (
        endpoint_valuations(m, w.reset_index())
        .query("convention=='both_ask'")
        .common_shift_bp
    )
    assert mark.nunique() == 1
    w["both_ask_shift_bp"] = mark.iloc[0]
    orders = {(k, method): q for k, method, q in trace}
    for method in METHODS[2:]:
        metrics = audit_fund(
            m, orders, w.loc["band02"], w.loc[method], fund_index=policy.fund
        )
        notes = j[j.method.eq(method)]
        candidates = notes[notes.overlay.eq("proposal")]
        metrics.update(
            proposal_days=len(candidates),
            accepted_days=int(candidates.get("accepted", pd.Series(dtype=bool)).sum()),
            missing_input_days=int(
                notes.overlay.isin(["unavailable", "capacity"]).sum()
            ),
            vix_complete_days=int(
                candidates.get("vix_observed", pd.Series(dtype=bool)).sum()
            ),
        )
        for col, val in metrics.items():
            w.loc[method, col] = val
    o = one_night(m, j, orders, policy.fund)
    return w.reset_index(), o


def run(year):
    rows, opportunities, coverage = [], [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("offline source files required"),
    ):
        for meta, z, qty in source(year):
            keys = dict(
                year=year,
                names=meta["names"],
                start=str(meta["start"]),
                terminal=str(meta["terminal"]),
            )
            coverage.append(keys | {"status": meta["status"]})
            if meta["status"] == "complete":
                w, o = book(z, qty)
                rows.append(w.assign(**keys))
                if len(o):
                    opportunities.append(o.assign(**keys))
    c = pd.DataFrame(coverage)
    w = pd.concat(rows, ignore_index=True)
    assert len(w) == len(METHODS) * c.status.eq("complete").sum()
    save(f"{year}_coverage", c)
    save(f"{year}_windows", w)
    save(f"{year}_nights", pd.concat(opportunities, ignore_index=True))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("year", type=int, choices=YEARS)
    run(parser.parse_args().year)
