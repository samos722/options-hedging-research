"""Replay mirrored and symmetric stock hedge bands on fixed, source-verified US books."""

from argparse import ArgumentParser
from functools import partial
from unittest.mock import patch

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_fixed_book import endpoint_valuations
from us_bands.us_guard_study import risks
from us_joint_hedge import BP
from us_joint_run import replay
from us_portfolios.us_persistent_etf import rule
from us_risk.us_renewal import YEARS, source
from us_tail_fee import StockExecutionMarket

WIDTHS = {
    "band02": (0.02, 0.02),
    "band03": (0.03, 0.03),
    "buy04": (0.04, 0.02),
    "sell04": (0.02, 0.04),
}
METHODS = ("daily", *WIDTHS)
ALL_YEARS = (*YEARS, 2017, 2018)


def rules():
    return {
        name: partial(
            rule, width=buy, sell_width=sell, fund=False, history=None, fund_index=None
        )
        for name, (buy, sell) in WIDTHS.items()
    }


def save(tag, frame):
    frame.to_csv(DATA / f"us_paired_tv_{tag}.csv", index=False, float_format="%.13g")
    return frame


def read(tag):
    return pd.read_csv(DATA / f"us_paired_tv_{tag}.csv")


def market_source(year):
    if year == 2017:
        from us_portfolios.us_persistent_source_2017 import stream

        for _, _, z, lots, meta in stream(supplemental=True):
            yield meta, z, lots
    elif year == 2018:
        from us_risk.us_renewal_2018_source import planned, source_book

        for start in planned():
            for n in (50, 100):
                z, _, lots, meta = source_book(start, n)
                yield meta, z, lots
    else:
        yield from source(year)


def book(z, qty):
    z.block_unknown_capacity = True
    m = StockExecutionMarket(z, qty)
    w, j, trace = replay(
        m,
        "preclose",
        debug=True,
        fallback=True,
        method_budgets=dict.fromkeys(METHODS, 0),
        session_rules=rules(),
    )
    w = w.merge(risks(m, j, trace), on="method", validate="one_to_one").set_index(
        "method"
    )
    shift = (
        endpoint_valuations(m, w.reset_index())
        .query("convention=='both_ask'")
        .common_shift_bp
    )
    assert shift.nunique() == 1 and not w.etf_tickets.any()
    w["both_ask_shift_bp"] = shift.iloc[0]
    spy = z.etf_returns.SPY.iloc[1:].to_numpy()
    assert len(spy) == 10 and np.isfinite(spy).all() and (spy > -1).all()
    w["spy_ten_day_pct"] = 100 * (np.prod(1 + spy) - 1)
    o = {(k, meth): v for k, meth, v in trace}
    h = j.set_index(["method", "k"]).wealth_bp
    for meth in METHODS:
        delta = np.zeros(m.n)
        signed, worst_up, worst_down = [0.0], [0.0], [0.0]
        for k in range(1, len(m.dates) - 1):
            delta *= m.splits[k, : m.n]
            delta += (o[k, meth][: m.n] - o[k, "daily"][: m.n]) * m.tradeable[k, : m.n]
            gap = (delta @ m.mid[k, : m.n]) * BP / m.net_notional
            previous_loss = h.loc["daily", k] - h.loc[meth, k]
            signed.append(gap)
            worst_up.append(previous_loss - 0.10 * gap)
            worst_down.append(previous_loss + 0.10 * gap)
        w.loc[meth, "mean_signed_gap_bp"] = np.mean(signed)
        w.loc[meth, "jump_up_relative_bp"] = max(worst_up)
        w.loc[meth, "jump_down_relative_bp"] = max(worst_down)
        np.testing.assert_allclose(
            max(max(worst_up), max(worst_down)),
            w.loc[meth, "common_relative"],
            rtol=0,
            atol=2e-7,
        )
    return w.reset_index()


def run(year):
    rows, scope = [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("use signed offline data only"),
    ):
        for meta, z, lots in market_source(year):
            key = dict(
                year=year,
                names=meta["names"],
                start=str(meta["start"]),
                terminal=str(meta["terminal"]),
            )
            scope.append(key | dict(status=meta["status"]))
            if meta["status"] == "complete":
                rows.append(book(z, lots).assign(**key))
    w, c = pd.concat(rows, ignore_index=True), pd.DataFrame(scope)
    assert (
        len(w) == len(METHODS) * c.status.eq("complete").sum()
        and not w.duplicated(["names", "start", "method"]).any()
    )
    save(f"{year}_coverage", c)
    save(f"{year}_windows", w)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("year", type=int, choices=ALL_YEARS)
    run(p.parse_args().year)
