"""Reoptimize the frozen SPY overlay under the zero-minimum commission schedule."""

from argparse import ArgumentParser
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import pandas as pd
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_joint_hedge import DEFAULT_COSTS
from us_portfolios.us_persistent_etf import book, save
from us_portfolios.us_persistent_summary import read
from us_risk.us_renewal import source, summary_row
from us_risk.us_renewal_summary import compare

LATE = (2019, 2021, 2023, 2025)


def reprice(year):
    chunks = []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("offline signed data only"),
    ):
        for meta, z, qty in source(year):
            if meta["status"] != "complete":
                continue
            w = book(
                z,
                qty,
                costs=replace(DEFAULT_COSTS, minimum=0),
                stock_rules={"band02": 0.02},
            )
            chunks.append(
                w.assign(start=str(meta["start"]), names=meta["names"], year=year)
            )
    save(f"zero_{year}", pd.concat(chunks))


def summarize():
    original = pd.concat([read(f"{y}_windows") for y in LATE])
    new = pd.concat([read(f"zero_{y}") for y in LATE])
    cal = pd.concat([read(f"{y}_coverage") for y in LATE]).rename(
        columns={"start": "signal"}
    )
    known = pd.read_csv(DATA / "us_renewal_late_fee_windows.csv").rename(
        columns={"signal": "start"}
    )
    caps, rows, pairs = [], [], []
    for floor, w in [(0.0, new), (0.35, original)]:
        m = "band02_spy"
        ix = ["year", "names", "start"]
        base = w[w.method.eq("band02")].set_index(ix).sort_index()
        old = known[known.floor.eq(floor)].set_index(ix).sort_index()
        pd.testing.assert_index_equal(base.index, old.index)
        np.testing.assert_allclose(base.alt_pnl_bp, -old.alt_loss_bp, rtol=0, atol=2e-7)
        np.testing.assert_allclose(
            base.daily_pnl_bp, -old.daily_loss_bp, rtol=0, atol=2e-7
        )
        for n, group in w[w.method.eq(m)].groupby("names"):
            rows.append(
                dict(
                    floor=floor,
                    names=n,
                    **summary_row(group),
                    etf_tickets=group.etf_tickets.mean(),
                    fund_gross_bp=group.etf_gain_bp.mean(),
                    fund_trade_bp=group.fund_trading_cost_bp.mean(),
                    fund_carry_bp=group.incremental_funding_bp.mean(),
                    fund_net_bp=group.incremental_net_bp.mean(),
                )
            )
        pairs.extend(
            compare(w, m, b, quote).assign(floor=floor)
            for b in ("daily", "band02")
            for quote in ("mid", "ask")
        )
    paired = pd.concat(pairs)
    for k in (3, 6):
        caps.append(
            simultaneous(
                paired,
                cal,
                k,
                ["names", "floor", "reference", "quote"],
                require_joint_coverage=True,
                strata_column="year",
            )
        )
    save("fee_summary", pd.DataFrame(rows))
    save("fee_bounds", pd.concat(caps))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["reprice", "summarize"])
    parser.add_argument("year", type=int, nargs="?", choices=LATE)
    args = parser.parse_args()
    if args.action == "reprice":
        if args.year is None:
            parser.error("reprice requires a year")
        reprice(args.year)
    else:
        summarize()
