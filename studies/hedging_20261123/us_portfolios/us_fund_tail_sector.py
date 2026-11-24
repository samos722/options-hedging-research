"""Test SPY and IGV against the same fixed industry/matched stock accounts."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from us_risk.us_structural_data import sector_books
from us_portfolios.us_fund_tail_study import book, save, read
from us_risk.us_renewal import summary_row

GROUP = ["portfolio", "size_rule", "names"]
KEY = ["start", *GROUP, "method"]


def run():
    rows, cov = [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("offline research sources required"),
    ):
        for meta, z, lots in sector_books():
            if meta["funds"] != "SPY_IGV":
                continue
            cov.append(meta)
            if z is None:
                continue
            for fund in ("SPY", "IGV"):
                w, _ = book(z, lots, fund=fund)
                rows.append(
                    w.replace({"method": {"band02_spy": "track"}}).assign(
                        fund=fund, **meta
                    )
                )
    save("sector_windows", pd.concat(rows, ignore_index=True))
    save("sector_coverage", pd.DataFrame(cov))


def summarize():
    w, c = read("sector_windows"), read("sector_coverage")
    a, b = [w[w.fund.eq(f)].set_index(KEY).sort_index() for f in ("IGV", "SPY")]
    pd.testing.assert_index_equal(a.index, b.index)
    for field in ("stock_gain_bp", "daily_pnl_bp", "both_ask_shift_bp"):
        np.testing.assert_allclose(a[field], b[field], rtol=0, atol=1e-7)
    for method in ("daily", "band02"):
        np.testing.assert_allclose(
            a.xs(method, level="method").alt_pnl_bp,
            b.xs(method, level="method").alt_pnl_bp,
        )
    rows = []
    for key, g in w.groupby([*GROUP, "fund", "method"]):
        conditions = dict(zip([*GROUP, "fund", "method"], key))
        ref = w[
            (w.portfolio == key[0])
            & (w.size_rule == key[1])
            & (w.names == key[2])
            & (w.fund == key[3])
            & w.method.eq("band02")
        ]
        base = ref.set_index("start").loc[g.start]
        assert len(g) < 20
        ref_loss = -base.alt_pnl_bp
        alt_loss = -g.set_index("start").alt_pnl_bp
        rows.append(
            conditions
            | dict(
                planned=len(
                    c[
                        (c.portfolio == key[0])
                        & (c.size_rule == key[1])
                        & (c.names == key[2])
                    ]
                ),
                **summary_row(g),
                fund_fills=g.etf_tickets.sum(),
                proposal_days=g.proposal_days.sum(),
                admitted_days=g.accepted_days.sum(),
                fund_net_bp=g.incremental_net_bp.mean(),
                es_mid_vs_stocks_bp=alt_loss.max() - ref_loss.max(),
                worst_date=alt_loss.idxmax(),
                stock_worst_date=ref_loss.idxmax(),
            )
        )
    save("sector_summary", pd.DataFrame(rows))


if __name__ == "__main__":
    from argparse import ArgumentParser

    p = ArgumentParser()
    p.add_argument("action", choices=["replay", "summarize"])
    a = p.parse_args()
    if a.action == "replay":
        run()
    summarize()
