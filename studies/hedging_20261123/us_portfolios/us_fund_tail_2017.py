"""Score the four registered 2017 quarters under both signed stock-class conventions."""

from unittest.mock import patch
import numpy as np
import pandas as pd
from us_portfolios.us_fund_tail_study import book, read, save
from us_portfolios.us_fund_tail_loading import calibrated_book
from us_portfolios.us_persistent_source_2017 import stream


def run():
    rows, opportunities, coverage = [], [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("use signed offline receipts"),
    ):
        for extra in (False, True):
            scope = "linked_class" if extra else "strict"
            for start, n, z, lots, meta in stream(supplemental=extra):
                keys = dict(
                    scope=scope, start=start, terminal=meta["terminal"], names=n
                )
                coverage.append(
                    keys
                    | dict(
                        status=meta["status"],
                        missing_quotes=meta["missing_quotes"],
                        history_complete=meta["history_complete"],
                    )
                )
                if meta["status"] != "complete":
                    continue
                w, o = book(z, lots)
                fitted, _ = calibrated_book(z, lots)
                w = pd.concat(
                    [
                        w,
                        fitted.query("method=='gate_both'").assign(
                            method="gate_fitted"
                        ),
                    ]
                )
                rows.append(w.assign(**keys))
                if len(o):
                    opportunities.append(o.assign(**keys))
    w = pd.concat(rows, ignore_index=True)
    a, b = [
        w[w.scope.eq(s)].set_index(["start", "names", "method"]).sort_index()
        for s in ("strict", "linked_class")
    ]
    for field in (
        "net_gain_bp",
        "alt_pnl_bp",
        "cost_saved_bp",
        "rejected",
        "tickets",
        "etf_tickets",
    ):
        np.testing.assert_allclose(a[field], b.loc[a.index, field], atol=1e-8, rtol=0)
    save("2017_coverage", pd.DataFrame(coverage))
    save("2017_windows", w)
    save("2017_nights", pd.concat(opportunities, ignore_index=True))
    summarize()


def summarize():
    w = read("2017_windows")
    out = []
    for (scope, n, method), g in w.groupby(["scope", "names", "method"]):
        s0 = w[w.scope.eq(scope) & w.names.eq(n) & w.method.eq("band02")].set_index(
            "start"
        )
        gain = g.alt_pnl_bp.to_numpy() - s0.loc[g.start, "alt_pnl_bp"].to_numpy()
        out.append(
            dict(
                scope=scope,
                names=n,
                method=method,
                planned=4,
                windows=len(g),
                gain_vs_daily_bp=g.net_gain_bp.mean(),
                cost_saved_bp=g.cost_saved_bp.mean(),
                gain_vs_stocks_bp=gain.mean(),
                fund_fills=g.etf_tickets.sum(),
                admissions=g.accepted_days.sum(),
                worst_alt_loss_bp=-g.alt_pnl_bp.min(),
                worst_daily_loss_bp=-g.daily_pnl_bp.min(),
                worst_alt_start=g.loc[g.alt_pnl_bp.idxmin(), "start"],
                positive_vs_daily=(g.net_gain_bp > 1e-8).sum(),
            )
        )
    save("2017_summary", pd.DataFrame(out))


if __name__ == "__main__":
    from argparse import ArgumentParser

    p = ArgumentParser()
    p.add_argument("action", choices=["replay", "summarize"])
    if p.parse_args().action == "replay":
        run()
    else:
        summarize()
