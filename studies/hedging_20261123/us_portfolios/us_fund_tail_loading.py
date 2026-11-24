"""Frozen pre-2014 IV elasticity and its incremental admissions on identical ETF proposals."""

from argparse import ArgumentParser
from functools import lru_cache
from unittest.mock import patch

import numpy as np
import pandas as pd
from delta_bands import DATA
from us_portfolios.us_fund_tail_study import book, read, save
from us_risk.us_renewal import source, summary_row

TEST_YEARS = (2014, 2015, 2019, 2021, 2023, 2025)


@lru_cache(maxsize=1)
def calibration():
    ref = pd.read_csv(DATA / "us_iv_proxy_elasticity.csv").query(
        "target=='contract' and proxy=='vix' and period=='train'"
    )
    sample = pd.read_csv(DATA / "us_iv_proxy_responses.csv").query(
        "target=='contract' and year==2013 and eligible"
    )
    assert len(ref) == 1 and len(sample) == ref.books.item() == 20
    cutoff = pd.to_datetime(sample.terminal).max()
    beta = (sample.vix @ sample.stock_change) / (sample.vix @ sample.vix)
    np.testing.assert_allclose(beta, ref.slope.item(), atol=2e-12, rtol=0)
    return beta, cutoff


def calibrated_book(z, qty):
    beta, cutoff = calibration()
    assert pd.Timestamp(z.dates[0]) > cutoff
    return book(z, qty, iv_loading=beta)


def run(year):
    rows, nights = [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("offline source files required"),
    ):
        for meta, z, qty in source(year):
            if meta["status"] != "complete":
                continue
            w, o = calibrated_book(z, qty)
            keys = dict(
                year=year,
                start=str(meta["start"]),
                names=meta["names"],
                terminal=str(meta["terminal"]),
            )
            rows.append(w[w.method.eq("gate_both")].assign(**keys))
            if len(o):
                nights.append(o.assign(**keys))
    save(f"loading_{year}_windows", pd.concat(rows))
    save(f"loading_{year}_nights", pd.concat(nights))


def summarize():
    sums, diagnostics = [], []
    for period, years in [("early", (2014, 2015)), ("late", (2019, 2021, 2023, 2025))]:
        w = pd.concat([read(f"loading_{y}_windows") for y in years])
        p = pd.concat([read(f"loading_{y}_nights") for y in years])
        ref = pd.concat([read(f"{y}_nights") for y in years])
        keys = ["start", "session", "names"]
        a, b = [v.set_index(keys).sort_index() for v in (p, ref)]
        pd.testing.assert_index_equal(a.index, b.index)
        for col in [
            "flat_es_bp",
            "proposed_lots",
            "fund_next_net_bp",
            "base_next_loss_bp",
        ]:
            np.testing.assert_allclose(a[col], b[col], rtol=0, atol=1e-8)
        for n, group in w.groupby("names"):
            sums.append(
                dict(
                    period=period,
                    names=n,
                    **summary_row(group),
                    proposals=group.proposal_days.sum(),
                    admitted=group.accepted_days.sum(),
                    etf_tickets=group.etf_tickets.sum(),
                    etf_net_bp=group.incremental_net_bp.mean(),
                )
            )
            new, old = a.xs(n, level="names"), b.xs(n, level="names")
            for label, mask in dict(
                all=new.both_pass | ~new.both_pass,
                newly_permitted=new.both_pass & ~old.both_pass,
                newly_declined=~new.both_pass & old.both_pass,
                passed=new.both_pass,
            ).items():
                h = new[mask]
                diagnostics.append(
                    dict(
                        period=period,
                        names=n,
                        group=label,
                        opportunities=len(h),
                        unique_dates=h.index.get_level_values("session").nunique(),
                        realized_night_net_bp=h.fund_next_net_bp.mean(),
                        mean_vix_es_bp=h.vix_es_bp.mean(),
                    )
                )
    save("loading_summary", pd.DataFrame(sums))
    save("loading_checks", pd.DataFrame(diagnostics))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=["replay", "summarize"])
    p.add_argument("year", type=int, nargs="?", choices=TEST_YEARS)
    args = p.parse_args()
    if args.action == "replay":
        if not args.year:
            p.error("replay requires a year")
        run(args.year)
    else:
        summarize()
