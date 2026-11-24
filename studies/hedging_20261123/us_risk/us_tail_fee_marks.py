"""Common terminal option-mark sensitivity of whole-ticket and daily/band ES comparisons."""

import argparse

import numpy as np
import pandas as pd

from portfolio_methods.common_mark_bounds import upper
from conditional_tail_policy import top_mean
from us_bands.us_band_qualification import verify_marks
from us_joint_hedge import BP, Market
from us_tail_fee import BUDGETS
from us_risk.us_tail_fee_study import path, records


def collect(year):
    quotes = []
    for meta, z, lots in records(year):
        if meta["status"] != "complete":
            continue
        z.block_unknown_capacity = True
        m = Market(z, initial_lots=lots, existing_mark=True)
        half = (
            50
            * m.contracts[-1]
            * (m.option_ask[-1] - m.option_bid[-1])
            * BP
            / m.net_notional
        )
        ids = z.optionid.reindex(z.names)
        assert ids.is_unique and np.isfinite(half).all() and min(half) >= 0
        q = meta | dict(
            year=year, size_rule="oi_10pct", adv_band="high", cap_band="large"
        )
        quotes.append((q, meta["terminal"], pd.Series(half, index=ids)))
    frames = [verify_marks(quotes).assign(scope="verified")]
    if year == 2019:
        frames.append(
            verify_marks(
                [r for r in quotes if r[0]["original_status"] == "complete"]
            ).assign(scope="strict")
        )
    pd.concat(frames).to_csv(
        path(year, "mark_widths"), index=False, float_format="%.12g"
    )


def summarize(year):
    widths = pd.read_csv(path(year, "mark_widths"))
    w = pd.read_csv(path(year, "windows"))
    rows = []
    for (scope, n), g in widths.groupby(["scope", "names"]):
        index = g.set_index("start").sort_index()
        wide = (
            w[w.names.eq(n)]
            .pivot(index="start", columns="method", values="alt_pnl_bp")
            .loc[index.index]
        )
        h = index.linked_halfspread_bp.to_numpy()
        for ref in ("daily", "band02"):
            a = -wide[ref].to_numpy()
            for name in BUDGETS:
                b = -wide[name].to_numpy()
                low = -upper(b, a, -h, h)[0]
                high = upper(a, b, -h, h)[0]
                mid = top_mean(b)[0] - top_mean(a)[0]
                assert low <= mid + 1e-8 and mid <= high + 1e-8
                rows.append(
                    dict(
                        year=year,
                        scope=scope,
                        names=n,
                        reference=ref,
                        method=name,
                        windows=len(index),
                        mid_es_diff_bp=mid,
                        lowest_es_diff_bp=low,
                        highest_es_diff_bp=high,
                        fixed_adjacent_contracts=int(index.fixed_contracts.sum()),
                    )
                )
    pd.DataFrame(rows).to_csv(
        path(year, "mark_bounds"), index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=[2019, 2021, 2025])
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        collect(args.year)
    summarize(args.year)
