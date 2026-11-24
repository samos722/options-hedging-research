"""Held-out targeted test, coverage break-even and quote-band sensitivity from paired books."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from portfolio_methods.common_mark_bounds import upper
from conditional_tail_policy import top_mean
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_market_data.us_reentry import GROUP, KEY


def verify_marks(records):
    """A contract starting a new book at the same close has the opening midpoint fixed."""
    opens = {
        tuple(meta[c] for c in KEY) + (meta["start"],): set(half.index)
        for meta, end, half in records
    }
    out = []
    for meta, end, half in records:
        ids = opens.get(tuple(meta[k] for k in KEY) + (end,), set())
        shared = half.index.isin(ids)
        out.append(
            meta
            | dict(
                terminal=end,
                halfspread_bp=half.sum(),
                fixed_contracts=shared.sum(),
                linked_halfspread_bp=half[~shared].sum(),
            )
        )
    return pd.DataFrame(out)


def summarize(year):
    from us_bands.us_band_summary import read

    widths = pd.read_csv(DATA / f"us_band_{year}_quotes.csv")
    w = read(year, "windows").merge(
        widths, on=KEY + ["start", "terminal"], validate="many_to_one"
    )
    rows = []
    for key, g in w.groupby(GROUP):
        base, alt = -g[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T
        half = g.linked_halfspread_bp.to_numpy()
        mid = (top_mean(alt) - top_mean(base)).item()
        hi = upper(base, alt, -half, half)[0]
        lo = -upper(alt, base, -half, half)[0]
        assert lo - 1e-8 <= mid <= hi + 1e-8
        # Delete the same dated book from both seller ledgers, then re-rank both tails.
        n = len(g)
        paired_gain = base - alt
        if n > 1:
            keep = ~np.eye(n, dtype=bool)
            rest_base = np.broadcast_to(base, (n, n))[keep].reshape(n, n - 1)
            rest_alt = np.broadcast_to(alt, (n, n))[keep].reshape(n, n - 1)
            rest_tail = top_mean(rest_alt) - top_mean(rest_base)
            rest_gain = (paired_gain.sum() - paired_gain) / (n - 1)
            single_date = dict(
                omit_one_min_gain_bp=rest_gain.min(),
                omit_one_max_es_change_bp=rest_tail.max(),
                date_omitted_at_min_gain=g.start.iloc[rest_gain.argmin()],
                date_omitted_at_max_es=g.start.iloc[rest_tail.argmax()],
                omit_one_passes=int(((rest_gain > 1e-8) & (rest_tail <= 1e-8)).sum()),
            )
        else:
            single_date = {}
        rows.append(
            dict(zip(GROUP, key)) | single_date
            | dict(
                windows=len(g),
                median_linked_halfspread_bp=np.median(half),
                fixed_adjacent_contracts=g.fixed_contracts.sum(),
                midpoint_es_change_bp=mid,
                quote_lower_bp=lo,
                quote_upper_bp=hi,
                net_gain_bp=g.net_gain_bp.mean(),
            )
        )
    pd.DataFrame(rows).to_csv(DATA / f"us_band_{year}_mark_bounds.csv", index=False)
    if year != 2021:
        return
    b = w[w.method.eq("band02")].copy().rename(columns={"start": "signal"})
    b["daily_loss_bp"] = -b.daily_pnl_bp
    b["alt_loss_bp"] = -b.alt_pnl_bp
    capacity = pd.read_csv(HERE / "us_long_2021_capacity.csv").query(
        "size_rule=='oi_10pct' and horizon_within_source"
    )
    days = pd.DataFrame({"signal": sorted(capacity.start.unique())})
    results = pd.concat(
        [
            simultaneous(b, days, block, GROUP, require_joint_coverage=True)
            for block in (3, 6)
        ]
    )
    for n, g in b.groupby("names"):
        available = capacity[capacity.names.eq(n) & capacity.status.eq("formed")]
        assert set(g.signal) <= set(available.start)
        missing = len(available) - len(g)
        results.loc[results.names.eq(n), "formed_windows"] = len(available)
        results.loc[results.names.eq(n), "unvalued_windows"] = missing
        results.loc[results.names.eq(n), "missing_mean_to_reverse_bp"] = (
            -g.net_gain_bp.sum() / missing if missing else np.nan
        )
    results.to_csv(DATA / "us_band_2021_targeted.csv", index=False)


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("years", nargs="+", type=int)
    for year in cli.parse_args().years:
        summarize(year)
