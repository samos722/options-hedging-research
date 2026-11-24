"""Pair whole books under each predeclared reference before re-ranking their absolute losses."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from decision_table import us_replay_result
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_band import COMPLEX, GUARDS, SIMPLE, YEARS
from us_market_data.us_reentry import GROUP, KEY
from us_market_data.us_reentry_summary import calendar

PAIRS = (
    [(name, "daily") for name in (*SIMPLE, *COMPLEX)]
    + [
        (name, reference)
        for reference in ("band05", "alternate")
        for name in (*GUARDS, *COMPLEX)
    ]
    + [("band05", "alternate"), (GUARDS[1], GUARDS[0])]
)
BOOK = [*KEY, "start"]


def read(year, tag):
    frame = pd.read_csv(DATA / f"us_band_{year}_{tag}.csv.gz")
    if year != 2021:
        existing = pd.read_csv(HERE / f"us_reentry_{year}_{tag}.csv.gz")
        frame = pd.concat(
            [frame, existing[existing.method.isin(COMPLEX)]], ignore_index=True
        )
    assert set(frame.method) == {"daily", *SIMPLE, *COMPLEX}
    return frame


def aligned(frame, method, reference, extra=()):
    key = [*BOOK, *extra]
    a = frame[frame.method.eq(method)].set_index(key).sort_index()
    b = frame[frame.method.eq(reference)].set_index(key).sort_index()
    assert a.index.is_unique and b.index.is_unique and a.index.equals(b.index)
    return a, b


def study(year):
    w = read(year, "windows")
    impact = read(year, "impact")
    assert np.isfinite(w[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy()).all()
    np.testing.assert_allclose(
        w.net_gain_bp, w.cost_saved_bp + w.gross_holding_gain_bp, atol=2e-8
    )
    assert not w.duplicated([*BOOK, "method"]).any()
    z = impact[impact.eta.eq(0)].set_index([*BOOK, "method"]).sort_index()
    original = w.set_index([*BOOK, "method"]).sort_index()
    assert original.index.equals(z.index) and z.verified.all()
    np.testing.assert_allclose(z.alt_pnl_bp, original.alt_pnl_bp, atol=2e-8)
    stats = []
    for key, g in w.groupby(GROUP):
        row = dict(zip(GROUP, key)) | us_replay_result(g)
        row.update(
            effective_names=g.effective_names.mean(),
            end_remaining_shares_max=g.end_remaining_shares.max(),
        )
        for col in ("band_admitted", "etf_admitted", "etf_attempt", "risk_checked"):
            row[col] = g[col].sum(min_count=1)
        stats.append(row)
    pd.DataFrame(stats).to_csv(DATA / f"us_band_{year}_summary.csv", index=False)
    paired, costs, impact_rows = [], [], []
    for method, reference in PAIRS:
        a, b = aligned(w, method, reference)
        # Both net P&Ls include the same option position, but keep it in both loss arrays.
        simultaneous_rows = (
            pd.DataFrame(
                dict(
                    net_gain_bp=a.alt_pnl_bp - b.alt_pnl_bp,
                    daily_loss_bp=-b.alt_pnl_bp,
                    alt_loss_bp=-a.alt_pnl_bp,
                    cost_saved_bp=a.cost_saved_bp - b.cost_saved_bp,
                    holding_gain_bp=a.gross_holding_gain_bp - b.gross_holding_gain_bp,
                    ticket_change=a.tickets - b.tickets,
                    etf_ticket_change=a.etf_tickets - b.etf_tickets,
                    method=method,
                    reference=reference,
                )
            )
            .reset_index()
            .rename(columns={"start": "signal"})
        )
        np.testing.assert_allclose(
            simultaneous_rows.net_gain_bp,
            simultaneous_rows.cost_saved_bp + simultaneous_rows.holding_gain_bp,
            atol=3e-8,
        )
        paired.append(simultaneous_rows)
        ia, ib = aligned(impact, method, reference, ["eta"])
        verified = ia.verified & ib.verified
        for key, p in ia.groupby([*KEY, "eta"]):
            ok = verified.loc[p.index]
            idx = p.index[ok]
            daily_idx = idx.droplevel("eta")
            base = ib.loc[idx]
            s = dict(zip([*KEY, "eta"], key)) | dict(
                method=method,
                reference=reference,
                eligible_windows=len(p),
                priced_windows=len(idx),
            )
            if len(idx):
                ap = p.loc[idx, "alt_pnl_bp"].to_numpy()
                bp = base.alt_pnl_bp.to_numpy()
                gain = (ap - bp).mean()
                es_a, es_b = top_mean(-np.stack([ap, bp]))
                ac = a.loc[daily_idx]
                bc = b.loc[daily_idx]
                nz = (ac.alt_pnl_bp - bc.alt_pnl_bp).mean()
                az, bz = top_mean(-np.stack([ac.alt_pnl_bp, bc.alt_pnl_bp]))
                s.update(
                    net_gain_bp=gain,
                    es_change_bp=es_a - es_b,
                    cost_saved_bp=gain
                    - (ac.gross_holding_gain_bp - bc.gross_holding_gain_bp).mean(),
                    impact_saved_bp=(base.charge_bp - p.loc[idx, "charge_bp"]).mean(),
                    matched_zero_net_gain_bp=nz,
                    matched_zero_es_change_bp=az - bz,
                )
            impact_rows.append(s)
    groups = [*GROUP, "reference"]
    ledger = pd.concat(paired, ignore_index=True)
    for key, g in ledger.groupby(groups):
        row = dict(zip(groups, key))
        for v in (
            "cost_saved_bp",
            "holding_gain_bp",
            "ticket_change",
            "etf_ticket_change",
        ):
            row[v] = g[v].mean()
        costs.append(row)
    days = (
        calendar(year)
        if year != 2021
        else sorted(
            pd.read_csv(HERE / "us_long_2021_capacity.csv")
            .query("horizon_within_source")
            .start.unique()
        )
    )
    assert set(ledger.signal) <= set(days)
    results = pd.concat(
        [
            simultaneous(
                ledger,
                pd.DataFrame({"signal": days}),
                block,
                groups,
                require_joint_coverage=True,
            )
            for block in (3, 6)
        ]
    )
    results = results.merge(pd.DataFrame(costs), on=groups, validate="many_to_one")
    results.to_csv(DATA / f"us_band_{year}_comparisons.csv", index=False)
    pd.DataFrame(impact_rows).to_csv(
        DATA / f"us_band_{year}_impact_summary.csv", index=False
    )
    print(
        year,
        results.query("block==6")
        .groupby("reference")[["point_pass", "joint_pass"]]
        .sum()
        .to_string(),
    )


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("years", type=int, nargs="+", choices=YEARS)
    for y in cli.parse_args().years:
        study(y)
