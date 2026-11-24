"""Reprice both fixed US stock policies at two minimum commissions, including cash funding."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
from unittest.mock import patch
import numpy as np
import pandas as pd
from conditional_tail_policy import top_mean
from style_calendar_bounds import simultaneous
from us_band import decide
from us_fixed_book import endpoint_valuations
from us_joint_hedge import DEFAULT_COSTS
from us_joint_run import replay
from us_risk.us_renewal import source, read, save
from us_tail_fee import StockExecutionMarket

YEARS = (2019, 2021, 2023, 2025)
COSTS = ["commission", "equity_spread", "slippage", "impact", "funding"]


def run():
    rows = []
    with patch(
        "us_option_pilot.connect", side_effect=AssertionError("use signed local inputs")
    ):
        for year in YEARS:
            old = (
                read(f"{year}_windows")
                .query("method=='band02'")
                .set_index(["start", "names"])
            )
            for meta, z, lots in source(year):
                if meta["status"] != "complete":
                    continue
                z.block_unknown_capacity = True
                prior_trace = None
                for floor in (0.35, 0.0):
                    m = StockExecutionMarket(
                        z, lots, costs=replace(DEFAULT_COSTS, minimum=floor)
                    )
                    w, _, trace = replay(
                        m,
                        "preclose",
                        debug=True,
                        fallback=True,
                        method_budgets=dict(daily=0, band02=0),
                        session_rules={"band02": partial(decide, width=0.02)},
                    )
                    alt = w[w.method.eq("band02")].iloc[0]
                    key = (meta["start"], meta["names"])
                    if prior_trace is None:
                        baseline = old.loc[key]
                        for fld in (
                            "alt_pnl_bp",
                            "net_gain_bp",
                            "gross_holding_gain_bp",
                            "cost_saved_bp",
                            "tickets",
                            "rejected",
                        ):
                            np.testing.assert_allclose(
                                alt[fld], baseline[fld], atol=1e-7, rtol=0
                            )
                        prior_trace = trace
                    else:
                        for (k, name, q), (old_k, old_name, old_q) in zip(
                            trace, prior_trace, strict=True
                        ):
                            assert (k, name) == (old_k, old_name)
                            np.testing.assert_array_equal(q, old_q)
                    shift = (
                        endpoint_valuations(m, w)
                        .query("convention=='both_ask'")
                        .common_shift_bp.iloc[0]
                    )
                    rows.append(
                        dict(
                            signal=key[0],
                            names=key[1],
                            year=year,
                            floor=floor,
                            daily_loss_bp=-alt.daily_pnl_bp,
                            alt_loss_bp=-alt.alt_pnl_bp,
                            net_gain_bp=alt.net_gain_bp,
                            shift_bp=shift,
                            tickets_saved=alt.daily_tickets - alt.tickets,
                            cost_saved_bp=alt.cost_saved_bp,
                            holding_bp=alt.gross_holding_gain_bp,
                            **{k + "_saved_bp": alt[k + "_saved_bp"] for k in COSTS},
                        )
                    )
    save("late_fee_windows", pd.DataFrame(rows))


def summary():
    w = read("late_fee_windows")
    m = w.assign(quote="mid")
    a = w.assign(
        quote="ask",
        daily_loss_bp=w.daily_loss_bp + w.shift_bp,
        alt_loss_bp=w.alt_loss_bp + w.shift_bp,
    )
    both = pd.concat([m, a])
    gcols = ["names", "floor", "quote"]
    rows = []
    for (n, f, q), g in both.groupby(gcols):
        b, alt = top_mean(np.stack([g.daily_loss_bp, g.alt_loss_bp]))
        rows.append(
            dict(
                names=n,
                floor=f,
                quote=q,
                windows=len(g),
                daily_es_bp=b,
                alt_es_bp=alt,
                es_diff_bp=alt - b,
                **{
                    k: g[k].mean()
                    for k in [
                        "net_gain_bp",
                        "tickets_saved",
                        "cost_saved_bp",
                        "holding_bp",
                        *[c + "_saved_bp" for c in COSTS],
                    ]
                },
            )
        )
    s = save("late_fee_summary", pd.DataFrame(rows))
    cal = pd.concat([read(f"{y}_coverage") for y in YEARS]).rename(
        columns={"start": "signal"}
    )
    b = save(
        "late_fee_bounds",
        pd.concat(
            [
                simultaneous(
                    both,
                    cal,
                    k,
                    gcols,
                    require_joint_coverage=True,
                    strata_column="year",
                )
                for k in (3, 6)
            ]
        ),
    )
    joint = (
        b.groupby(gcols)
        .agg(net_lo=("net_joint_lo", "min"), es_hi=("es_joint_hi", "max"))
        .reset_index()
    )
    print(
        s.merge(joint, on=gcols)[
            [*gcols, "windows", "net_gain_bp", "es_diff_bp", "net_lo", "es_hi"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["replay", "summary"])
    if ap.parse_args().action == "replay":
        run()
    summary()
