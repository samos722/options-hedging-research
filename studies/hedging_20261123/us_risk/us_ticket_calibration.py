"""Compare a preregistered two-close projection with the realized same-cash decision."""

from copy import deepcopy

import numpy as np
import pandas as pd

from us_joint_hedge import BP
from us_joint_run import Account, match_daily_inventory


def episodes(m, journal, trace, name="ticket_es"):
    orders = {(k, name): q for k, name, q in trace}
    j = journal[journal.method.eq(name)].set_index("k")
    policy = Account(m)
    rows = []
    for k in range(1, len(m.dates)):
        row = j.loc[k]
        policy.held *= m.splits[k]
        if row.get("skipped", 0) > 0 or row.get("fund_chosen", False) == True:
            assert k < len(m.dates) - 1 and row.stock == "entry"
            active, shadow = deepcopy(policy), deepcopy(policy)
            active.record(m, k, orders[k, name])
            shadow.record(m, k, orders[k, "daily"])
            tomorrow = k + 1
            active.held *= m.splits[tomorrow]
            shadow.held *= m.splits[tomorrow]
            ref_order = orders[tomorrow, "daily"]
            # The local treatment always exercises its registered one-session recovery.
            # If rejected fills already reunited holdings a new live decision is possible.
            repair = match_daily_inventory(
                active, shadow, ref_order, m.context(tomorrow, "preclose")[2]
            )
            same = np.array_equal(repair, orders[tomorrow, name])
            active.record(m, tomorrow, repair)
            shadow.record(m, tomorrow, ref_order)
            scale = BP / m.net_notional
            saved = {c: (shadow.cost[c] - active.cost[c]) * scale for c in active.cost}
            actual = (active.pnl - shadow.pnl) * scale
            gross = (active.gross - shadow.gross) * scale
            direct = sum(x for key, x in saved.items() if key != "funding")
            np.testing.assert_allclose(
                actual, gross + direct + saved["funding"], atol=4e-8
            )
            rows.append(
                dict(
                    entry=k,
                    decision=row.date,
                    outcome=j.loc[tomorrow, "date"],
                    tickets_deferred=int(row.skipped),
                    predicted_net_bp=row.projected_gain_bp,
                    predicted_direct_bp=row.projected_fee_saving_bp,
                    actual_net_bp=actual,
                    actual_direct_bp=direct,
                    actual_funding_bp=saved["funding"],
                    actual_holding_bp=gross,
                    actual_rejoined=np.array_equal(active.held, shadow.held),
                    same_repair_as_live=same,
                    unmatched_shares=int(abs(active.held - shadow.held).sum()),
                )
            )
        policy.record(m, k, orders[k, name])
        np.testing.assert_allclose(
            policy.pnl * BP / m.net_notional, row.wealth_bp, atol=5e-8
        )
    return pd.DataFrame(rows)


def summarize(year):
    from us_risk.us_tail_fee_study import path

    e = pd.read_csv(path(year, "episodes"))
    rows = []
    for scope in ("strict", "verified") if year == 2019 else ("verified",):
        frame = e[e.original_status.eq("complete")] if scope == "strict" else e
        for n, g in frame.groupby("names"):
            rows.append(
                dict(
                    scope=scope,
                    names=n,
                    active_windows=g.start.nunique(),
                    adopted_sessions=len(g),
                    predicted_net_bp=g.predicted_net_bp.mean(),
                    actual_net_bp=g.actual_net_bp.mean(),
                    predicted_direct_bp=g.predicted_direct_bp.mean(),
                    actual_direct_bp=g.actual_direct_bp.mean(),
                    actual_funding_bp=g.actual_funding_bp.mean(),
                    actual_holding_bp=g.actual_holding_bp.mean(),
                    realized_positive_share=g.actual_net_bp.gt(1e-7).mean(),
                    actual_rejoins=g.actual_rejoined.sum(),
                    same_live_orders=g.same_repair_as_live.sum(),
                    direct_forecast_mae_bp=(g.actual_direct_bp - g.predicted_direct_bp)
                    .abs()
                    .mean(),
                    net_forecast_mae_bp=(g.actual_net_bp - g.predicted_net_bp)
                    .abs()
                    .mean(),
                )
            )
    pd.DataFrame(rows).assign(year=year).to_csv(
        path(year, "calibration"), index=False, float_format="%.12g"
    )
