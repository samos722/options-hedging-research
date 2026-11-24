"""Reconcile paired US costs and publish calendar-block, impact and veto diagnostics."""

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from decision_table import us_replay_result
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_market_data.us_reentry import COST_RULES, COUNTS, GROUP, KEY, RULES

YEARS = (2020, 2022, 2024, 2025)
WINDOW_KEY = KEY + ["start", "method"]


def read(tag):
    return pd.concat([pd.read_csv(HERE / f"us_reentry_{y}_{tag}.csv.gz") for y in YEARS], ignore_index=True)


def calendar(year):
    if year in (2020, 2025):
        cap = pd.read_csv(HERE / f"us_long_{year}_capacity.csv")
        return sorted(cap.loc[cap.horizon_within_source, "start"].unique())
    return sorted(pd.read_csv(HERE / f"us_guard_{year}_coverage.csv").start.unique())


def summarize():
    w = read("windows")
    journal = read("orders")
    impact = read("impact")
    assert not w.duplicated(WINDOW_KEY).any() and not impact.duplicated(WINDOW_KEY + ["eta"]).any()
    assert not journal.duplicated(WINDOW_KEY + ["k"]).any()
    assert set(w.method) == {"daily", *RULES}
    assert (w.groupby(KEY + ["start"]).method.nunique() == len(RULES) + 1).all()
    np.testing.assert_allclose(w.net_gain_bp, w.cost_saved_bp + w.gross_holding_gain_bp, atol=2e-8)
    margin = w.set_index(WINDOW_KEY)
    zero = impact[impact.eta.eq(0)].set_index(WINDOW_KEY).reindex(margin.index)
    np.testing.assert_allclose(
        zero[["net_gain_bp", "daily_pnl_bp", "alt_pnl_bp"]],
        margin[["net_gain_bp", "daily_pnl_bp", "alt_pnl_bp"]],
        atol=2e-8,
    )
    rows = []
    bounds = []
    initial_bounds = []
    costs = []
    veto = []
    for key, g in w.groupby(GROUP):
        detail = us_replay_result(g)
        rows.append(
            dict(zip(GROUP, key))
            | detail
            | dict(
                **{
                    c: int(g[c].sum())
                    for c in (*COUNTS, "opened", "repair_attempt", "matched", "still_different")
                },
                unmatched_at_terminal=int(g.end_divergent.sum()),
                infeasible_on_review=int(g.infeasible.sum()),
                peak_debt_pct=g.alt_peak_debt_pct.max(),
                stress_up_iv_up_worst_bp=g.market_up_iv_up.max(),
                largest_jump_worst_bp=g.largest_issuer_jump.max(),
            )
        )
    for year, g in w.query("method!='daily'").groupby("year"):
        days = calendar(year)
        assert set(g.start) <= set(days)
        data = g.rename(columns={"start": "signal"}).assign(
            daily_loss_bp=-g.daily_pnl_bp, alt_loss_bp=-g.alt_pnl_bp
        )
        for block in (3, 6):
            initial_bounds.append(
                simultaneous(
                    data.loc[~data.method.isin(COST_RULES)],
                    pd.DataFrame({"signal": days}),
                    block,
                    GROUP,
                    require_joint_coverage=True,
                )
            )
            bounds.append(
                simultaneous(data, pd.DataFrame({"signal": days}), block, GROUP, require_joint_coverage=True)
            )
    for key, g in impact.groupby(GROUP + ["eta"]):
        direct = g[g.verified]
        row = dict(zip(GROUP + ["eta"], key)) | dict(eligible_windows=len(g), priced_windows=len(direct))
        if len(direct):
            m = margin.loc[pd.MultiIndex.from_frame(direct[WINDOW_KEY])]
            d, a = top_mean(-direct[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
            bd, ba = top_mean(-m[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
            row.update(
                net_gain_bp=direct.net_gain_bp.mean(),
                es_change_bp=a - d,
                impact_saved_bp=direct.impact_saved_bp.mean(),
                matched_zero_net_gain_bp=m.net_gain_bp.mean(),
                matched_zero_es_change_bp=ba - bd,
            )
        costs.append(row)
    strict = journal[journal.method.isin([k for k, v in RULES.items() if v[-1]])]
    for key, g in strict.groupby(GROUP):
        events = g[g.strict_minus_shadow_bp.notna()]
        np.testing.assert_allclose(
            events.strict_minus_shadow_bp,
            events.strict_cost_saved_bp + events.strict_holding_gain_bp,
            atol=2e-8,
        )
        veto.append(
            dict(zip(GROUP, key))
            | dict(
                reviews=int(g.reviewed.sum()),
                different_first_orders=len(events),
                improving_review_days=int(g.least_worst_shortfall_bp.notna().sum()),
                median_required_worst_bp=g.least_worst_shortfall_bp.median(),
                median_required_paired_es95_bp=g.least_paired_es95_bp.median(),
                days_with_zero_paired_es=int(g.least_paired_es95_bp.le(1e-7).sum()),
                days_with_worst_le_001bp=int(g.least_worst_shortfall_bp.le(0.01 + 1e-7).sum()),
                days_with_worst_le_01bp=int(g.least_worst_shortfall_bp.le(0.1 + 1e-7).sum()),
                days_with_worst_le_1bp=int(g.least_worst_shortfall_bp.le(1.0 + 1e-7).sum()),
                strict_won=int((events.strict_minus_shadow_bp > 1e-7).sum()),
                strict_lost=int((events.strict_minus_shadow_bp < -1e-7).sum()),
                strict_minus_shadow_mean_bp=events.strict_minus_shadow_bp.mean(),
                strict_cost_saved_mean_bp=events.strict_cost_saved_bp.mean(),
                strict_holding_mean_bp=events.strict_holding_gain_bp.mean(),
                both_rejoined=int((events.strict_rejoined.eq(True) & events.shadow_rejoined.eq(True)).sum()),
            )
        )
    for frame, tag in (
        (pd.DataFrame(rows), "summary"),
        (pd.concat(bounds), "calendar_bounds"),
        (pd.concat(initial_bounds), "six_rule_bounds"),
        (pd.DataFrame(costs), "impact_summary"),
        (pd.DataFrame(veto), "veto"),
    ):
        frame.to_csv(HERE / f"us_reentry_{tag}.csv", index=False)


if __name__ == "__main__":
    summarize()
