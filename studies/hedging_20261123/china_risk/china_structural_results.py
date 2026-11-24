"""Summarize the registered Shenzhen cohort ledger and synchronized uncertainty."""

import numpy as np
import pandas as pd

from china_reentry_run import GROUP, KEY
from conditional_tail_policy import top_mean
from split_policy import HERE
from style_calendar_bounds import simultaneous


def summarize():
    w, d = [pd.concat([pd.read_csv(HERE / f"china_structural_{kind}_{y}.csv.gz") for y in (2024, 2025)])
            for kind in ("windows", "decisions")]
    coverage = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
    assert len(w) == 319 * 7 and not w.duplicated(KEY + ["method"]).any()
    np.testing.assert_allclose(w.net_gain_bp, w.daily_loss_bp - w.alt_loss_bp, atol=1e-8)
    np.testing.assert_allclose(w.net_gain_bp, w.cost_saved_bp - w.D_bp, atol=1e-8)
    subsets = [("pooled", w, d, coverage)] + [
        (str(y), w[w.year == y], d[d.year == y], coverage[coverage.year == y]) for y in (2024, 2025)
    ]
    rows = []
    for period, win, dec, planned in subsets:
        for key, g in win[win.method.ne("daily")].groupby(GROUP):
            journal = dec.groupby(GROUP).get_group(key)
            action = journal[journal.action.ne("daily")]
            ref, alt = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            row = dict(zip(GROUP, key)) | dict(
                period=period, scheduled=planned.signal.nunique(), windows=len(g),
                tail_mass=.05*len(g), net_gain_bp=g.net_gain_bp.mean(), cost_saved_bp=g.cost_saved_bp.mean(),
                holding_gain_bp=-g.D_bp.mean(), daily_es95_bp=ref, alt_es95_bp=alt, es_change_bp=alt-ref,
                daily_fills=g.daily_fills.mean(), alt_fills=g.alt_fills.mean(),
                rejected=g.alt_rejected.sum(), daily_rejected=g.daily_rejected.sum(),
                opportunities=journal.kind.eq("opportunity").sum(), adopted=len(action),
                etf_fills=journal.etf_fills.sum(), next_unmatched=action.matched_next_after.eq(False).sum(),
                terminal_unmatched=g.terminal_inventory_gap_bp.gt(1e-8).sum(),
                windows_without_labels=g.industry_vintage.eq("unavailable").sum(),
                mean_classified_fraction=(g.classified_names / g.names).mean(),
                negative_realized_blocks=action.actual_two_close_gain_bp.lt(-1e-8).sum(),
                worst_realized_block_bp=action.actual_two_close_gain_bp.min(),
            )
            for cost in ("commission", "spread", "impact", "funding", "stamp_tax"):
                row[cost+"_saved_bp"] = g[cost+"_saved_bp"].mean()
            if key[-1] not in ("mean_es", "reachable"):
                assert action.selected_margin_bp.gt(1e-8).all()
            rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(HERE / "china_structural_summary.csv",index=False,float_format="%.12g")
    tested = w[w.method.eq("structural")]
    bounds = pd.concat([simultaneous(tested, coverage, block, group_columns=GROUP, require_joint_coverage=True)
                        for block in (3, 6)])
    bounds.to_csv(HERE/"china_structural_bounds.csv",index=False,float_format="%.12g")
    print(s.query("period=='pooled' and method=='structural'")[["names","adv_band","cap_band","windows",
          "net_gain_bp","cost_saved_bp","es_change_bp","adopted","next_unmatched"]].round(3).to_string(index=False))


if __name__ == "__main__":
    summarize()
