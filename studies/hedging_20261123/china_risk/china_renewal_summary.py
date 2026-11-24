"""Aggregate registered windows, preserving identities of each whole-book loss."""

import numpy as np
import pandas as pd

from china_risk.china_renewal import DATA, HERE
from conditional_tail_policy import top_mean
from style_calendar_bounds import simultaneous

GROUP = ["adv_band", "cap_band", "names", "method", "reference"]


def summarize(tag, frame):
    result = []
    for key, g in frame.groupby(GROUP):
        es = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
        agg = dict(zip(GROUP, key))
        for x in [
            "net_gain_bp",
            "cost_saved_bp",
            "holding_gain_bp",
            "residual_bp",
            "alt_fills",
            "daily_fills",
            "alt_rejected",
            "daily_rejected",
            "peak_debt_pct",
            "width_p10",
            "width_p50",
            "width_p90",
            "commission_bp",
            "spread_bp",
            "impact_bp",
            "stamp_tax_bp",
            "funding_bp",
        ]:
            agg[x] = g[x].mean()
        agg.update(
            scope=tag,
            windows=len(g),
            tail_mass=0.05 * len(g),
            fills_saved=(g.daily_fills - g.alt_fills).mean(),
            positive_net_windows=int((g.net_gain_bp > 1e-8).sum()),
            worst_reference_date=g.loc[g.daily_loss_bp.idxmax(), "signal"],
            worst_candidate_date=g.loc[g.alt_loss_bp.idxmax(), "signal"],
            worst_reference_loss_bp=g.daily_loss_bp.max(),
            worst_candidate_loss_bp=g.alt_loss_bp.max(),
            reference_es_bp=es[0] if len(g) > 1 else np.nan,
            candidate_es_bp=es[1] if len(g) > 1 else np.nan,
            es_change_bp=es[1] - es[0] if len(g) > 1 else np.nan,
        )
        result.append(agg)
    return result


def run():
    w = pd.concat(
        [
            pd.read_csv(DATA / f"china_renewal_windows_{y}.csv.gz")
            for y in (2024, 2025, 2026)
        ],
        ignore_index=True,
    )
    historical = w[w.scope.eq("historical")]
    assert len(w) == (319 + 13) * 4 and not w.duplicated(["signal"] + GROUP).any()
    np.testing.assert_allclose(
        w.net_gain_bp, w.cost_saved_bp + w.holding_gain_bp, atol=2e-8, rtol=0
    )
    np.testing.assert_allclose(
        w.net_gain_bp, w.daily_loss_bp - w.alt_loss_bp, atol=2e-8, rtol=0
    )
    rows = []
    for tag, g in (
        ("historical", historical),
        ("2024", w[w.year.eq(2024)]),
        ("2025", w[w.year.eq(2025)]),
        ("fixed_2026", w[w.scope.eq("fixed_2026")]),
        ("november", w[w.scope.eq("november")]),
    ):
        rows.extend(summarize(tag, g))
    summary = pd.DataFrame(rows)
    summary.to_csv(
        DATA / "china_renewal_summary.csv", index=False, float_format="%.10g"
    )
    cov = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
    assert len(cov[cov.status.eq("complete")]) == 319
    h = historical[historical.method.ne("daily")]
    # One family contains all eight groups and the three nontrivial pairs.
    bounds = pd.concat(
        [
            simultaneous(
                h,
                cov,
                b,
                group_columns=GROUP,
                require_joint_coverage=True,
                strata_column="year",
            ).assign(scope="historical")
            for b in (3, 6)
        ]
    )
    bounds.to_csv(DATA / "china_renewal_bounds.csv", index=False, float_format="%.10g")
    print(
        bounds.groupby(["block", "method", "reference"])[
            ["point_pass", "joint_pass"]
        ].sum()
    )
    days = pd.concat(
        [
            pd.read_csv(DATA / f"china_renewal_decisions_{y}.csv.gz")
            for y in (2024, 2025, 2026)
        ]
    )
    assert (
        len(days) == 9 * (319 + 13)
        and (days.valid + days.no_capacity + days.invalid_eligible == days.names).all()
    )
    print(
        days.groupby("scope")[
            [
                "names",
                "valid",
                "invalid_eligible",
                "no_capacity",
                "below_one_lot",
                "deferred",
            ]
        ].sum()
    )
    print(
        summary[summary.scope.isin(["fixed_2026", "november"])][
            [
                "scope",
                "method",
                "reference",
                "width_p10",
                "width_p50",
                "width_p90",
                "alt_fills",
                "alt_rejected",
                "worst_candidate_date",
                "worst_reference_date",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
