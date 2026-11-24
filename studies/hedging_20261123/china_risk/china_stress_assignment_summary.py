"""Rebuild the paired portfolio comparisons, stress coverage and per-stock diagnostic."""

import numpy as np
import pandas as pd

from china_reentry_run import KEY
from china_risk.china_stock_subset import GROUP
from conditional_tail_policy import top_mean
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous

PREFIX = "china_stress_assignment"


def read(year, kind):
    return pd.read_csv(DATA / f"{PREFIX}_{year}_{kind}.csv.gz", dtype={"symbol": str})


def record(g):
    base, alt = top_mean(g[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
    return dict(
        windows=len(g),
        solved=int(g.reason.eq("solved").sum()),
        names_with_band=g.selected_names.mean(),
        restored_names=g.restored.mean(),
        added_names=g.added.mean(),
        cost_saved_bp=g.cost_saved_bp.mean(),
        net_gain_bp=g.net_gain_bp.mean(),
        holding_gain_bp=-g.D_bp.mean(),
        daily_es_bp=base if len(g) > 1 else np.nan,
        candidate_es_bp=alt if len(g) > 1 else np.nan,
        es_change_bp=alt - base if len(g) > 1 else np.nan,
        daily_realized_loss_bp=base if len(g) == 1 else np.nan,
        alt_realized_loss_bp=alt if len(g) == 1 else np.nan,
        fills_saved=(g.daily_fills - g.alt_fills).mean(),
        commission_saved_bp=g.commission_saved_bp.mean(),
        spread_saved_bp=g.spread_saved_bp.mean(),
        impact_saved_bp=g.impact_saved_bp.mean(),
        funding_saved_bp=g.funding_saved_bp.mean(),
        stamp_tax_saved_bp=g.stamp_tax_saved_bp.mean(),
    )


def attributeforward(books):
    stocks = read(2026, "choices")
    out = []
    for date, g in stocks.groupby("signal"):
        selected = g.stress_subset.astype(bool)
        old = g.fees_es.astype(bool)
        remove = old & ~selected
        add = selected & ~old
        observed = books[books.signal == date].set_index("method")
        for field in (
            "net_gain_bp",
            "cost_saved_bp",
            "D_bp",
            "commission_saved_bp",
            "spread_saved_bp",
            "impact_saved_bp",
            "funding_saved_bp",
            "stamp_tax_saved_bp",
        ):
            for method in ("fees_es", "stress_subset", "veto"):
                np.testing.assert_allclose(
                    g[field] @ g[method], observed.at[method, field], atol=2e-8, rtol=0
                )
        v = g.stress_gain_contribution_bp
        assert g.worst_original_stress_rank.nunique() == 1
        actual = g.net_gain_bp
        adj = -actual[remove].sum() + actual[add].sum()
        np.testing.assert_allclose(
            adj,
            observed.at["stress_subset", "net_gain_bp"]
            - observed.at["fees_es", "net_gain_bp"],
            rtol=0,
            atol=2e-8,
        )
        np.testing.assert_allclose(
            v @ old, observed.at["fees_es", "worst_stress_net_bp"], rtol=0, atol=2e-8
        )
        out.append(
            dict(
                signal=date,
                stocks=len(g),
                worst_original_stress_rank=int(g.worst_original_stress_rank.iloc[0]),
                rank_correlation=v.corr(actual, method="spearman"),
                removed=remove.sum(),
                added=add.sum(),
                restored_actual_improvement_bp=-actual[remove].sum(),
                added_actual_gain_bp=actual[add].sum(),
                net_vs_fees_bp=adj,
                predicted_restoration_gain_bp=-v[remove].sum(),
                predicted_addition_gain_bp=v[add].sum(),
                realized_holding_change_bp=g.loc[remove, "D_bp"].sum()
                - g.loc[add, "D_bp"].sum(),
                realized_saving_change_bp=g.loc[add, "cost_saved_bp"].sum()
                - g.loc[remove, "cost_saved_bp"].sum(),
            )
        )
    df = pd.DataFrame(out)
    df.to_csv(DATA / f"{PREFIX}_attribution.csv", index=False, float_format="%.12g")
    return df


def summarize():
    development = pd.concat(
        [read(y, "windows") for y in (2024, 2025)], ignore_index=True
    )
    forward = read(2026, "windows")
    assert (
        not development.duplicated(KEY + ["method"]).any()
        and len(development) == 319 * 3
    )
    assert not forward.duplicated(["signal", "method"]).any() and len(forward) == 13 * 3
    for frame in (development, forward):
        np.testing.assert_allclose(
            frame.net_gain_bp,
            frame.daily_loss_bp - frame.alt_loss_bp,
            rtol=0,
            atol=2e-8,
        )
        np.testing.assert_allclose(
            frame.net_gain_bp, frame.cost_saved_bp - frame.D_bp, rtol=0, atol=2e-8
        )
        robust = frame.query("method=='stress_subset'")
        assert robust.loc[robust.reason.ne("solved"), "selected_names"].eq(0).all()
        assert (
            robust.loc[robust.reason.eq("solved"), "worst_stress_net_bp"]
            .ge(-1.001e-9)
            .all()
        )
    rows = []
    for period, part in (
        ("pooled", development),
        ("2024", development.query("year==2024")),
        ("2025", development.query("year==2025")),
        ("2026_feb_jul", forward[forward.signal < "2026-11"]),
        ("2026_nov", forward[forward.signal > "2026-11"]),
    ):
        for key, g in part.groupby(GROUP + ["method"]):
            rows.append(
                dict(zip(GROUP + ["method"], key)) | dict(period=period) | record(g)
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(DATA / f"{PREFIX}_summary.csv", index=False, float_format="%.12g")
    coverage = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
    chosen = development.query("method=='stress_subset'")
    bounds = pd.concat(
        [
            simultaneous(
                chosen,
                coverage,
                b,
                GROUP,
                require_joint_coverage=True,
                strata_column="year",
            )
            for b in (3, 6)
        ]
    )
    bounds.to_csv(DATA / f"{PREFIX}_bounds.csv", index=False, float_format="%.12g")
    cov = []
    for key, g in chosen.groupby(GROUP):
        ready = g.paths.ge(60)
        full = g.paths_stress.eq(5)
        cov.append(
            dict(zip(GROUP, key))
            | dict(
                windows=len(g),
                recent_ready=int(ready.sum()),
                five_long=int(full.sum()),
                solved=int(g.reason.eq("solved").sum()),
                recent_only=int((ready & ~full).sum()),
                long_only=int((~ready & full).sum()),
                missing_both=int((~ready & ~full).sum()),
                mean_replayable_windows=g.replayable_windows.mean(),
                mean_complete_return_windows=g.valid_return_windows.mean(),
                max_certificate_gap_bp=g.certificate_gap_bp.max(),
            )
        )
    pd.DataFrame(cov).to_csv(
        DATA / f"{PREFIX}_coverage.csv", index=False, float_format="%.12g"
    )
    diag = attributeforward(forward)
    print(bounds.groupby("block")[["point_pass", "joint_pass"]].sum().to_string())
    print(
        summary.query(
            "names==50 and adv_band=='high' and cap_band=='large' and method=='stress_subset'"
        )[
            [
                "period",
                "windows",
                "solved",
                "names_with_band",
                "net_gain_bp",
                "cost_saved_bp",
                "es_change_bp",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        diag[["signal", "rank_correlation", "removed", "added", "net_vs_fees_bp"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    summarize()
