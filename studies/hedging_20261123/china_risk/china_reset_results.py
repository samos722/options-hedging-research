"""Compare Shenzhen reset quantities using the same dates, trading costs and whole-book loss."""

import numpy as np
import pandas as pd

from china_reentry_run import KEY, GROUP
from china_reset import BUDGETS, METHODS
from conditional_tail_policy import top_mean
from split_policy import HERE
from portfolio_methods.structural_tail_attribution import components
from style_calendar_bounds import simultaneous

STYLES = GROUP[:-1]
COSTS = ("commission", "spread", "impact", "funding", "stamp_tax")


def summarize(*, repair_value=False):
    prefix = "china_repair_value" if repair_value else "china_reset"
    if repair_value:
        from china_repair_value import METHODS as methods
    else:
        methods = METHODS
    main = "repair_reserve" if repair_value else "reset"
    references = ("daily", "reset" if repair_value else "band02")
    windows, journals = [
        pd.concat(
            [
                pd.read_csv(HERE / f"{prefix}_{kind}_{year}.csv.gz")
                for year in (2024, 2025)
            ]
        )
        for kind in ("windows", "decisions")
    ]
    coverage = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
    assert (
        len(windows) == 319 * (1 + len(methods))
        and not windows.duplicated(KEY + ["method"]).any()
    )
    assert (
        len(journals) == 319 * 10 * len(methods)
        and not journals.duplicated(KEY + ["method", "k"]).any()
    )
    np.testing.assert_allclose(
        windows.net_gain_bp, windows.daily_loss_bp - windows.alt_loss_bp, atol=1e-8
    )
    np.testing.assert_allclose(
        windows.cost_saved_bp - windows.D_bp, windows.net_gain_bp, atol=1e-8
    )
    if repair_value:
        comparator = pd.concat(
            pd.read_csv(HERE / f"china_reset_windows_{year}.csv.gz").query(
                "method=='reset'"
            )
            for year in (2024, 2025)
        )
        windows = pd.concat([windows, comparator], ignore_index=True)
    out, bounds, tails = [], [], []
    for period in ("pooled", "2024", "2025"):

        def subset(frame):
            return frame if period == "pooled" else frame[frame.year.eq(int(period))]

        planned = subset(coverage)
        jgroups = subset(journals).groupby(GROUP)
        primary = []
        for key, group in subset(windows).groupby(STYLES):
            traits = dict(zip(STYLES, key))
            by = group.set_index(["method", "signal"]).sort_index()
            for method in methods:
                alt = by.loc[method]
                j = jgroups.get_group((*key, method))
                good = j[j.gate.eq("pass")]
                if method in BUDGETS or repair_value:
                    assert good.excess_bp.le(BUDGETS.get(method, 0) + 1e-7).all()
                for ref in references if method == main else ("daily",):
                    base = by.loc[ref]
                    assert base.index.equals(alt.index)
                    ids = dict(period=period, **traits, method=method, reference=ref)
                    fee = alt.cost_saved_bp - base.cost_saved_bp
                    holding = base.D_bp - alt.D_bp
                    gain = base.alt_loss_bp - alt.alt_loss_bp
                    es, ref_es = top_mean(np.array([alt.alt_loss_bp, base.alt_loss_bp]))
                    row = ids | dict(
                        scheduled=planned.signal.nunique(),
                        windows=len(alt),
                        tail_mass=0.05 * len(alt),
                        allowance_bp=BUDGETS.get(method, 0),
                        net_gain_bp=gain.mean(),
                        cost_saved_bp=fee.mean(),
                        holding_gain_bp=holding.mean(),
                        alt_es95_bp=es,
                        reference_es95_bp=ref_es,
                        es_change_bp=es - ref_es,
                        reference_fills=base.alt_fills.mean(),
                        alt_fills=alt.alt_fills.mean(),
                        etf_fills=j.etf_fills.sum(),
                        rejected=alt.alt_rejected.sum(),
                        risk_checks=len(good) + j.gate.eq("infeasible").sum(),
                        feasible_decisions=len(good),
                        infeasible=j.gate.eq("infeasible").sum(),
                        unsupported=j.gate.eq("unsupported").sum(),
                        menu_vectors=j.menu.sum(),
                        reachable_vectors=j.reachable.sum(),
                        feasible_vectors=j.feasible.sum(),
                        selected_rejoin_frequency=good.selected_rejoin_frequency.mean(),
                        selected_mean_gap_bp=good.selected_mean_gap_bp.mean(),
                        selected_worst_gap_bp=good.selected_worst_gap_bp.max(),
                        partial_vectors=j.partial_vectors.sum(),
                        partial_within_es=j.partial_within_es.sum(),
                        partial_95pct_repair_es=j.partial_95pct_repair_es.sum(),
                        median_best_rejoin_frequency=j.best_partial_rejoin_frequency.median(),
                        median_least_mean_gap_bp=j.least_partial_mean_gap_bp.median(),
                        median_least_worst_gap_bp=j.least_partial_worst_gap_bp.median(),
                        partial_reachable=j.partial_reachable.sum(),
                        partial_feasible=j.partial_feasible.sum(),
                        fund_inventory=good.fund_inventory.sum(),
                        terminal_unmatched=alt.terminal_unmatched.eq(True).sum(),
                        peak_debt_pct=alt.peak_debt_pct.max(),
                        tracking_rms_bp=np.sqrt(np.mean(holding**2)),
                        worst_gain_bp=gain.min(),
                        best_gain_bp=gain.max(),
                        positive_windows=gain.gt(1e-7).sum(),
                    )
                    for i, name in enumerate(
                        ("center", "half", "edge", "daily_recovery")
                    ):
                        row[name + "_chosen"] = good.level.eq(i).sum()
                    for cost in COSTS:
                        field = cost + "_saved_bp"
                        row[field] = (alt[field] - base[field]).mean()
                    out.append(row)
                    if method == main:
                        comp = components(
                            base.alt_loss_bp, alt.alt_loss_bp, fee, holding
                        )
                        tails.append(ids | comp)
                        primary.append(
                            pd.DataFrame(
                                dict(
                                    signal=alt.index,
                                    daily_loss_bp=base.alt_loss_bp.to_numpy(),
                                    alt_loss_bp=alt.alt_loss_bp.to_numpy(),
                                    net_gain_bp=gain.to_numpy(),
                                    **ids,
                                )
                            )
                        )
        frame = pd.concat(primary)
        bounds.extend(
            simultaneous(
                frame,
                planned,
                block,
                group_columns=STYLES + ["reference"],
                require_joint_coverage=True,
            ).assign(period=period)
            for block in (3, 6)
        )
    for label, frame in (
        ("summary", pd.DataFrame(out)),
        ("bounds", pd.concat(bounds)),
        ("tail", pd.DataFrame(tails)),
    ):
        frame.to_csv(HERE / f"{prefix}_{label}.csv", index=False, float_format="%.12g")
    print(
        pd.DataFrame(out)
        .query("period=='pooled' and method==@main and reference=='daily'")[
            STYLES
            + ["windows", "cost_saved_bp", "net_gain_bp", "es_change_bp", "etf_fills"]
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repair-value", action="store_true")
    summarize(repair_value=parser.parse_args().repair_value)
