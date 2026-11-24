"""Ten-day stock fee savings under ES95 or increasing convex order of losses."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from china_reentry_run import KEY
from china_risk.china_stock_subset import EPS_BP, GROUP, annual
from conditional_tail_policy import top_mean
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous


def tail_averages(loss):
    values = np.sort(loss)[::-1]
    return np.cumsum(values) / np.arange(1, len(values) + 1)


def assign_tail_order(daily, gains, *, objective):
    base = -np.asarray(daily, float)
    paths, names = gains.shape
    if (
        base.shape != (paths,)
        or objective.shape != (names,)
        or not all(np.isfinite(a).all() for a in (base, gains, objective))
    ):
        raise ValueError("Finite aligned scenario P&L and cost coefficients required")
    rank = np.arange(1, paths + 1)
    base_order = np.argsort(-base, kind="stable")
    base_tail = tail_averages(base)
    best = np.zeros(names, bool)
    best_value = 0.0

    def assess(mask):
        nonlocal best, best_value
        loss = base - gains @ mask
        order = np.argsort(-loss, kind="stable")
        violations = np.cumsum(loss[order]) / rank - base_tail > EPS_BP
        value = objective @ mask
        if not violations.any() and value > best_value + EPS_BP:
            best, best_value = mask.copy(), value
        return order, violations

    # Feasible incumbents are useful when the relaxation terminates at its limit.
    prefix = best.copy()
    for i in np.argsort(-objective, kind="stable"):
        prefix[i] = True
        assess(prefix)
    cuts = {}

    def add_cuts(order, ranks):
        a = np.cumsum(gains[order], axis=0) / rank[:, None]
        b = np.cumsum(base[order]) / rank - base_tail
        for k in ranks:
            idx = tuple(sorted(order[: k + 1]))
            if idx not in cuts:
                cuts[idx] = (a[k], min(b[k], 0.0))

    add_cuts(base_order, range(paths))
    upper = np.maximum(objective, 0).sum()
    status = -1
    exit_reason = "round_limit"
    for iteration in range(1, 13):
        a, b = zip(*cuts.values())
        result = milp(
            -objective,
            integrality=np.ones(names),
            bounds=Bounds(np.zeros(names), np.ones(names)),
            constraints=LinearConstraint(np.array(a), b, np.inf),
            options={"node_limit": 128, "mip_rel_gap": 1e-4},
        )
        status = result.status
        dual = getattr(result, "mip_dual_bound", None)
        if dual is not None and np.isfinite(dual):
            upper = min(upper, -dual)
        if result.x is None:
            exit_reason = "no_incumbent"
            break
        rounded = np.rint(result.x)
        if not (
            np.isfinite(rounded).all()
            and np.max(abs(rounded - result.x)) <= 1e-6
            and np.all((rounded == 0) | (rounded == 1))
        ):
            raise ValueError("Invalid binary incumbent")
        order, violations = assess(rounded.astype(bool))
        if not violations.any():
            exit_reason = "feasible_relaxation_solution"
            break
        before = len(cuts)
        add_cuts(order, np.flatnonzero(violations))
        if len(cuts) == before:
            exit_reason = "solver_feasibility_tolerance"
            break
    excess = tail_averages(base - gains @ best) - base_tail
    if upper < best_value - 1e-6 or excess.max() > EPS_BP:
        raise ArithmeticError("Invalid incumbent or objective bound")
    return best, dict(
        solver_status=status,
        objective_upper_bp=upper,
        certificate_gap_bp=upper - best_value,
        predicted_net_bp=(gains @ best).mean(),
        predicted_es_diff_bp=top_mean(base - gains @ best)[0] - top_mean(base)[0],
        worst_predicted_tail_gap_bp=excess.max(),
        rounds=iteration,
        cuts=len(cuts),
        stop_reason=exit_reason,
    )


def results():
    w = pd.concat(
        [pd.read_csv(DATA / f"china_stock_cost_{y}.csv.gz") for y in (2024, 2025)],
        ignore_index=True,
    )
    cols = KEY + ["year", "terminal"]
    base_reports = {m: g.set_index(cols) for m, g in w.groupby("method")}
    comps = []
    for method in ("fees_es", "fees_all_tails"):
        a = base_reports[method]
        for other in ("daily", "subset", "band02") + (
            ("fees_es",) if method == "fees_all_tails" else ()
        ):
            b = base_reports.get(other)
            row = a.copy()
            if b is not None:
                b = b.reindex(a.index)
                assert b.alt_loss_bp.notna().all()
                row["daily_loss_bp"] = b.alt_loss_bp
                row["daily_fills"] = b.alt_fills
                for field in ["net_gain_bp", "cost_saved_bp", "D_bp"]:
                    row[field] = a[field] - b[field]
            row["reference"] = other
            np.testing.assert_allclose(
                row.daily_loss_bp - row.alt_loss_bp, row.net_gain_bp, atol=2e-8, rtol=0
            )
            comps.append(row.reset_index())
    full = pd.concat(comps)
    rows = []
    for period, g in (
        ("pooled", full),
        ("2024", full[full.year == 2024]),
        ("2025", full[full.year == 2025]),
    ):
        for key, group in g.groupby(GROUP + ["method", "reference"]):
            daily, alt = top_mean(group[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
            excess = tail_averages(group.alt_loss_bp) - tail_averages(
                group.daily_loss_bp
            )
            rows.append(
                dict(zip(GROUP + ["method", "reference"], key))
                | dict(
                    period=period,
                    windows=len(group),
                    forecast_books=int(group.reason.eq("forecast").sum()),
                    selected_names=group.selected_names.mean(),
                    different_from_net=group.different_from_net.mean(),
                    net_gain_bp=group.net_gain_bp.mean(),
                    cost_saved_bp=group.cost_saved_bp.mean(),
                    holding_gain_bp=-group.D_bp.mean(),
                    daily_es_bp=daily,
                    candidate_es_bp=alt,
                    es_change_bp=alt - daily,
                    fills_saved=(group.daily_fills - group.alt_fills).mean(),
                    worst_tail_gap_bp=excess.max(),
                    worst_tail_rank=1 + excess.argmax(),
                    violating_ranks=int((excess > EPS_BP).sum()),
                    predicted_saving_vs_daily_bp=group.predicted_saved_bp.mean(),
                    predicted_holding_vs_daily_bp=group.predicted_holding_bp.mean(),
                    predicted_es_delta_vs_daily_bp=group.predicted_es_diff_bp.mean(),
                )
            )
    pd.DataFrame(rows).to_csv(
        DATA / "china_stock_cost_summary.csv", index=False, float_format="%.12g"
    )
    c = pd.read_csv(HERE / "china_reentry_coverage.csv.gz")
    primary = full[full.reference == "daily"]
    limits = pd.concat(
        [
            simultaneous(
                primary,
                c,
                block,
                group_columns=GROUP + ["method"],
                require_joint_coverage=True,
                strata_column="year",
            )
            for block in (3, 6)
        ]
    )
    limits.to_csv(
        DATA / "china_stock_cost_bounds.csv", index=False, float_format="%.12g"
    )
    print(limits.groupby(["method", "block"])[["point_pass", "joint_pass"]].sum())


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["2024", "2025", "summary"])
    action = parser.parse_args().action
    if action == "summary":
        results()
    else:
        annual(int(action), fee_study=True)
