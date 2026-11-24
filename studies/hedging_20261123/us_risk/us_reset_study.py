"""Pair candidate reset depths with the same-clock stock benchmark on fixed source calendars."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_bands.us_band_attribution import attribution
from us_bands.us_guard_study import risks
from us_joint_run import replay
from us_reset import BUDGETS, OPTIMIZED, TOL, ResetMarket, rules
from us_reset_data import panels, distribution_source, schedule
from us_risk.us_structural_data import GROUP, KEY
from us_risk.us_tail_fee_study import frozen

COHORTS = ("2019", "2021", "2022", "2023", "complement", "2025")
REFS = ("daily", "band02")
CORE = ("daily", "band02", "edge02", "reset")


def file(cohort, label):
    ext = ".csv.gz" if label in ("windows", "decisions", "repriced") else ".csv"
    return DATA / f"us_reset_{cohort}_{label}{ext}"


def write(cohort, label, frame):
    args = (
        {"compression": {"method": "gzip", "mtime": 0}}
        if str(file(cohort, label)).endswith(".gz")
        else {}
    )
    frame.to_csv(file(cohort, label), index=False, float_format="%.12g", **args)


def run(cohort):
    items = list(panels(cohort))
    if cohort == "complement":
        if len(items) != 24 or len({row["start"] for row, _, _ in items}) != 12:
            raise ValueError("the complementary source grid is not signed and complete")
    db = distribution_source(cohort, items)
    saved, decisions, repriced, coverage = [], [], [], []
    controls = None
    if cohort != "complement":
        old = pd.read_csv(DATA / f"us_structural_{cohort}_windows.csv.gz")
        controls = old[old.method.isin(REFS)].set_index(KEY + ["method"])
    for meta, z, lots in items:
        record = dict(meta, cohort=cohort)
        coverage.append(record)
        if meta["status"] != "complete":
            continue
        z.block_unknown_capacity = True
        dated, changes, receipt = schedule(z, db)
        m = ResetMarket(z, lots, dated, changes)
        fallback = meta["shared_fallback"] or not m.has_history
        record.update(receipt, history_fallback=bool(fallback))
        w, j, trace = replay(
            m,
            "preclose",
            debug=True,
            fallback=fallback,
            method_budgets=BUDGETS,
            session_rules=rules(),
            rejoin_methods=OPTIMIZED,
        )
        w = w.merge(risks(m, j, trace), on="method", validate="one_to_one")
        w = w.merge(attribution(m, trace, w), on="method", validate="one_to_one")
        w["action_skip_days"] = sum(
            any(ann < m.dates[k] for ann in changes.get(m.dates[k + 1], ()))
            for k in range(1, len(m.dates) - 1)
        )
        if controls is not None:
            for name in REFS:
                cols = [
                    "daily_pnl_bp",
                    "alt_pnl_bp",
                    "cost_saved_bp",
                    "funding_bp",
                    "tickets",
                    "etf_tickets",
                    "rejected",
                ]
                a = w.set_index("method").loc[name, cols].to_numpy(float)
                b = controls.loc[tuple(meta[k] for k in KEY) + (name,), cols].to_numpy(
                    float
                )
                np.testing.assert_allclose(a, b, atol=5e-8, rtol=0)
        hedge = j[j.method.isin(OPTIMIZED) & j.risk_checked.eq(True)]
        feasible = hedge[hedge.infeasible.eq(False)]
        if not feasible.empty:
            assert (
                feasible.forecast_excess_bp <= feasible.method.map(BUDGETS) + TOL + 1e-9
            ).all()
            assert (feasible.feasible_vectors > 0).all()
        np.testing.assert_allclose(
            w.net_gain_bp, w.gross_holding_gain_bp + w.cost_saved_bp, atol=5e-8, rtol=0
        )
        saved.append(w.assign(**record))
        decisions.append(j.assign(**record))
        repriced.append(frozen(m, trace, w, methods=CORE).assign(**record))
    for key, frame in (
        ("coverage", pd.DataFrame(coverage)),
        ("windows", pd.concat(saved)),
        ("decisions", pd.concat(decisions)),
        ("repriced", pd.concat(repriced)),
    ):
        write(cohort, key, frame)
    print(cohort, len(saved), "valued configurations", flush=True)


def read(cohort, label):
    if cohort != "annual2023":
        return pd.read_csv(file(cohort, label))
    return pd.concat(
        [pd.read_csv(file(c, label)) for c in ("2023", "complement")], ignore_index=True
    )


def summarize(cohort):
    c, w, d = [read(cohort, v) for v in ("coverage", "windows", "decisions")]
    assert not c.duplicated(KEY).any() and not w.duplicated(KEY + ["method"]).any()
    out, limits, tail, removed = [], [], [], []
    scopes = (
        ("verified", "strict")
        if cohort in ("2019", "2023", "complement", "annual2023")
        else ("verified",)
    )
    for scope in scopes:
        use = w if scope == "verified" else w[w.original_status.eq("complete")]
        journal = d if scope == "verified" else d[d.original_status.eq("complete")]
        primary = []
        for key, g in use.groupby(GROUP):
            traits = dict(zip(GROUP, key))
            jd = journal
            for col, v in traits.items():
                jd = jd[jd[col].eq(v)]
            by = g.set_index(["method", "start"]).sort_index()
            for name in BUDGETS:
                if name == "daily":
                    continue
                alt = by.loc[name]
                log = jd[jd.method.eq(name) & jd.risk_checked.eq(True)]
                good = log[log.infeasible.eq(False)]
                for ref in REFS if name == "reset" else ("daily",):
                    base = by.loc[ref]
                    assert alt.index.equals(base.index)
                    ids = traits | dict(
                        scope=scope, cohort=cohort, method=name, reference=ref
                    )
                    delta = alt.alt_pnl_bp - base.alt_pnl_bp
                    es, base_es = top_mean(
                        np.array([-alt.alt_pnl_bp, -base.alt_pnl_bp])
                    )
                    F = alt.cost_saved_bp - base.cost_saved_bp
                    H = alt.gross_holding_gain_bp - base.gross_holding_gain_bp
                    row = ids | dict(
                        planned=c.start.nunique(),
                        windows=len(alt),
                        tail_mass=0.05 * len(alt),
                        allowance_bp=BUDGETS[name],
                        mean_net_bp=delta.mean(),
                        cost_saved_bp=F.mean(),
                        holding_gain_bp=H.mean(),
                        es_diff_bp=es - base_es,
                        absolute_es_bp=es,
                        reference_es_bp=base_es,
                        tickets=alt.tickets.mean(),
                        reference_tickets=base.tickets.mean(),
                        etf_fills=int(alt.etf_tickets.sum()),
                        rejected=int(alt.rejected.sum()),
                        fallback_windows=int(alt.history_fallback.sum()),
                        risk_checks=len(log),
                        infeasible=len(log) - len(good),
                        declared_action_days=int(alt.action_skip_days.sum()),
                        valuation_days=10 * len(alt),
                        peak_debt_pct=alt.alt_peak_debt_pct.max(),
                        worst_up_iv_diff_bp=alt.market_up_iv_up.max()
                        - base.market_up_iv_up.max(),
                        tracking_rms_bp=np.sqrt(np.mean(H**2)),
                        min_gain_bp=delta.min(),
                        max_gain_bp=delta.max(),
                        terminal_unmatched=int(alt.end_remaining_shares.gt(0).sum()),
                        mean_notional=alt.nominal_usd.mean(),
                        decisions_funds=int(good.fund_inventory.eq(True).sum()),
                        center_orders=int(good.is_center.eq(True).sum()),
                        edge_orders=int(good.is_edge.eq(True).sum()),
                        other_orders=int(
                            (good.is_center.eq(False) & good.is_edge.eq(False)).sum()
                        ),
                        exact_order_vectors=int(log.order_vectors.sum()),
                        nonzero_fund_vectors=int(log.nonzero_fund_vectors.sum()),
                        feasible_fund_vectors=int(log.feasible_fund_vectors.sum()),
                        positive_windows=int(delta.gt(TOL).sum()),
                    )
                    for col in (
                        "commission",
                        "equity_spread",
                        "slippage",
                        "impact",
                        "funding",
                    ):
                        row[col + "_saved_bp"] = (
                            alt[col + "_saved_bp"] - base[col + "_saved_bp"]
                        ).mean()
                    out.append(row)
                    if name == "reset":
                        primary.append(
                            pd.DataFrame(
                                dict(
                                    signal=alt.index,
                                    daily_loss_bp=-base.alt_pnl_bp.to_numpy(),
                                    alt_loss_bp=-alt.alt_pnl_bp.to_numpy(),
                                    net_gain_bp=delta.to_numpy(),
                                    **ids,
                                )
                            )
                        )
                        from portfolio_methods.structural_tail_attribution import components

                        tail.append(
                            ids | components(-base.alt_pnl_bp, -alt.alt_pnl_bp, F, H)
                        )
                        for day in alt.index:
                            remaining = alt.index != day
                            if remaining.sum():
                                removed.append(
                                    ids
                                    | dict(
                                        removed=day,
                                        net_gain_bp=delta[remaining].mean(),
                                        es_diff_bp=top_mean(-alt.alt_pnl_bp[remaining])[
                                            0
                                        ]
                                        - top_mean(-base.alt_pnl_bp[remaining])[0],
                                    )
                                )
        for length in (3, 6):
            limits.append(
                simultaneous(
                    pd.concat(primary),
                    c.rename(columns={"start": "signal"}),
                    length,
                    group_columns=[*GROUP, "reference"],
                    require_joint_coverage=True,
                ).assign(scope=scope, cohort=cohort)
            )
    for label, frame in (
        ("summary", pd.DataFrame(out)),
        ("bounds", pd.concat(limits)),
        ("tail", pd.DataFrame(tail)),
        ("leave_one", pd.DataFrame(removed)),
    ):
        write(cohort, label, frame)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=(*COHORTS, "annual2023"))
    cli.add_argument("--summary-only", action="store_true")
    args = cli.parse_args()
    if not args.summary_only and args.cohort != "annual2023":
        run(args.cohort)
    summarize(args.cohort)
