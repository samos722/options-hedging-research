"""Replay the frozen structural selection, with paired costs, tails and small-sample diagnostics."""

from argparse import ArgumentParser
from functools import partial

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_band import decide
from us_bands.us_band_attribution import attribution
from us_bands.us_guard_study import risks
from us_joint_run import replay
from us_structural import PARAMETERS, TOL, StructuralMarket, rules
from us_risk.us_structural_data import GROUP, KEY, prepare
from us_risk.us_tail_fee_study import frozen
from us_risk.us_ticket_calibration import episodes
from us_ticket_etf import file as old_etf, rule as previous

BUDGETS = {"daily": 0, "band02": 0, "ticket_etf": 0} | {
    k: v[2] for k, v in PARAMETERS.items()
}
REFERENCE = ("daily", "band02", "ticket_etf")
CORE = [*REFERENCE, "structural"]
CONTROLS = ["daily", "band02", "ticket_etf"]


def file(year, label):
    suffix = (
        ".csv.gz"
        if label in ("windows", "decisions", "episodes", "repriced")
        else ".csv"
    )
    return DATA / f"us_structural_{year}_{label}{suffix}"


def characteristics(m):
    price = m.mid[0, : m.n]
    weights = m.contracts[0] * price * 100 / m.net_notional
    known = m.codes >= 0
    groups = pd.Series(weights[known]).groupby(m.codes[known]).sum()
    valid_gamma = np.isfinite(m.gamma[0]) & (m.gamma[0] >= 0)
    gamma = (
        float((weights[valid_gamma] * price[valid_gamma]) @ m.gamma[0, valid_gamma])
        if valid_gamma.all()
        else np.nan
    )
    return dict(
        known_industry_weight=weights[known].sum(),
        largest_recognized_industry_weight=groups.max() if len(groups) else np.nan,
        recognized_industry_hhi=sum(groups**2),
        effective_names=1 / (weights @ weights),
        opening_gamma_per_notional=gamma,
        opening_delta=weights @ m.signals["prior"][0],
        opening_spot_over_strike=weights @ (price / m.strikes[0]),
        days_to_expiry=weights @ (m.expiry - m.dates[0]).days.to_numpy(),
        avg_iv=weights @ m.iv[0],
    )


def run(year):
    panels, codes = prepare(year)
    w_all, j_all, e_all, r_all = [], [], [], []
    prior = None
    if year in (2019, 2021, 2025):
        prior = pd.read_csv(old_etf(year, "windows")).set_index(
            ["start", "names", "method"]
        )
    policies = {"band02": partial(decide, width=0.02), "ticket_etf": previous} | rules()
    for meta, z, lots in panels:
        if meta["status"] != "complete":
            continue
        z.block_unknown_capacity = True
        labels = codes.loc[meta["start"]].reindex(z.names)
        assert labels.notna().all()
        m = StructuralMarket(z, lots, labels.to_numpy())
        fallback = bool(meta["shared_fallback"] or not m.has_history)
        w, j, trace = replay(
            m,
            "preclose",
            debug=True,
            fallback=fallback,
            method_budgets=BUDGETS,
            session_rules=policies,
            rejoin_methods=("ticket_etf", *PARAMETERS),
        )
        w = w.merge(risks(m, j, trace), on="method", validate="one_to_one")
        w = w.merge(attribution(m, trace, w), on="method", validate="one_to_one")
        if prior is not None:
            for ref in CONTROLS:
                row = w.set_index("method").loc[ref]
                truth = prior.loc[meta["start"], meta["names"], ref]
                fields = [
                    "daily_pnl_bp",
                    "alt_pnl_bp",
                    "net_gain_bp",
                    "cost_saved_bp",
                    "equity_spread_bp",
                    "commission_bp",
                    "funding_bp",
                    "impact_bp",
                    "tickets",
                    "rejected",
                    "market_up_iv_up",
                ]
                np.testing.assert_allclose(
                    row[fields].to_numpy(float),
                    truth[fields].to_numpy(float),
                    atol=5e-8,
                    rtol=0,
                )
        assert np.allclose(
            w.net_gain_bp, w.cost_saved_bp + w.gross_holding_gain_bp, rtol=0, atol=5e-8
        )
        ranks = j[j.method.isin(PARAMETERS) & j.risk_checked.eq(True)]
        good = ranks[~ranks.infeasible]
        if not good.empty:
            assert good.guard_floor_bp.ge(-TOL - 1e-10).all()
            assert (
                good.forecast_excess_usd * 10000 / m.net_notional
                <= good.method.map(BUDGETS) + TOL + 1e-10
            ).all()
        d = j[j.method.eq("structural")].copy()
        treatment = episodes(m, j, trace, name="structural")
        if not treatment.empty:
            treatment = treatment.merge(
                d[
                    [
                        "k",
                        "stress_market_bp",
                        "stress_industry_bp",
                        "stress_single_bp",
                        "guard_floor_bp",
                    ]
                ],
                left_on="entry",
                right_on="k",
                validate="one_to_one",
            )
            e_all.append(treatment.assign(**meta))
        r_all.append(frozen(m, trace, w, methods=CORE).assign(**meta))
        w_all.append(w.assign(**meta, **characteristics(m), fallback=fallback))
        j_all.append(j.assign(**meta))
    for label, frames in (
        ("windows", w_all),
        ("decisions", j_all),
        ("episodes", e_all),
        ("repriced", r_all),
    ):
        df = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=KEY + ["entry"])
        )
        df.to_csv(
            file(year, label),
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )
    print(year, len(w_all), "replayed configurations", flush=True)


def admission_on_same_orders(log, method):
    """Hold the chosen tickets and prior ledger fixed while adding stress families."""
    taken = log[log.chosen.eq(True) & log.infeasible.eq(False)]
    mu = taken.projected_gain_bp.to_numpy()
    floors = mu.copy()
    out = {"same_order_checks": len(mu)}
    for index, family in enumerate(("market", "industry", "single"), 1):
        floors = np.minimum(floors, taken[f"stress_{family}_bp"].to_numpy())
        mixed = (120 * mu + floors) / 121
        out[f"same_order_rejected_through_{family}"] = int(np.sum(mixed < -TOL))
        if PARAMETERS[method][1] >= index and PARAMETERS[method][0] == 1:
            assert np.all(mixed >= -TOL - 1e-10)
    return out


def summarize(year):
    windows, j, c = [
        pd.read_csv(file(year, s)) for s in ("windows", "decisions", "coverage")
    ]
    scopes = {"verified": windows}
    if year in (2019, 2023):
        scopes["strict"] = windows[windows.original_status.eq("complete")]
    summaries, limits, leave = [], [], []
    for scope, sample in scopes.items():
        primary = []
        for key, g in sample.groupby(GROUP):
            meta = dict(zip(GROUP, key))
            by = g.set_index(["method", "start"]).sort_index()
            calc = g[g.method.eq("daily")].start
            j_group = j[j.start.isin(calc)]
            for col, value in meta.items():
                j_group = j_group[j_group[col].eq(value)]
            planned = c.start.nunique()
            for method in PARAMETERS:
                a = by.loc[method]
                log = j_group[j_group.method.eq(method) & j_group.risk_checked.eq(True)]
                for ref in REFERENCE if method == "structural" else ("daily",):
                    b = by.loc[ref]
                    assert a.index.equals(b.index)
                    diff = a.alt_pnl_bp - b.alt_pnl_bp
                    alt = top_mean(-a.alt_pnl_bp)[0]
                    base = top_mean(-b.alt_pnl_bp)[0]
                    ids = meta | dict(scope=scope, method=method, reference=ref)
                    r = ids | dict(
                        **admission_on_same_orders(log, method),
                        year=year,
                        planned=planned,
                        windows=len(a),
                        tail_mass=0.05 * len(a),
                        allowance_bp=BUDGETS[method],
                        mean_net_bp=diff.mean(),
                        es_diff_bp=alt - base,
                        absolute_es_bp=alt,
                        reference_es_bp=base,
                        reference_pnl_bp=b.alt_pnl_bp.mean(),
                        min_net_bp=diff.min(),
                        min_start=diff.idxmin(),
                        positive_windows=int(diff.gt(TOL).sum()),
                        cost_saved_bp=(a.cost_saved_bp - b.cost_saved_bp).mean(),
                        holding_gain_bp=(
                            a.gross_holding_gain_bp - b.gross_holding_gain_bp
                        ).mean(),
                        stock_gain_bp=(a.stock_gain_bp - b.stock_gain_bp).mean(),
                        fund_gain_bp=(a.etf_gain_bp - b.etf_gain_bp).mean(),
                        tracking_rms_bp=np.sqrt(
                            (
                                (a.gross_holding_gain_bp - b.gross_holding_gain_bp) ** 2
                            ).mean()
                        ),
                        tickets=a.tickets.mean(),
                        ref_tickets=b.tickets.mean(),
                        fund_tickets=a.etf_tickets.sum(),
                        peak_debt_pct=a.alt_peak_debt_pct.max(),
                        worst_up_iv_diff_bp=a.market_up_iv_up.max()
                        - b.market_up_iv_up.max(),
                        decisions=len(log),
                        taken=int(log.chosen.eq(True).sum()),
                        fund_selections=int(log.fund_chosen.eq(True).sum()),
                        infeasible=int(log.infeasible.sum()),
                        lp_infeasible=int(log.lp_infeasible.sum()),
                        max_upper_gap_bp=log.upper_gap_bp.max(),
                        rejected=a.rejected.sum(),
                        fallback_windows=int(a.fallback.sum()),
                        nominal_usd=a.nominal_usd.mean(),
                        effective_names=a.effective_names.mean(),
                        industry_weight_covered=a.known_industry_weight.mean(),
                        known_industry_hhi=a.recognized_industry_hhi.mean(),
                    )
                    for col in (
                        "commission",
                        "equity_spread",
                        "slippage",
                        "impact",
                        "funding",
                    ):
                        r[col + "_saved_bp"] = (
                            a[col + "_saved_bp"] - b[col + "_saved_bp"]
                        ).mean()
                    summaries.append(r)
                    if method == "structural":
                        primary.append(
                            pd.DataFrame(
                                dict(
                                    signal=a.index,
                                    daily_loss_bp=-b.alt_pnl_bp.to_numpy(),
                                    alt_loss_bp=-a.alt_pnl_bp.to_numpy(),
                                    net_gain_bp=diff.to_numpy(),
                                    **ids,
                                )
                            )
                        )
                        for day in a.index:
                            keep = a.index != day
                            if keep.any():
                                leave.append(
                                    ids
                                    | dict(
                                        removed=day,
                                        net_gain_bp=diff[keep].mean(),
                                        es_diff_bp=top_mean(-a.loc[keep, "alt_pnl_bp"])[
                                            0
                                        ]
                                        - top_mean(-b.loc[keep, "alt_pnl_bp"])[0],
                                    )
                                )
        for block in (3, 6):
            limits.append(
                simultaneous(
                    pd.concat(primary),
                    c.rename(columns={"start": "signal"}),
                    block,
                    group_columns=GROUP + ["reference"],
                    require_joint_coverage=True,
                ).assign(scope=scope, year=year)
            )
    for label, df in [
        ("summary", pd.DataFrame(summaries)),
        ("bounds", pd.concat(limits)),
        ("leave_one", pd.DataFrame(leave)),
    ]:
        df.to_csv(file(year, label), index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=(2019, 2021, 2022, 2023, 2025))
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        run(args.year)
    summarize(args.year)
