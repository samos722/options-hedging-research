"""Replay and report the preregistered US whole-ticket experiment on signed inputs."""

import argparse
from copy import copy
from dataclasses import replace

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous
from us_bands.us_band_attribution import attribution
from us_bands.us_band_close_2021 import repair_quotes
from us_bands.us_band_contract_2021 import repair_contract
from us_bands.us_guard_study import risks
from us_joint_hedge import BP
from us_joint_run import Account, replay
from us_market_data.us_long_pool import dates_for, starts
from us_market_data.us_long_validation import load, sized
from us_tail_fee import BUDGETS, TicketMarket, rules
from us_risk.us_ticket_calibration import episodes, summarize as calibration_summary

METHODS = {"daily": 0, "band02": 0} | BUDGETS


def records(year):
    if year == 2019:
        from us_risk.us_tail_fee_source_2019 import load_book, ready

        for day in starts(year):
            if not ready(day):
                raise FileNotFoundError(f"unverified scheduled source {day}")
            for n in (50, 100):
                meta = dict(start=day, names=n, terminal=dates_for(day)[0][-1])
                z, _, lots, status = load_book(day, n)
                original = status
                if z is not None and status != "complete":
                    z, _, lots, status = load_book(day, n, supplemental=True)
                yield meta | dict(status=status, original_status=original), z, lots
        return
    c = pd.read_csv(HERE / f"us_long_{year}_preclose_coverage.csv")
    repaired = (
        None
        if year != 2021
        else pd.read_csv(DATA / "us_band_recovery_2021_coverage.csv").set_index(
            ["start", "names"]
        )
    )
    for row in c.itertuples():
        meta = dict(
            start=row.start,
            names=row.names,
            terminal=row.terminal,
            original_status=row.status,
        )
        if repaired is None:
            status = (
                "complete"
                if row.status == "complete" and row.oi_10pct == "formed"
                else row.status
            )
            if row.status == "complete" and row.oi_10pct != "formed":
                status = str(row.oi_10pct)
        else:
            src = repaired.loc[row.start, row.names]
            status = "complete" if src.reason == "verified" else src.reason
        if status != "complete":
            yield meta | dict(status=status), None, None
            continue
        z, b = load(row.start, row.names, "preclose")
        if "quote_activity" in row.status:
            evidence = repair_quotes(z, b)
            assert evidence and all(x["use"] != "unresolved" for x in evidence)
        if "contract_or_row" in row.status or "stock_factor_change" in row.status:
            z = repair_contract(z, b)
            assert z.contract_recovery == "verified_standard_adjustment"
        np.testing.assert_allclose(
            z.stock_close, z.om_stock_close, atol=0.01000001, rtol=0
        )
        assert z.preclose_ready and z.etf_preclose_ready
        _, lots, formed = next(a for a in sized(z, b) if a[0] == "oi_10pct")
        assert formed == "formed"
        yield meta | dict(status=status), z, lots


def frozen(m, trace, windows, methods=METHODS):
    by_day = {(k, method): q for k, method, q in trace}
    rows = []
    for eta, minimum in [(0.0, 0.35), (0.2, 0.35), (0.5, 0.35), (0.2, 0.0)]:
        other = copy(m)
        other.eta = eta
        other.costs = replace(m.costs, minimum=minimum)
        books = {method: Account(other) for method in methods}
        for k in range(1, len(m.dates)):
            for method, book in books.items():
                book.held *= m.splits[k]
                book.record(other, k, by_day[k, method])
        daily = books["daily"]
        for method, b in books.items():
            scale = BP / m.net_notional
            net = (b.pnl - daily.pnl) * scale
            if eta == m.eta and minimum == m.costs.minimum:
                row = windows.set_index("method").loc[method]
                np.testing.assert_allclose(
                    [b.pnl * scale, net], [row.alt_pnl_bp, row.net_gain_bp], atol=3e-8
                )
            rows.append(
                dict(
                    method=method,
                    eta=eta,
                    minimum=minimum,
                    alt_pnl_bp=b.pnl * scale,
                    daily_pnl_bp=daily.pnl * scale,
                    net_gain_bp=net,
                    commission_bp=b.cost["commission"] * scale,
                    funding_bp=b.cost["funding"] * scale,
                    cost_saved_bp=sum(daily.cost[c] - b.cost[c] for c in b.cost)
                    * scale,
                )
            )
    return pd.DataFrame(rows)


def path(year, key):
    suffix = (
        ".csv.gz" if key in ("windows", "decisions", "repriced", "episodes") else ".csv"
    )
    return DATA / f"us_tail_fee_{year}_{key}{suffix}"


def replay_year(year):
    coverage, windows, events, prices, forecasts = [], [], [], [], []
    for meta, z, lots in records(year):
        meta["year"] = year
        coverage.append(meta.copy())
        if meta["status"] != "complete":
            continue
        z.block_unknown_capacity = True
        m = TicketMarket(z, lots)
        w, j, trace = replay(
            m,
            "preclose",
            debug=True,
            fallback=not m.has_history,
            method_budgets=METHODS,
            session_rules=rules(),
            rejoin_methods=tuple(BUDGETS),
        )
        w = w.merge(attribution(m, trace, w), on="method", validate="one_to_one")
        w = w.merge(risks(m, j, trace), on="method", validate="one_to_one")
        order = {(k, name): q for k, name, q in trace}
        for k in range(1, len(m.dates)):
            for name in METHODS:
                assert not order[k, name][~m.observed(k)].any()
        for k in range(1, len(m.dates)):
            j.loc[j.k.eq(k), "missing_capacity_assets"] = np.count_nonzero(
                ~m.observed(k)
            )
        j["actual_stock_tickets"] = [
            np.count_nonzero(order[k, method][: m.n] * m.tradeable[k, : m.n])
            for k, method in zip(j.k, j.method)
        ]
        assert w.etf_tickets.eq(0).all()
        assert (
            w.net_gain_bp - w.cost_saved_bp - w.gross_holding_gain_bp
        ).abs().max() < 5e-8
        info = meta | dict(fallback=not m.has_history)
        forecasts.append(episodes(m, j, trace).assign(**info))
        windows.append(w.assign(**info))
        events.append(j.assign(**info))
        prices.append(frozen(m, trace, w).assign(**info))
    for label, frame in [
        ("coverage", pd.DataFrame(coverage)),
        ("episodes", pd.concat(forecasts)),
        ("windows", pd.concat(windows)),
        ("decisions", pd.concat(events)),
        ("repriced", pd.concat(prices)),
    ]:
        frame.to_csv(
            path(year, label),
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0}
            if str(path(year, label)).endswith(".gz")
            else None,
        )
    print(year, "complete", len(windows), "of", len(coverage), flush=True)


def summarize(year):
    w, j, c, s = (
        pd.read_csv(path(year, key))
        for key in ("windows", "decisions", "coverage", "repriced")
    )
    # 2019 primary is the original strict-source population. Restored contracts additionally shown.
    scopes = (
        {"strict": w.original_status.eq("complete"), "verified": w.method.notna()}
        if year == 2019
        else {"verified": w.method.notna()}
    )
    out, limits, omissions, reprice = [], [], [], []
    for scope, mask in scopes.items():
        g = w.loc[mask]
        compares = []
        for n, book in g.groupby("names"):
            by = book.set_index(["method", "start"]).sort_index()
            for ref in ("daily", "band02"):
                base = by.loc[ref].sort_index()
                for method, budget in BUDGETS.items():
                    a = by.loc[method].sort_index()
                    assert a.index.equals(base.index)
                    gain = a.alt_pnl_bp - base.alt_pnl_bp
                    avg = a.select_dtypes("number").mean()
                    risk = top_mean(-a.alt_pnl_bp)[0] - top_mean(-base.alt_pnl_bp)[0]
                    paired = pd.DataFrame(
                        dict(
                            signal=a.index,
                            net_gain_bp=gain.to_numpy(),
                            daily_loss_bp=-base.alt_pnl_bp.to_numpy(),
                            alt_loss_bp=-a.alt_pnl_bp.to_numpy(),
                            names=n,
                            reference=ref,
                        )
                    )
                    if budget == 0:
                        compares.append(paired)
                    decision = j[
                        j.names.eq(n) & j.method.eq(method) & j.start.isin(a.index)
                    ]
                    activity = decision[decision.risk_checked.eq(True)]
                    ids = dict(
                        scope=scope,
                        names=n,
                        reference=ref,
                        method=method,
                        allowance_bp=budget,
                    )
                    costs = [key for key in a if key.endswith("_saved_bp")]
                    row = ids | dict(
                        windows=len(a),
                        planned=c.start.nunique(),
                        mean_net_bp=gain.mean(),
                        es_diff_bp=risk,
                        absolute_es_bp=top_mean(-a.alt_pnl_bp)[0],
                        reference_es_bp=top_mean(-base.alt_pnl_bp)[0],
                        avg_tickets=avg.tickets,
                        ref_tickets=base.tickets.mean(),
                        tracking_rms_bp=np.sqrt(
                            np.mean(
                                (a.gross_holding_gain_bp - base.gross_holding_gain_bp)
                                ** 2
                            )
                        ),
                        holding_gain_bp=(
                            a.gross_holding_gain_bp - base.gross_holding_gain_bp
                        ).mean(),
                        candidate_peak_debt_pct=a.alt_peak_debt_pct.max(),
                        max_up_iv_stress_diff_bp=a.market_up_iv_up.max()
                        - base.market_up_iv_up.max(),
                        decisions=len(activity),
                        infeasible=int(activity.infeasible.sum()),
                        eligible=int(activity.eligible.sum()),
                        skipped=int(activity.skipped.sum()),
                        missing_asset_days=int(decision.missing_capacity_assets.sum()),
                        rejoin_sessions=int(decision.stock.eq("recovery").sum()),
                        lp_infeasible=int(activity.lp_infeasible.sum()),
                        max_relaxation_gap_bp=activity.upper_gap_bp.max(),
                        worst_gain_bp=gain.min(),
                        worst_start=gain.idxmin(),
                    )
                    # The risk-factor projection uses raw joint returns known at inception.
                    # Policy never holds a stock gap in missing-history fallback windows.
                    paired_factor = a.factor_holding_bp - base.factor_holding_bp
                    paired_residual = a.residual_holding_bp - base.residual_holding_bp
                    measured = paired_factor.notna()
                    row.update(
                        factor_history_windows=int(measured.sum()),
                        factor_gain_bp=paired_factor[measured].mean(),
                        residual_gain_bp=paired_residual[measured].mean(),
                        holding_gain_on_history_bp=(
                            a.gross_holding_gain_bp - base.gross_holding_gain_bp
                        )[measured].mean(),
                    )
                    row.update({key: (a[key] - base[key]).mean() for key in costs})
                    out.append(row)
                    for day in a.index:
                        keep = a.index != day
                        omissions.append(
                            ids
                            | dict(
                                removed=day,
                                net_gain_bp=gain[keep].mean(),
                                es_diff_bp=top_mean(-a.loc[keep, "alt_pnl_bp"])[0]
                                - top_mean(-base.loc[keep, "alt_pnl_bp"])[0],
                            )
                        )
                    for (eta, minimum), group in s[
                        s.names.eq(n) & s.start.isin(a.index)
                    ].groupby(["eta", "minimum"]):
                        group = group.set_index(["method", "start"]).sort_index()
                        x, y = group.loc[method], group.loc[ref]
                        reprice.append(
                            ids
                            | dict(
                                eta=eta,
                                minimum=minimum,
                                windows=len(x),
                                net_gain_bp=(x.alt_pnl_bp - y.alt_pnl_bp).mean(),
                                es_diff_bp=top_mean(-x.alt_pnl_bp)[0]
                                - top_mean(-y.alt_pnl_bp)[0],
                                cost_saved_bp=(
                                    x.cost_saved_bp - y.cost_saved_bp
                                ).mean(),
                            )
                        )
        for block in (3, 6):
            limits.append(
                simultaneous(
                    pd.concat(compares),
                    c.rename(columns={"start": "signal"}),
                    block,
                    group_columns=["names", "reference"],
                    require_joint_coverage=True,
                ).assign(scope=scope)
            )
    for key, df in [
        ("summary", pd.DataFrame(out)),
        ("bounds", pd.concat(limits)),
        ("leave_one", pd.DataFrame(omissions)),
        ("sensitivity", pd.DataFrame(reprice)),
    ]:
        df.assign(year=year).to_csv(path(year, key), index=False, float_format="%.12g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=[2019, 2021, 2025])
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        replay_year(args.year)
    summarize(args.year)
    calibration_summary(args.year)
