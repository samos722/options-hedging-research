"""Couple stock-ticket deferrals and two long ETF round trips under whole-book ES."""

import argparse
from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_bands.us_guard_study import risks
from us_joint_hedge import BP
from us_joint_run import match_daily_inventory, replay
from us_tail_fee import TOL, TicketMarket, fees, project, relaxation, rules, solve
from us_risk.us_tail_fee_study import path, records

METHODS = ("daily", "band02", "ticket_es", "ticket_etf")


def joint_relaxation(m, k, info, scene, p):
    fund = slice(m.n, None)
    price = info[0][fund]
    # t_j is current ETF dollar notional normalized into portfolio bp.
    ratio = scene.p2[:, fund] / price
    proportional = m.costs.per_share / price
    half_slip = scene.half[fund] + m.costs.slippage_rate
    c1 = half_slip + proportional
    linear = ratio - 1 - c1 - ratio * half_slip - proportional
    capped = np.minimum(info[2][fund], scene.recourse.limit[:, fund].min(axis=0))
    notionals = price * BP / m.net_notional
    relaxed = replace(
        p, gain=np.column_stack([p.gain, linear]), freed=np.r_[p.freed, -1 - c1]
    )
    limits = [(0, 1)] * len(p.index) + [(0, float(v)) for v in (capped * notionals)]
    return relaxation(relaxed, p.reference_es, limits), capped, notionals


def add_funds(m, k, scene, p, y):
    fund = slice(m.n, None)
    p1 = scene.p1[0, fund]
    p2 = scene.p2[:, fund]
    args = (scene.half[fund], m.sigma[k, fund], m.adv[k - 1, fund], m.costs, m.eta)
    c1 = fees(y, p1, *args).sum()
    c2 = fees(-y, p2, *args).sum(axis=1)
    scale = BP / m.net_notional
    return replace(
        p,
        wealth=p.wealth + ((p2 - p1) @ y - c1 - c2) * scale,
        cash=p.cash - (p1 @ y + c1) * scale,
    ), (c1 + c2.mean()) * scale


def combined(m, k, info, scene, p):
    stock, audit = solve(p, 0)
    y = np.zeros(2)
    stock_value = p.wealths(stock[None, :]).mean()
    best = stock_value if not audit["infeasible"] else -np.inf
    stock_feasible = not audit["infeasible"]
    stock_lp_failed = audit["lp_infeasible"]
    best_score = (0.0, int(stock.sum()))
    initial = p.wealth.mean() - p.rate * max(-p.cash, 0.0)
    obj, capped, unit = joint_relaxation(m, k, info, scene, p)
    feasible_lp = obj.success
    upper = p.wealth.mean() - obj.fun if feasible_lp else np.nan
    cost = 0.0
    if feasible_lp and upper > best + TOL:
        n = len(p.index)
        shares = np.clip(obj.x[n : n + 2] / unit, 0.0, capped)
        choices = [
            np.unique([0.0, np.floor(v), min(c, np.ceil(v))])
            for v, c in zip(shares, capped)
        ]
        for f in product(*choices):
            if sum(f) == 0:
                continue
            trial = np.array(f)
            branch, fee = add_funds(m, k, scene, p, trial)
            skip, log = solve(branch, 0)
            if log["infeasible"]:
                continue
            value = branch.wealths(skip[None, :]).mean()
            rank = (float(trial @ unit), int(skip.sum()))
            if value > best + TOL or (abs(value - best) <= TOL and rank < best_score):
                stock, y, audit, best, cost, best_score = (
                    skip,
                    trial,
                    log,
                    value,
                    fee,
                    rank,
                )
    if np.isfinite(best) and not (feasible_lp and upper >= best - 3 * TOL):
        raise AssertionError(
            "optimistic joint relaxation failed to bound a feasible integer order"
        )
    return (
        stock,
        y,
        audit
        | dict(
            lp_infeasible=not feasible_lp,
            stock_only_feasible=stock_feasible,
            etf_relaxed_notional_bp=(
                float(obj.x[len(p.index) : len(p.index) + 2].sum())
                if feasible_lp
                else np.nan
            ),
            etf_restores_lp=stock_lp_failed and feasible_lp,
            upper_gap_bp=max(0.0, upper - best)
            if feasible_lp and np.isfinite(best)
            else np.nan,
            projected_gain_bp=(
                best - initial if np.isfinite(best) else stock_value - initial
            ),
            stock_only_increment_bp=(
                best - stock_value if stock_feasible and np.isfinite(best) else np.nan
            ),
            projected_etf_fee_bp=cost,
            projected_fee_saving_bp=audit["projected_fee_saving_bp"] - cost,
            planned_fund_shares=float(y.sum()),
            fund_selected=bool(y.any()),
        ),
    )


def rule(m, k, book, info, scene, budget, ref, daily):
    reason = (
        "history"
        if scene is None
        else "calendar"
        if not scene.allow_entry
        else "recovery"
        if not np.array_equal(book.held, ref.held)
        else "entry"
    )
    log = dict(
        stock=reason,
        overlay="close",
        infeasible=False,
        risk_checked=False,
        forecast_excess_usd=0.0,
    )
    if reason != "entry":
        return match_daily_inventory(book, ref, daily, info[2]), log
    assert not ref.held[m.n :].any() and not daily[m.n :].any()
    base = project(m, k, book, ref, daily, scene)
    selected, y, audit = combined(m, k, info, scene, base)
    q = daily.copy()
    q[base.index[selected]] = 0
    q[m.n :] = y
    assert (y <= info[2][m.n :]).all() and (y <= scene.recourse.limit[:, m.n :]).all()
    return q, log | audit | dict(
        forecast_excess_usd=(audit["selected_es_bp"] - base.reference_es)
        * m.net_notional
        / BP
    )


def file(year, label):
    ext = ".csv.gz" if label in ("windows", "decisions") else ".csv"
    return DATA / f"us_ticket_etf_{year}_{label}{ext}"


def run(year):
    known = pd.read_csv(path(year, "windows")).set_index(["start", "names", "method"])
    ws, js = [], []
    for meta, z, lots in records(year):
        if meta["status"] != "complete":
            continue
        z.block_unknown_capacity = True
        m = TicketMarket(z, lots)
        methods = rules()
        methods["ticket_etf"] = rule
        w, j, trace = replay(
            m,
            "preclose",
            debug=True,
            fallback=not m.has_history,
            method_budgets=dict.fromkeys(METHODS, 0),
            session_rules=methods,
            rejoin_methods=("ticket_es", "ticket_etf"),
        )
        w = w.merge(risks(m, j, trace), on="method", validate="one_to_one")
        for name in METHODS[:-1]:
            r = known.loc[meta["start"], meta["names"], name]
            row = w.set_index("method").loc[name]
            cols = [
                "alt_pnl_bp",
                "net_gain_bp",
                "gross_holding_gain_bp",
                "cost_saved_bp",
                "commission_bp",
                "funding_bp",
                "impact_bp",
                "tickets",
                "market_up_iv_up",
            ]
            np.testing.assert_allclose(
                row[cols].to_numpy(float), r[cols].to_numpy(float), atol=5e-8, rtol=0
            )
        ws.append(w.assign(**meta))
        js.append(j.query("method=='ticket_etf'").assign(**meta))
    for key, frames in [("windows", ws), ("decisions", js)]:
        pd.concat(frames).to_csv(
            file(year, key),
            index=False,
            float_format="%.12g",
            compression={"method": "gzip", "mtime": 0},
        )


def summarize(year):
    w = pd.read_csv(file(year, "windows"))
    j = pd.read_csv(file(year, "decisions"))
    c = pd.read_csv(path(year, "coverage")).rename(columns={"start": "signal"})
    scopes = {"verified": w}
    if year == 2019:
        scopes["strict"] = w[w.original_status.eq("complete")]
    bounds, rows = [], []
    for scope, part in scopes.items():
        pairs = []
        for n, g in part.groupby("names"):
            by = g.set_index(["method", "start"]).sort_index()
            a = by.loc["ticket_etf"]
            h = j[j.names.eq(n) & j.start.isin(a.index)]
            eligible = h[h.risk_checked.eq(True)]
            for ref in METHODS[:-1]:
                b = by.loc[ref]
                gain = a.alt_pnl_bp - b.alt_pnl_bp
                ids = dict(scope=scope, names=n, reference=ref)
                pairs.append(
                    pd.DataFrame(
                        dict(
                            signal=a.index,
                            net_gain_bp=gain.to_numpy(),
                            alt_loss_bp=-a.alt_pnl_bp.to_numpy(),
                            daily_loss_bp=-b.alt_pnl_bp.to_numpy(),
                            **ids,
                        )
                    )
                )
                rows.append(
                    ids
                    | dict(
                        windows=len(a),
                        planned=c.signal.nunique(),
                        net_gain_bp=gain.mean(),
                        es_diff_bp=top_mean(-a.alt_pnl_bp)[0]
                        - top_mean(-b.alt_pnl_bp)[0],
                        gross_gap_bp=(
                            a.gross_holding_gain_bp - b.gross_holding_gain_bp
                        ).mean(),
                        fund_pnl_gap_bp=(a.etf_gain_bp - b.etf_gain_bp).mean(),
                        stock_pnl_gap_bp=(a.stock_gain_bp - b.stock_gain_bp).mean(),
                        cost_saved_bp=(a.cost_saved_bp - b.cost_saved_bp).mean(),
                        tickets=a.tickets.mean(),
                        ref_tickets=b.tickets.mean(),
                        fund_tickets=a.etf_tickets.sum(),
                        decisions=len(eligible),
                        fund_chosen=eligible.fund_selected.sum(),
                        relaxed_fund_entries=eligible.etf_relaxed_notional_bp.gt(
                            TOL
                        ).sum(),
                        restores_lp_count=eligible.etf_restores_lp.sum(),
                        fund_repaired_sunk_risk=(
                            (eligible.stock_only_feasible.eq(False))
                            & eligible.fund_selected.eq(True)
                        ).sum(),
                        max_upper_gap_bp=eligible.upper_gap_bp.max(),
                        infeasible=eligible.infeasible.sum(),
                        final_shares_gap=a.end_remaining_shares.sum(),
                    )
                )
        for block in (3, 6):
            bounds.append(
                simultaneous(
                    pd.concat(pairs),
                    c,
                    block,
                    group_columns=["names", "reference"],
                    require_joint_coverage=True,
                ).assign(scope=scope, year=year)
            )
    pd.DataFrame(rows).assign(year=year).to_csv(
        file(year, "summary"), index=False, float_format="%.12g"
    )
    pd.concat(bounds).to_csv(file(year, "bounds"), index=False, float_format="%.12g")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("year", type=int, choices=[2019, 2021, 2025])
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        run(args.year)
    summarize(args.year)
