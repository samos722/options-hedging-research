"""Pre-close orders sized on the previous observed stock close, with anniversary liquidation."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from portfolio_methods import anniversary as av
from portfolio_methods import calendar_risk as cr
from portfolio_methods import random50_anniversary as r50
import split_policy as sp
from portfolio_methods.sector_policy import legacy_budget_draws

HERE = Path(__file__).resolve().parents[1]
FIRST_FILL, BLOCKED_BUYS, BLOCKED_SELLS, END_HOLDING, BLOCKED_OPEN = range(5)


@njit
def order(t, phase, target, holding, roll, week, limit, pending, opened, lagged, period=5):
    """Calculate the signed order prior to observing the price-limit fill flag."""
    due = (t + phase) % period == 0 or pending
    weekly = week and abs(holding - target) > 0.05
    opening = (t > 0 and not opened and not roll) if lagged else t == 0
    submit = phase == period or opening or roll or due or weekly
    if lagged and t == 0:
        submit = False
    request = target - holding if submit else 0.0
    blocked = (limit > 0 and request > 0) or (limit < 0 and request < 0)
    executed = 0.0 if blocked else request
    new_holding = target if submit and not blocked else holding
    next_pending = due and new_holding != target if t > 0 else False
    return request, executed, new_holding, next_pending, blocked


@njit
def contract_results(S, delta, sd, adv, limit, roll, mask, week_end, event, lagged=True, period=5):
    n = len(S)
    outcome = np.zeros((n, period + 1, 5))
    tracking = np.zeros((n, period + 1))
    diagnostics = np.zeros((n, period + 1, 5))
    for i in range(n):
        life = int(mask[i].sum())
        for ph in range(period + 1):
            holding, pending = 0.0, False
            first_fill = -1
            count = 0
            gross_total = fees_total = impact_total = ex_total = abs_error = 0.0
            blocked_buy = blocked_sell = blocked_open = 0
            for t in range(life):
                reset = roll[i, t] > 0
                # Liquidation is known from the contract calendar. For a live
                # contract, only the earlier observable delta may size an order.
                if reset:
                    target = 0.0
                elif lagged:
                    target = delta[i, t-1] if t > 0 else 0.0
                else:
                    target = delta[i, t]
                request, fill, new, pending, blocked = order(
                    t, ph, target, holding, reset, week_end[i, t], limit[i, t],
                    pending, first_fill >= 0, lagged, period)
                if blocked:
                    blocked_buy += request > 0
                    blocked_sell += request < 0
                    blocked_open += first_fill < 0 and request > 0
                if fill != 0:
                    count += 1
                    if first_fill < 0:
                        first_fill = t
                cash = abs(fill) * S[i, t]
                root = math.sqrt(cash * 3_000_000 / adv[i, t] + 1e-10)
                impact = cash * .2 * sd[i, t] * root * min(1., root / math.sqrt(.001))
                fees = cash * (.0002 if fill > 0 else .0007)
                gross = 0.0
                if t > 0:
                    spot0 = S[i, t-1]
                    gross = holding * (S[i, t] - spot0) - .02 / 252 * holding * spot0
                gross_total += gross
                fees_total += fees
                impact_total += impact
                if not event[i, t]:
                    ex_total += gross - fees - impact
                abs_error += abs(new - delta[i, t])
                holding = new
            outcome[i, ph, 0] = gross_total * 1e4
            outcome[i, ph, 1] = fees_total * 1e4
            outcome[i, ph, 2] = impact_total * 1e4
            outcome[i, ph, 3] = ex_total * 1e4
            outcome[i, ph, 4] = max(count - 1, 0) * 252.0 / life
            tracking[i, ph] = abs_error / life
            diagnostics[i, ph, 0] = first_fill
            diagnostics[i, ph, 1] = blocked_buy
            diagnostics[i, ph, 2] = blocked_sell
            diagnostics[i, ph, 3] = holding
            diagnostics[i, ph, 4] = blocked_open
    return outcome, tracking, diagnostics


def load_part(part):
    folder = sp.P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as z:
        windows = z["window"].astype(str)
        paths = {k: z[k] for k in sp.PATH_FIELDS}
        archived_cost = z["c0"].astype(float) * 1e4
    with np.load(folder / f"cal_{part}.npz") as z:
        dm = z["dm"]
    oldlife = paths["mask"].sum(1).astype(int)
    dates = av.date_table(dm)
    paths["delta"], paths["roll"], paths["mask"], status, _, _ = av.prepare(
        paths["S"], paths["sd"], paths["lim"], dm, oldlife, *dates)
    av.verify_delta(paths, dm, oldlife, dates)
    inputs = [paths[k] for k in sp.PATH_FIELDS]
    baseline = sp.contract_results(*inputs)
    same, same_tracking, same_diag = contract_results(*inputs, lagged=False)
    np.testing.assert_allclose(same, baseline, atol=1e-7, rtol=0)
    lagged, tracking, diagnostics = contract_results(*inputs)
    # Lagging applies the same opening and liquidation orders across phases.
    first = diagnostics[:, :, FIRST_FILL]
    assert np.all((first == -1) | (first >= 1)) and np.all(first == first[:, :1])
    labels = np.unique(windows)
    if part == "h1315":
        anchors = [sel for sel, _ in r50.books(part, windows, labels)]
    else:
        anchors = list(legacy_budget_draws(part, windows, labels))
    np.testing.assert_allclose(np.mean([archived_cost[ids].mean() for ids in anchors]), cr.budgets()[part], rtol=1e-12)
    budgets = {}
    checked = pd.read_csv(HERE / "anniversary_budgets.csv").set_index(["part", "scope"])
    cash = lagged[:, sp.DAILY, sp.FEES] + lagged[:, sp.DAILY, sp.IMPACT]
    same_cash = same[:, sp.DAILY, sp.FEES] + same[:, sp.DAILY, sp.IMPACT]
    new_cost = np.array([cash[ids].mean() for ids in anchors])
    same_cost = np.array([same_cash[ids].mean() for ids in anchors])
    for scope, keep in av.scopes(part, labels):
        np.testing.assert_allclose(same_cost[keep].mean(), checked.loc[(part, scope), "budget"], rtol=1e-12)
        budgets[scope] = new_cost[keep].mean()
    return dict(windows=windows, labels=labels, paths=paths, dm=dm, status=status,
                same=same, lagged=lagged, tracking=tracking, budgets=budgets,
                same_tracking=same_tracking, same_diagnostics=same_diag, diagnostics=diagnostics,
                control_error=float(np.abs(same - baseline).max()))


def run(part):
    data = load_part(part)
    windows, labels = data["windows"], data["labels"]
    if part == "h1315":
        export_example(data)
    rows = []
    previous = pd.read_csv(HERE / "random50_anniversary.csv").set_index(["part", "scope"])
    cohorts = []
    for all_names, phase in r50.books(part, windows, labels):
        idx = all_names[:200]
        same = sp.aggregate(data["same"][idx, phase], data["same"][idx, sp.DAILY])
        now = sp.aggregate(data["lagged"][idx, phase], data["lagged"][idx, sp.DAILY])
        for key in ("V", "Vx", "Tr", "cost_saved", "cost_daily"):
            now["same_" + key] = same[key]
        for closing, positions, traces in [("same", data["same_tracking"], data["same_diagnostics"]),
                                           ("lag", data["tracking"], data["diagnostics"])]:
            for strategy, ph in [("rule", phase), ("daily", sp.DAILY)]:
                name = closing + "_" + strategy
                now[name + "_tracking"] = positions[idx, ph].mean(1)
                diag = traces[idx, ph]
                now[name + "_blocked_buys"] = diag[:, :, BLOCKED_BUYS].mean(1)
                now[name + "_blocked_sells"] = diag[:, :, BLOCKED_SELLS].mean(1)
                now[name + "_blocked_open"] = diag[:, :, BLOCKED_OPEN].mean(1)
                first = diag[:, :, FIRST_FILL]
                now[name + "_opened_later_than_first_try"] = (first > (closing == "lag")).mean(1)
                now[name + "_never_opened"] = (first < 0).mean(1)
                now[name + "_open_names"] = (diag[:, :, END_HOLDING] != 0).sum(1)
        cohorts.append(now)
    saved = {k: np.stack([r[k] for r in cohorts]) for k in cohorts[0]}
    for scope, keep in av.scopes(part, labels):
        s = {k: v[keep] for k, v in saved.items()}
        old = previous.loc[(part, scope)]
        for key in ["V", "Vx", "Tr", "cost_saved", "cost_daily"]:
            np.testing.assert_allclose(s["same_" + key].mean(), old["mean_" + key], rtol=1e-12)
        np.testing.assert_allclose(cr.tail(s["same_V"]), old.ES, rtol=1e-12)
        np.testing.assert_allclose(cr.tail(s["same_Vx"]), old.ESx, rtol=1e-12)
        budget = data["budgets"][scope]
        row = sp.summarize("r50", part, 0, scope, s, labels[keep], budget)
        row.update(same_budget=old.budget, same_ES=old.ES, same_ESx=old.ESx,
                   same_control_max_contract_error=data["control_error"])
        if part in cr.STRESS:
            av.independently_check_stress(s, labels[keep], budget, row)
        rows.append(row)
        print(part, scope, {k: round(row[k], 5) for k in ("mean_V", "ES", "ESx", "budget", "mean_Tr")}, flush=True)
    return rows


def export_example(data):
    """Trace a previously audited blocked-opening contract from the May 2015 cohort."""
    meta = pd.read_csv(sp.P3 / "dl9_callH1315_real_meta.csv", dtype={"code": str})
    idx, = meta.index[meta.code.eq("000938") & meta.window.eq("2015-05")]
    assert np.array_equal(meta.window, data["windows"])
    quote = {k: value[idx] for k, value in data["paths"].items()}
    dates = data["dm"][idx]
    life = int(quote["mask"].sum())
    rows = []
    for ph in [0, sp.DAILY]:
        holding, pending, opened = 0., False, False
        trace = []
        for t in range(life):
            reset = bool(quote["roll"][t])
            target = 0. if t == 0 or reset else quote["delta"][t-1]
            request, fill, after, pending, blocked = order(
                t, ph, target, holding, reset, quote["mk"][t], quote["lim"][t],
                pending, opened, True)
            opened |= fill != 0
            spot = quote["S"][t]
            gross = 0. if t == 0 else holding * (spot - quote["S"][t-1] * (1 + .02/252))
            notional = abs(fill) * spot
            part_root = np.sqrt(notional * 3e6 / quote["adv"][t] + 1e-10)
            impact = notional * .2 * quote["sd"][t] * part_root * min(1., part_root / np.sqrt(.001))
            fees = notional * (.0002 if fill > 0 else .0007)
            trace.append(dict(code="000938", rule="daily" if ph == sp.DAILY else "N5_phase0",
                              bar=t, fill_date=dates[t], delta_source_date=str(dates[t-1]) if t and not reset else "",
                              expiry_close=reset, prior_holding=holding, known_target=target,
                              order_change=request, closing_limit=int(quote["lim"][t]), blocked=blocked,
                              filled_change=fill, after_holding=after, realized_close_delta=quote["delta"][t],
                              gross_bp=gross*1e4, fees_bp=fees*1e4, impact_bp=impact*1e4))
            holding = after
        records = pd.DataFrame(trace)
        np.testing.assert_allclose(records[["gross_bp", "fees_bp", "impact_bp"]].sum(),
                                   data["lagged"][idx, ph, :3], atol=1e-7, rtol=0)
        first_trade = int(data["diagnostics"][idx, ph, FIRST_FILL])
        rows.extend(records.loc[(records.bar <= first_trade + 2) | records.expiry_close].to_dict("records"))
    pd.DataFrame(rows).to_csv(HERE / "lagged_order_ledger.csv", index=False)


def check_orders():
    # Day-zero strike is unknown in advance. Day 1 opening buy is blocked,
    # day 2 retries with yesterday's target; a later downward limit blocks a
    # requested sale. Changing today's delta cannot affect today's request.
    delta = np.array([.55, .65, .27, .39, .81, .63, .0, .0])
    limits = np.array([0, 1, 0, -1, 0, 0, -1, 0])
    def replay(targets, phase, week):
        pending, opened, holding = False, False, 0.
        holdings, requests = [], []
        for t in range(len(targets)):
            tgt = 0. if t == 0 or t >= 6 else targets[t-1]
            req, fill, holding, pending, _ = order(t, phase, tgt, holding, t >= 6, week[t],
                                                   limits[t], pending, opened, True)
            opened |= fill != 0
            holdings.append(holding)
            requests.append(req)
        return np.array(requests), np.array(holdings)
    week = [False, False, False, True, False, False, False, True]
    for phase in range(6):
        requests, held = replay(delta, phase, week)
        np.testing.assert_allclose(held[[0, 1, 2, 3, 7]], [0., 0., .65, .65, 0.])
        assert requests[1] > 0 and requests[3] < 0 and requests[6] < 0
        for t in range(len(delta)):
            changed = delta.copy()
            changed[t:] = .99
            req, _ = replay(changed, phase, week)
            assert req[t] == requests[t]


if __name__ == "__main__":
    check_orders()
    all_rows = [r for part in sp.PARTS for r in run(part)]
    pd.DataFrame(all_rows).to_csv(HERE / "lagged_execution.csv", index=False)
