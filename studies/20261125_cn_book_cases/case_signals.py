"""Explain the decision available at 14:30 for the featured stock of each frozen case."""

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

import stock_paths as sp


def lots(goal, q, units):
    return sp.lot_order(goal - q, q, False, units, units)


def clock_state(z, i, t, label, before, limits):
    """Track blocked renewal orders across signal days; a suspension does not clear a retry."""
    period = int(sp.PERIOD[sp.PATHS.index(label)]) if label != "net_edge" else 0
    ticks = np.isfinite(z.close[i, :t + 1])
    offset = ticks.cumsum() - 1
    phase = int(z.phase[i])
    retry = False
    for s in np.flatnonzero(ticks[:-1] & np.isfinite(z.delta[i, :t])):
        if period < 2:
            break
        q = before[s - 1] if s else 0.0
        due = ((offset[s] + phase) % period == 0 or retry) and np.any(before[:s] != 0)
        order = lots(z.delta[i, s], q, z.units[i, s]) if due else 0.0
        retry = bool(due and order * limits[i, s] > 0)
    slot = bool(period > 1 and (offset[-1] + phase) % period == 0)
    return dict(quote_index=int(offset[-1]), period=period, phase=phase if period > 1 else np.nan,
                rotation_due=slot, retry_due=retry)


def book_risk(z, ids, t, j, positions, beta):
    q = positions[:, t - 1]
    target = z.delta[ids, t]
    valid = np.isfinite(target) & np.isfinite(z.close[ids, t])
    opened = (positions[:, :t] != 0).any(axis=1)
    weekend = z.p.week[z.ii[t]]
    width = z.width[ids, t]
    goals = np.where(opened, np.clip(q, target - width, target + width) if weekend else q, target)
    residual = np.where(valid, (target - goals) * z.mid[ids, t] * beta, 0.0)
    net = residual.sum()
    triggered = abs(net) > .015 * len(ids)
    same = residual * net > 0
    fraction = min(1., (abs(net) - .0075 * len(ids)) / np.abs(residual[same]).sum()) if triggered else 0.
    remaining = residual * np.where(same, 1 - fraction, 1.)
    if triggered:
        np.testing.assert_allclose(abs(remaining.sum()) / len(ids), .0075, rtol=0, atol=1e-12)
    goal = goals[j] + (fraction * (target[j] - goals[j]) if same[j] else 0)
    return goal, dict(beta_net_pct=100 * net / len(ids), triggered=bool(triggered), same_side=bool(same[j]),
                      risk_fill_share=fraction, stock_risk_fill_share=fraction if same[j] else 0.,
                      stock_beta=beta[j], planned_net_after_pct=100 * remaining.sum() / len(ids))


def explain(row):
    gap = row["rule_gap_delta"]
    gap_text = f"{'买入' if gap >= 0 else '卖出'}缺口{abs(gap):.3f}"
    label, weekend = row["stock_rule"], row["week_end"]
    day = "周" + "一二三四五六日"[row["weekday"]]
    if label == "net_edge":
        trigger = row["triggered"]
        prefix = (f"{day}{'查WW带' if weekend else '不查WW带'}，{gap_text}，"
                  f"全账β净额{row['beta_net_pct']:+.2f}%")
        if not trigger:
            suffix = "，未达1.5%触发线"
        elif row["same_side"]:
            suffix = f"，同向缺口补{row['risk_fill_share']:.1%}"
        else:
            suffix = "，触发1.5%线，本股反向故维持"
        return prefix + suffix
    if label == "daily":
        return f"本股按每日规则，以当时{gap_text}调回目标"
    if row["rotation_due"] or row["retry_due"]:
        clock = "上次受阻，本日重试" if row["retry_due"] else f"{row['period']}日轮换到期"
        return f"{clock}，按{gap_text}回目标"
    clock = f"{row['period']}日轮换未到" if row["period"] > 1 else ""
    if row["band_checked"]:
        band = f"{row['bandwidth_delta']:.3f}"
        action = "调至带边" if label in ("A3W", "A15W") else "调回目标"
        return (clock + "，" if clock else "") + f"{day}{'周末' if weekend and day != '周五' else ''}查带，{gap_text}" + (
            f"超过{band}，{action}" if row["band_breach"] else f"在{band}带内，维持仓位")
    return (f"{day}，{clock}且未到周末，{gap_text}留待检查" if clock else
            f"{day}未到{'周三或周末' if label == 'wedfri05' else '周末'}检查日，{gap_text}留待检查")


def one(z, item, q, limits):
    t = z.p.dates[z.ii].get_loc(pd.Timestamp(item.date))
    ids = z.books[item.group][[item.book_number - 1]]
    j, = np.flatnonzero(z.p.codes[z.valid][ids[0]] == item.code)
    i = ids[0, j]
    assert t > 0 and np.isfinite(z.mid[i, t]) and t < z.fix[i]
    unit = z.units[i, t]
    target = z.delta[i, t]
    weekend = bool(z.p.week[z.ii[t]])
    weekday = z.p.dates[z.ii[t]].weekday()
    width = z.width[i, t]
    risk = {}
    if item.stock_rule == "net_edge":
        beta = sp.book_beta(z.hist, ids)
        _, trace = sp.risk_book(ids, beta, sp.risk_inputs(z, q[:, 0], sp.prior_prices(z)),
                                z.p.week[z.ii], z.dt - z.start, True)
        path = trace[0, j]
        goal, risk = book_risk(z, ids[0], t, j, trace[0], beta[0])
    else:
        choice = sp.assignments(z, item.group, ids)[0, j]
        assert sp.PATHS[choice] == item.stock_rule
        path = q[i, choice]
    before = path[t - 1]
    assert (path[:t] != 0).any()
    clock = clock_state(z, i, t, item.stock_rule, path, limits)
    gap = target - before
    band = width if item.stock_rule in ("net_edge", "A3W", "A15W") else (
        .03 if gap >= 0 else .08) if item.stock_rule == "buy03sell08" else .05
    calendar = weekend or (item.stock_rule == "wedfri05" and weekday == 2)
    breach = abs(gap) > band
    due = clock["rotation_due"] or clock["retry_due"]
    if not risk:
        if due or item.stock_rule == "daily":
            goal = target
        elif calendar and breach:
            goal = np.clip(before, target - band, target + band) if item.stock_rule in ("A3W", "A15W") else target
        else:
            goal = before
    limit = int(limits[i, t])
    order = lots(goal, before, unit)
    blocked = limit * order > 0
    daily_before = q[i, 0, t - 1]
    daily_order = lots(target, daily_before, unit)
    daily_blocked = limit * daily_order > 0
    actual = np.array([before * unit, daily_before * unit, 0 if blocked else order * unit,
                       0 if daily_blocked else daily_order * unit])
    np.testing.assert_allclose(actual, [item.rule_before_shares, item.daily_before_shares, item.rule_trade_shares,
                                        item.daily_trade_shares], atol=1e-5, rtol=0)
    row = dict(group=item.group, case=item.case, month=z.m, book_number=item.book_number, code=item.code,
               date=item.date, stock_rule=item.stock_rule, weekday=weekday, week_end=weekend,
               target_delta=target, rule_prior_delta=before, rule_gap_delta=gap, daily_prior_delta=daily_before,
               daily_gap_delta=target-daily_before, bandwidth_delta=band, band_checked=calendar and not due,
               band_breach=bool(breach), **clock, **risk, goal_delta=goal, limit=limit,
               rule_order_shares=order * unit, rule_blocked=blocked, rule_fill_shares=actual[2],
               daily_order_shares=daily_order * unit, daily_blocked=daily_blocked, daily_fill_shares=actual[3])
    row["signal"] = explain(row)
    if blocked:
        row["signal"] += "，收盘涨跌停阻单"
    return row


def main():
    inputs = pd.read_csv(sp.HERE / "case_trades.csv", dtype={"code":str})
    panel = sp.load_panel()
    rows = []
    with threadpool_limits(limits=1, user_api="blas"):
        for month, cases in inputs.groupby("month", sort=False):
            z = sp.cohorts.prepare(panel, int(month))
            q, _ = sp.standard(z)
            limits = z.tape("limit")
            rows.extend(one(z, item, q, limits) for item in cases.itertuples())
    df = pd.DataFrame(rows)
    assert len(df) == 20 and not df.duplicated(["group", "case"]).any()
    df.to_csv(sp.HERE / "case_signals.csv", index=False, float_format="%.10g", lineterminator="\n")
    print(df[["group", "case", "signal"]].to_string(index=False))


if __name__ == "__main__":
    set_num_threads(3)
    main()
