"""Rebuild actual stock inventories for the ten fixed choices, in each book's sampled names.

Month NPZ group columns (CNY per book): price P&L when overweight, when underweight,
funding difference, linear charges saved, impact saved, daily net including option.
Per-code output sums the first two columns by code, divided by 500 books.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261125_cn_portfolio_picks"))
from check_picks import FIXED, GROUPS, LOCAL as REF, cohorts
from engine import book_beta
from families22 import autocorr
from rules import fee, linear_fee, lot_order

OUT = ROOT / "outputs" / HERE.name / "stock"
N = cohorts.N
PATHS = ("daily", "week05", "wedfri05", "buy03sell08", "period5_week0.05",
         "period10_week0.05", "A15W", "A3W")
PERIOD = np.array([1, 0, 0, 0, 5, 10, 15, 3])
ETF_GROUPS = ("small", "r100", "C03")


def load_panel():
    original = cohorts.CACHE
    try:
        cohorts.CACHE = FIXED
        return cohorts.load()
    finally:
        cohorts.CACHE = original


@njit(cache=True, parallel=True)
def positions(close, sd, adv, limit, units, delta, width, fix, last, phase, week, wed, periods):
    n, T = close.shape
    post = np.zeros((n, len(periods), T))
    charges = np.zeros((n, len(periods), 2))
    for i in prange(n):
        for k, period in enumerate(periods):
            q = 0.0
            count = -1
            opened = retry = False
            for t in range(last[i] + 1):
                post[i, k, t] = q
                if not np.isfinite(close[i, t]):
                    continue
                count += 1
                expiry = t >= fix[i]
                if not expiry and not np.isfinite(delta[i, t]):
                    continue
                target = 0.0 if expiry else delta[i, t]
                gap = target - q
                due = period > 0 and ((count + phase[i]) % period == 0 or retry)
                goal = target
                if opened and not expiry and not due:
                    if k >= 6:
                        goal = min(max(q, target - width[i, t]), target + width[i, t]) if week[t] else q
                    else:
                        band = (0.03 if gap > 0 else 0.08) if k == 3 else 0.05
                        check = week[t] or (k == 2 and wed[t])
                        goal = target if check and abs(gap) > band else q
                order = lot_order(goal - q, q, expiry, units[i, t], units[i, t])
                blocked = limit[i, t] * order > 0
                retry = due and blocked
                if order and not blocked:
                    charges[i, k, 0] += linear_fee(order, close[i, t])
                    charges[i, k, 1] += fee(order, close[i, t], sd[i, t], adv[i, t])
                    q += order
                    opened = True
                post[i, k, t] = q
                if expiry and abs(q) < 1e-11:
                    break
    return post, charges


def standard(z):
    return positions(z.close, z.sd, z.adv, z.tape("limit"), z.units, z.delta, z.width,
                     z.fix, z.last, z.phase, z.p.week[z.ii], z.p.dates[z.ii].dayofweek.to_numpy() == 2, PERIOD)


def assignments(z, group, ids):
    if group in ("small", "r100"):
        return np.full_like(ids, 6)
    if group in ("large", "highvol"):
        return np.full_like(ids, 2)
    if group in ("C04", "C08"):
        return np.full_like(ids, 5 if group == "C04" else 4)
    if group == "C03":
        factor = z.hist.mean(axis=0)
        beta = (z.hist @ factor) / (factor @ factor) if factor.any() else np.zeros(len(z.hist))
        scores = autocorr(z.hist - beta[:, None] * factor)
        ranking = np.lexsort((z.p.codes[z.valid][ids], scores[ids]), axis=1)
        mask = np.zeros_like(ids)
        np.put_along_axis(mask, ranking[:, :ids.shape[1] * 75 // 100], 7, axis=1)
        return mask
    if group in ("r50", "C02"):
        n = ids.shape[1]
        size = n * (50 if group == "r50" else 25) // 100
        rank = np.argsort(np.argsort(ids, axis=1), axis=1)
        selected = (rank + 1) * size // n > rank * size // n
        return np.where(selected, 2, 1) if group == "r50" else np.where(selected, 3, 2)
    raise ValueError(group)


def prior_prices(z):
    # Previous *available* close per stock. The archived model accrues one funding tick per quote.
    return pd.DataFrame(z.close.T).ffill().shift().T.to_numpy()


def attribution(z, q, charges, previous):
    diff = np.where(np.isfinite(z.close) & np.isfinite(previous), z.close - previous, 0)
    financing = np.where(np.isfinite(z.close) & np.isfinite(previous), -0.02 / 252 * previous, 0)
    daily_net = z.option + (q[:, 0, :-1] * (diff[:, 1:] + financing[:, 1:])).sum(axis=1) - charges[:, 0, 1]
    result = np.zeros((*q.shape[:2], 6))
    for k in range(q.shape[1]):
        gap = q[:, k, :-1] - q[:, 0, :-1]
        result[:, k, 0] = (np.maximum(gap, 0) * diff[:, 1:]).sum(axis=1)
        result[:, k, 1] = (np.minimum(gap, 0) * diff[:, 1:]).sum(axis=1)
        result[:, k, 2] = (gap * financing[:, 1:]).sum(axis=1)
        result[:, k, 3] = charges[:, 0, 0] - charges[:, k, 0]
        result[:, k, 4] = charges[:, 0, 1] - charges[:, k, 1] - result[:, k, 3]
        result[:, k, 5] = daily_net
    return result * N


def risk_inputs(z, daily, previous):
    # Use the same normalized fields as risk.tape. Omit the option-mark/drawdown and
    # correlation-history fields unused by net_edge. Input reordered for day-by-day book access.
    prior_q = np.pad(daily[:, :-1], ((0, 0), (1, 0)))
    price_diff = np.where(np.isfinite(previous), z.close - previous, 0)
    carry = np.where(np.isfinite(previous), -0.02 / 252 * previous, 0)
    return np.ascontiguousarray(np.stack([z.close, z.mid, z.delta, z.width, z.units, z.tape("limit"),
                                          z.sd, z.adv, prior_q, price_diff, carry], axis=2).transpose(1, 0, 2))


@njit(cache=True, parallel=True)
def risk_book(ids, beta, dat, week, expiry_day, record):
    B, n = ids.shape
    T = len(week)
    cash = np.zeros((B, n, 5))
    trace = np.zeros((B, n, T if record else 0))
    for b in prange(B):
        held = np.zeros(n)
        goals = np.zeros(n)
        residual = np.zeros(n)
        opened = np.zeros(n, np.bool_)
        for t in range(T):
            expiry = t >= expiry_day
            total = pos = neg = 0.0
            for j in range(n):
                i = ids[b, j]
                px, mid, tgt, width, units, lim, sd, adv, qd, move, funding = dat[t, i]
                q = held[j]
                goals[j] = q
                residual[j] = 0.0
                if not np.isfinite(px):
                    continue
                gap = q - qd
                cash[b, j, 0 if gap > 0 else 1] += gap * move
                cash[b, j, 2] += gap * funding
                if not expiry and not np.isfinite(tgt):
                    continue
                target = 0.0 if expiry else tgt
                if expiry or not opened[j]:
                    goals[j] = target
                elif week[t]:
                    goals[j] = min(max(q, target - width), target + width)
                x = 0.0 if expiry else (target - goals[j]) * mid * beta[b, j]
                residual[j] = x
                total += x
                pos += max(0.0, x)
                neg -= min(0.0, x)
            share = min(1.0, (abs(total) - 0.0075 * n) / (pos if total > 0 else neg)) if abs(total) > 0.015 * n else 0.0
            for j in range(n):
                i = ids[b, j]
                px, mid, tgt, width, units, lim, sd, adv, qd, move, funding = dat[t, i]
                if np.isfinite(px) and (expiry or np.isfinite(tgt)):
                    goal = goals[j]
                    if share and residual[j] * total > 0:
                        goal += share * (tgt - goal)
                    order = lot_order(goal - held[j], held[j], expiry, units, units)
                    if order and order * lim <= 0:
                        lin = linear_fee(order, px)
                        cash[b, j, 3] -= lin
                        cash[b, j, 4] -= fee(order, px, sd, adv) - lin
                        held[j] += order
                        opened[j] = True
                if record:
                    trace[b, j, t] = held[j]
            if expiry and np.max(np.abs(held)) < 1e-11:
                break
    return cash * N, trace


def evaluate_month(z):
    q, charges = standard(z)
    previous = prior_prices(z)
    per_contract = attribution(z, q, charges, previous)
    output = dict(codes=z.p.codes)
    with np.load(REF / f"{z.m}.npz") as ref:
        for g in GROUPS:
            ids = z.books[g]
            if g == "lowvol":
                values, _ = risk_book(ids, book_beta(z.hist, ids), risk_inputs(z, q[:, 0], previous),
                                      z.p.week[z.ii], z.dt - z.start, False)
                values[:, :, 3] += N * charges[ids, 0, 0]
                values[:, :, 4] += N * (charges[ids, 0, 1] - charges[ids, 0, 0])
                values = np.concatenate((values, per_contract[ids, 0, 5, None]), axis=2)
            else:
                values = per_contract[ids, assignments(z, g, ids)]
            totals = values.sum(axis=1)
            base, cand = ref[g].transpose(1, 0, 2)
            np.testing.assert_allclose(totals[:, 5], base[:, 0], rtol=0, atol=0.002)
            if g not in ETF_GROUPS:
                np.testing.assert_allclose(totals[:, :5].sum(axis=1), cand[:, 0] - base[:, 0], rtol=0, atol=0.002)
                np.testing.assert_allclose(totals[:, 3], base[:, 2] - cand[:, 2], rtol=0, atol=0.002)
                np.testing.assert_allclose(totals[:, 3:5].sum(axis=1), base[:, 1] - cand[:, 1], rtol=0, atol=0.002)
            by_code = np.zeros((len(z.p.codes), 2))
            for k in range(2):
                by_code[:, k] = np.bincount(z.valid[ids].ravel(), values[:, :, k].ravel(), len(z.p.codes)) / len(ids)
            np.testing.assert_allclose(by_code.sum(axis=0), totals[:, :2].mean(axis=0), rtol=0, atol=0.00001)
            output[g] = totals
            output[g + "_codes"] = by_code
    return output


def case_tape(z, group, book0):
    """One row per observable stock close; interval contributions use the position after that close."""
    ids = z.books[group][book0:book0 + 1]
    if len(ids) != 1 or book0 < 0:
        raise ValueError(book0)
    q, _ = standard(z)
    if group == "lowvol":
        _, selected = risk_book(ids, book_beta(z.hist, ids), risk_inputs(z, q[:, 0], prior_prices(z)),
                                z.p.week[z.ii], z.dt - z.start, True)
        selected = selected[0]
        labels = ["net_edge"] * ids.shape[1]
    else:
        choice = assignments(z, group, ids)[0]
        selected = q[ids[0], choice]
        labels = [PATHS[k] for k in choice]
    frames = []
    limits = z.tape("limit")
    for i, cand, label in zip(ids[0], selected, labels):
        ok = np.flatnonzero(np.isfinite(z.close[i]) & (np.arange(len(z.ii)) <= z.last[i]))
        daily = q[i, 0, ok]
        rule = cand[ok]
        dbefore = np.r_[0, daily[:-1]]
        rbefore = np.r_[0, rule[:-1]]
        unit = z.units[i, ok]
        gap = rule - daily
        factor = z.strike[i, 0]
        close = z.close[i, ok] * factor
        nxt = np.r_[close[1:], np.nan]
        dates = z.p.dates[z.ii[ok]]
        f = pd.DataFrame(dict(code=z.p.codes[z.valid[i]], date=dates, prev_date=pd.Series(dates).shift(),
                              next_date=pd.Series(dates).shift(-1), prev_close_qfq=np.r_[np.nan, close[:-1]],
                              mid_qfq=z.mid[i, ok] * factor, close_qfq=close, next_close_qfq=nxt,
                              units=unit, delta=z.delta[i, ok], daily_before_shares=dbefore * unit,
                              rule_before_shares=rbefore * unit, daily_trade_shares=(daily - dbefore) * unit,
                              rule_trade_shares=(rule - rbefore) * unit, daily_after_shares=daily * unit,
                              rule_after_shares=rule * unit, gap_shares=gap * unit, gap_value_cny=gap * N * close / factor,
                              next_stock_cny=gap * N * np.nan_to_num(nxt - close) / factor,
                              stock_rule=label, limit=limits[i, ok], expiry=ok >= z.fix[i]))
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--months", type=int, nargs="*")
    args = parser.parse_args()
    set_num_threads(args.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    with threadpool_limits(limits=1, user_api="blas"):
        for month in args.months or panel.starts:
            dest = OUT / f"{month}.npz"
            if month == 201601 or dest.exists():
                continue
            z = cohorts.prepare(panel, month)
            values = evaluate_month(z)
            temporary = dest.with_suffix(".partial.npz")
            np.savez(temporary, **values)
            temporary.replace(dest)
            print(month, flush=True)


if __name__ == "__main__":
    main()
