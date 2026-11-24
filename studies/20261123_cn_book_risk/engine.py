"""Book-level hedge decisions. Prices at the execution close enter only the fill loop."""

import sys
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.special import ndtr, ndtri

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "20261123_cn_lowvol_rotation")
)
from dynamic import fee, linear_fee, lot_order, pd_anniversary_session, weekday_target
from inputs import date_table
from simulator import NOTIONAL, contract_terms

NEW = ["net_edge", "sector_edge", "liquid_edge", "drawdown_ww"]


def calendar_inputs(z, market):
    dm = z["dm"]
    spot, sd, adv = (z[k].astype(float) for k in ("S", "sd", "adv"))
    delta, width, fix, option = contract_terms(dm, spot, sd, "anniversary")
    assert (fix < dm.shape[1]).all()
    dates = market.index.strftime("%Y%m%d").to_numpy(dtype=int)
    valid = dm > 0
    days = np.full(dm.shape, -1, dtype=np.int32)
    days[valid] = dates.searchsorted(dm[valid])
    np.testing.assert_array_equal(dates[days[valid]], dm[valid])
    first = days[0, 0]
    assert (days[:, 0] == first).all()
    due = pd_anniversary_session(market, dm[0, 0]) - first
    n_days = days.max() - first + 1
    ticks = np.full((len(dm), n_days), -1, np.int16)
    rows, ts = np.where(valid)
    ticks[rows, days[valid] - first] = ts
    # Historical schedule flag is common across quotes on a market session.
    week = np.zeros(n_days, dtype=bool)
    week[days[valid & z["mk"].astype(bool)] - first] = True
    np.testing.assert_array_equal(week[days[valid] - first], z["mk"][valid])
    off, ordinals, ann = date_table(dm)
    tau = (ann[dm[:, :1] - off] - ordinals[np.maximum(dm - off, 0)]) / 365
    scale = sd * np.sqrt(252 * np.maximum(tau, 0))
    d1 = ndtri(delta)
    marks = np.where(
        tau > 0, spot * delta - np.exp(-0.02 * tau) * ndtr(d1 - scale), 0.0
    )
    marks = np.where(
        np.arange(dm.shape[1]) >= fix[:, None],
        np.maximum(spot[np.arange(len(dm)), fix] - 1, 0)[:, None],
        marks,
    )
    gamma = (sd > 0) & (
        np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi * 252 * np.maximum(tau, 1e-10)) > 0.025
    )
    # A suspended name carries the last observable signal. Its fill flag stays zero.
    last = np.maximum.accumulate(np.maximum(ticks, 0), axis=1)
    prev = np.column_stack((last[:, 0], last[:, :-1]))
    ii = np.arange(len(dm))[:, None]
    data = np.stack(
        [
            delta[ii, prev],
            width[ii, prev],
            spot[ii, prev],
            sd[ii, prev],
            adv[ii, prev],
            spot[ii, last],
            sd[ii, last],
            adv[ii, last],
            z["lim"][ii, last],
            ticks >= 0,
            marks[ii, last] - marks[ii, prev],
        ],
        axis=2,
    )
    return (
        np.ascontiguousarray(data.transpose(1, 0, 2)),
        week,
        due,
        option,
        (spot, sd, adv, z["lim"], z["mk"], delta, width, gamma, fix, option, days),
        dates,
        first,
        ticks,
    )


def book_beta(history, ids):
    h = history[ids]
    factor = h.mean(axis=1)
    den = np.einsum("bt,bt->b", factor, factor)
    num = np.einsum("bnt,bt->bn", h, factor)
    good = (den[:, None] > 1e-15) & (np.abs(h).sum(axis=2) > 0)
    return np.clip(
        np.divide(num, den[:, None], out=np.ones_like(num), where=good), 0.25, 2.0
    )


@njit(cache=True, parallel=True)
def portfolio(ids, betas, sectors, data, week, due, option, modes):
    books, names = ids.shape
    rounded = data.shape[2] == 13
    out = np.zeros((books, len(modes), 5 if rounded else 4))
    for b in prange(books):
        ix = ids[b]
        sec = sectors[ix]
        size = np.bincount(sec, minlength=sectors.max() + 1)
        for k in range(len(modes)):
            mode = modes[k]  # 0 net, 1 sector, 2 cheapest, 3 drawdown, 4 daily control
            buckets = len(size) if mode == 1 else 1
            q = np.zeros(names)
            opened = np.zeros(names, np.bool_)
            done = np.zeros(names, np.bool_)
            dest = np.zeros(names)
            x = np.zeros(names)
            pct = np.zeros(buckets)
            residual = np.zeros(buckets)
            positive = np.zeros(buckets)
            negative = np.zeros(buckets)
            unit_cost = np.zeros(names)
            linear = 0.0
            costs, trades, closed = 0.0, 0, 0
            hedge, equity, peak, stressed = 0.0, 0.0, 0.0, False
            for day in range(1, len(week)):
                expiry = day >= due
                if mode <= 2:
                    residual[:] = 0.0
                    positive[:] = 0.0
                    negative[:] = 0.0
                for j in range(names):
                    f = data[day, ix[j]]
                    target = 0.0 if expiry else f[0]
                    if expiry or not opened[j] or mode == 4 or (mode == 3 and stressed):
                        dest[j] = target
                    else:
                        dest[j] = weekday_target(q[j], target, f[1], week[day])
                    if mode <= 2:
                        h = sec[j] if mode == 1 else 0
                        risk = (target - dest[j]) * f[2] * betas[b, j]
                        x[j] = risk
                        residual[h] += risk
                        if risk > 0:
                            positive[h] += risk
                        else:
                            negative[h] -= risk
                if mode <= 2:
                    triggered = False
                    for h in range(buckets):
                        n = size[h] if mode == 1 else names
                        pct[h] = 0.0
                        if abs(residual[h]) > 0.015 * n:
                            need = abs(residual[h]) - 0.0075 * n
                            capacity = positive[h] if residual[h] > 0 else negative[h]
                            pct[h] = min(1.0, need / capacity)
                            triggered = True
                    if triggered and mode == 2:
                        remaining = abs(residual[0]) - 0.0075 * names
                        for j in range(names):
                            f = data[day, ix[j]]
                            unit_cost[j] = (
                                fee(f[0] - dest[j], f[2], f[3], f[4]) / abs(x[j])
                                if x[j] * residual[0] > 0
                                else np.inf
                            )
                        for j in np.argsort(unit_cost, kind="mergesort"):
                            if remaining <= 0 or not np.isfinite(unit_cost[j]):
                                break
                            share = min(1.0, remaining / abs(x[j]))
                            dest[j] += share * (data[day, ix[j], 0] - dest[j])
                            remaining -= share * abs(x[j])
                    elif triggered:
                        for j in range(names):
                            h = sec[j] if mode == 1 else 0
                            if x[j] * residual[h] > 0:
                                dest[j] += pct[h] * (data[day, ix[j], 0] - dest[j])
                change = 0.0
                for j in range(names):
                    f = data[day, ix[j]]
                    if done[j] or f[9] == 0:
                        continue
                    carry = q[j] * (f[5] - f[2] - 0.02 / 252 * f[2])
                    hedge += carry
                    change += carry - f[10]
                    order = dest[j] - q[j]
                    if rounded:
                        order = lot_order(order, q[j], expiry, f[11], f[12])
                        dest[j] = q[j] + order
                    if order != 0 and not (
                        (f[8] > 0 and order > 0) or (f[8] < 0 and order < 0)
                    ):
                        c = fee(order, f[5], f[6], f[7])
                        costs += c
                        if rounded:
                            linear += linear_fee(order, f[5])
                        change -= c
                        q[j] = dest[j]
                        trades += 1
                        opened[j] = True
                    if expiry and q[j] == 0:
                        done[j] = True
                        closed += 1
                if mode == 3:
                    equity += change
                    peak = max(peak, equity)
                    drawdown = (peak - equity) / names
                    if drawdown > 0.02:
                        stressed = True
                    elif drawdown < 0.01:
                        stressed = False
                if closed == names:
                    out[b, k, 3] = day
                    break
            net = option[ix].sum() + hedge - costs
            if mode == 3 and abs(net - equity) > 1e-8:
                out[b, k, 3] = -1
            out[b, k, 0] = net * NOTIONAL
            out[b, k, 1] = costs * NOTIONAL
            out[b, k, 2] = trades
            if rounded:
                out[b, k, 4] = linear * NOTIONAL
    return out
