"""Lagged regime switches, rotating sleeves and daily within-book risk priority."""

import math
import numpy as np
from numba import njit, prange

from sources import memberships
from recheck import BOOK_BP
from simulator import NOTIONAL, contract_terms
from inputs import date_table
from scipy.special import ndtri

NAMES = [
    "daily",
    "ww300",
    "partial",
    "rotate3",
    "corr_rotate",
    "gamma_rotate",
    "market_switch",
    "policy_switch",
    "stacked",
    "risk_rank",
]


@njit(cache=True)
def fee(order, price, sd, adv):
    size = abs(order) * price
    root = math.sqrt(size * NOTIONAL / adv + 1e-10)
    return size * (
        (0.0002 if order > 0 else 0.0007)
        + 0.2 * sd * root * min(1.0, root / math.sqrt(0.001))
    )


@njit(cache=True)
def lot_order(gap, holding, expiry, prior_units, live_units):
    if expiry or gap == 0.0:
        return gap
    lots = np.sign(gap) * np.floor(abs(gap) * prior_units / 100 + .5)
    lots = max(lots, -np.floor(holding * live_units / 100 + 1e-9))
    return 100 * lots / live_units


@njit(cache=True)
def linear_fee(order, price):
    return abs(order) * price * (.0002 if order > 0 else .0007)


@njit(cache=True)
def weekday_target(q, target, half, weekly):
    return min(max(q, target - half), target + half) if weekly else q


@njit(cache=True)
def separate(
    spot,
    sd,
    adv,
    limit,
    weekly,
    delta,
    width,
    gamma,
    fix,
    option,
    trade_day,
    stress,
    easing,
    band_mix=False,
    units=None,
):
    slots = 23 if band_mix else 17
    out = np.zeros((len(spot), slots, 4 if units is None else 5))
    for i in range(len(spot)):
        life = np.sum(trade_day[i] >= 0)
        for slot in range(slots):
            q, pnl, cost, count = 0.0, option[i], 0.0, 0
            linear = 0.0
            for t in range(1, life):
                day = trade_day[i, t]
                price, prior = spot[i, t], spot[i, t - 1]
                pnl += q * ((price - prior) - 0.02 / 252 * prior)
                target = 0.0 if t >= fix[i] else delta[i, t - 1]
                gap = target - q
                dest = target
                if count and t < fix[i]:
                    rotate = (day + (slot - 3)) % 3 == 0
                    if slot >= 17:
                        use_ww = (
                            (slot == 18 and stress[day - 1])
                            or (slot == 19 and easing[day - 1])
                            or (slot == 20 and gamma[i, t - 1])
                            or (
                                slot >= 21
                                and (
                                    easing[day - 1]
                                    or (
                                        stress[day - 1]
                                        and (slot == 22 or gamma[i, t - 1])
                                    )
                                )
                            )
                        )
                        if use_ww:
                            dest = weekday_target(
                                q, target, width[i, t - 1], weekly[i, t]
                            )
                        else:
                            dest = target if weekly[i, t] and abs(gap) > 0.05 else q
                    elif (
                        slot == 1
                        or (slot == 9 and not stress[day - 1])
                        or (slot == 10 and easing[day - 1])
                    ):
                        dest = weekday_target(q, target, width[i, t - 1], weekly[i, t])
                    elif slot == 2 or (slot == 10 and not easing[day - 1]):
                        dest = q + 0.5 * gap if abs(gap) <= 0.02 else target
                    elif 3 <= slot < 9:
                        if not (
                            rotate or abs(gap) > 0.05 or (slot >= 6 and gamma[i, t - 1])
                        ):
                            dest = q
                    elif slot >= 11 and not stress[day - 1]:
                        high = slot >= 14
                        rotate = (day + slot - 11) % 3 == 0
                        if not high and not gamma[i, t - 1] and easing[day - 1]:
                            dest = weekday_target(
                                q, target, width[i, t - 1], weekly[i, t]
                            )
                        elif not (high and gamma[i, t - 1]):
                            threshold = 0.02 if (high or gamma[i, t - 1]) else 0.05
                            dest = target if rotate or abs(gap) > threshold else q
                order = dest - q
                if units is not None:
                    order = lot_order(order, q, t >= fix[i], units[i,t-1], units[i,t])
                    dest = q + order
                if (limit[i, t] > 0 and order > 0) or (limit[i, t] < 0 and order < 0):
                    dest, order = q, 0.0
                if order:
                    c = fee(order, price, sd[i, t], adv[i, t])
                    pnl -= c
                    cost += c
                    if units is not None:
                        linear += linear_fee(order, price)
                    count += 1
                q = dest
                if t >= fix[i] and q == 0:
                    out[i, slot, 3] = day
                    break
            out[i, slot, 0] = pnl * NOTIONAL
            out[i, slot, 1] = cost * NOTIONAL
            out[i, slot, 2] = count
            if units is not None:
                out[i, slot, 4] = linear * NOTIONAL
    return out


@njit(cache=True, parallel=True)
def priority(ids, high, tick, spot, sd, adv, limit, delta, fix, option, day0, units=None):
    # The rank uses holdings and quotes available before the current close.
    # A missing quote can consume a slot but can never fill an order.
    books, names = ids.shape
    quota = (names + 3) // 4
    out = np.zeros((books, 4 if units is None else 5))
    for b in prange(books):
        q = np.zeros(names)
        last = np.zeros(names, np.int32)
        done = np.zeros(names, np.bool_)
        opened = np.zeros(names, np.bool_)
        score = np.zeros(names)
        risk = np.zeros(names)
        linear = 0.0
        pnl = option[ids[b]].sum()
        costs, trades, ends = 0.0, 0, 0
        for d in range(1, tick.shape[1]):
            for j in range(names):
                i, p = ids[b, j], last[j]
                # Unopened and mature contracts have unconditional orders.
                # The scheduled anniversary is known without today's close.
                if done[j] or not opened[j] or d + day0 >= fix[i]:
                    score[j] = -1.0
                else:
                    score[j] = (
                        abs(delta[i, p] - q[j])
                        * spot[i, p]
                        * sd[i, p]
                        * (1.5 if high[b, j] else 1.0)
                    )
                risk[j] = score[j]
            threshold = np.partition(risk, names - quota)[names - quota]
            free_ties = quota - np.sum(score > threshold)
            for j in range(names):
                ranked = score[j] > threshold
                if score[j] == threshold and free_ties > 0:
                    ranked = True
                    free_ties -= 1
                i = ids[b, j]
                t = tick[i, d]
                if done[j] or t < 0:
                    continue
                p = last[j]
                price, prior = spot[i, t], spot[i, p]
                pnl += q[j] * ((price - prior) - 0.02 / 252 * prior)
                expiry = d + day0 >= fix[i]
                target = 0.0 if expiry else delta[i, p]
                gap = target - q[j]
                if (expiry or not opened[j] or ranked or abs(gap) > 0.05) and not (
                    (limit[i, t] > 0 and gap > 0) or (limit[i, t] < 0 and gap < 0)
                ):
                    if units is not None:
                        gap = lot_order(gap, q[j], expiry, units[i,p], units[i,t])
                        target = q[j] + gap
                        linear += linear_fee(gap, price)
                    if gap:
                        c = fee(gap, price, sd[i, t], adv[i, t])
                        pnl -= c
                        costs += c
                        trades += 1
                        opened[j] = True
                    q[j] = target
                if expiry and q[j] == 0:
                    done[j] = True
                    ends += 1
                last[j] = t
            if ends == names:
                out[b, 3] = d + day0
                break
        out[b, 0] = pnl * NOTIONAL
        out[b, 1] = costs * NOTIONAL
        out[b, 2] = trades
        if units is not None:
            out[b, 4] = linear * NOTIONAL
    return out


def book_risk(history, ids):
    h = history[ids]
    others = h.sum(axis=1, keepdims=True) - h
    dot = np.einsum("bnt,bnt->bn", h, others)
    denom = np.sqrt(
        np.einsum("bnt,bnt->bn", h, h) * np.einsum("bnt,bnt->bn", others, others)
    )
    corr = np.divide(abs(dot), denom, out=np.zeros_like(dot), where=denom > 0)
    order = np.argsort(-corr, axis=1, kind="stable")
    high = np.zeros_like(corr, dtype=bool)
    np.put_along_axis(high, order[:, : ids.shape[1] // 2], True, axis=1)
    return high


def score(z, month, market, ids=None, band_mix=False):
    if ids is None:
        ids = next(ids for k, ids in memberships(z, month) if k == "lowvol")
    assert ids.shape[0] == 500 and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
    high = book_risk(z["history"], ids)
    unique, loc = np.unique(ids, return_inverse=True)
    loc = loc.reshape(ids.shape)
    spot, sd, adv = (z[k][unique].astype(float) for k in ("S", "sd", "adv"))
    limit, weekly, dm = (z[k][unique] for k in ("lim", "mk", "dm"))
    delta, width, fix, option = contract_terms(dm, spot, sd, "anniversary")
    assert (fix < dm.shape[1]).all(), month
    offset, days, anniv = date_table(dm)
    tau = (anniv[dm[:, 0] - offset, None] - days[np.maximum(dm - offset, 0)]) / 365.0
    gamma = (sd > 0) & (
        np.exp(-0.5 * ndtri(delta) ** 2)
        / np.sqrt(2 * np.pi * 252 * np.maximum(tau, 1e-10))
        > 0.025
    )
    ds = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    valid = dm > 0
    day = np.full(dm.shape, -1, dtype=np.int32)
    day[valid] = np.searchsorted(ds, dm[valid])
    np.testing.assert_array_equal(ds[day[valid]], dm[valid])
    assert len(set(day[:, 0])) == 1
    day0 = int(day[0, 0])
    # Use the first market session on/after the calendar anniversary, including
    # suspension days; no future resumption date informs the priority ranking.
    mat = pd_anniversary_session(market, dm[0, 0])
    known_due = np.full(len(spot), mat, np.int32)
    rows, ts = np.where(valid)
    tick = np.full((len(spot), day.max() - day0 + 1), -1, dtype=np.int16)
    tick[rows, day[rows, ts] - day0] = ts
    out = separate(
        spot,
        sd,
        adv,
        limit,
        weekly,
        delta,
        width,
        gamma,
        fix,
        option,
        day,
        market.stress.to_numpy(),
        market.easing.to_numpy(),
        band_mix,
    )
    if not (out[:, :, 3] > 0).all():
        raise ValueError(f"Unsettled rotating sleeve {month}")
    phase = np.broadcast_to(np.arange(ids.shape[1]) % 3, loc.shape)
    slots = [
        0,
        1,
        2,
        3 + phase,
        np.where(high, 0, 3 + phase),
        6 + phase,
        9,
        10,
        np.where(high, 14 + phase, 11 + phase),
    ]
    result = np.empty((500, len(NAMES) + (6 if band_mix else 0), 3))
    ends = []
    for j, s in enumerate(slots):
        array = out[loc, s]
        result[:, j] = array[:, :, :3].sum(axis=1)
        ends.append(array[:, :, 3].max())
    rank = priority(
        loc, high, tick, spot, sd, adv, limit, delta, known_due, option, day0
    )
    assert (rank[:, 3] > 0).all()
    result[:, len(NAMES) - 1] = rank[:, :3]
    if band_mix:
        # Fixed band control, then market, LPR, correlation, gamma and joint switches.
        for j, s in enumerate(
            (17, 18, 19, np.where(high, 1, 17), 20, np.where(high, 22, 21)), len(NAMES)
        ):
            array = out[loc, s]
            result[:, j] = array[:, :, :3].sum(axis=1)
            ends.append(array[:, :, 3].max())
    assert np.isfinite(result).all()
    return result, int(ds[int(max(max(ends), rank[:, 3].max()))])


def pd_anniversary_session(market, inception):
    import pandas as pd

    return market.index.searchsorted(
        pd.Timestamp(str(inception)) + pd.DateOffset(years=1)
    )
