"""Replay one physical inventory per stock and rule. Only 14:30 inputs enter order decisions."""

import math
import numpy as np
from numba import njit, prange
from rules import (
    ALL,
    END,
    FRI,
    WEDEND,
    BI0,
    BI1,
    WEDG,
    WEDS,
    BIG,
    ENDT,
    ENDH,
    EPU,
    NEVER,
    MON,
    REG,
    WW,
    MARKET,
    PERIOD,
    GRID,
    ROT,
    REGIME,
    CUM,
    LAG,
    SPLIT,
    NONE,
    SPECS,
    FUND_STOCK,
    legacy,
    intent,
    lot_order,
    fee,
    linear_fee,
)
from cohorts import N


@njit(cache=True)
def schedule(cal, t, flag, g, stress):
    dow, end, bi, epu = flag[t]
    if cal == ALL:
        return True
    if cal == NEVER:
        return False
    if cal == END:
        return end == 1
    if cal == FRI:
        return dow == 4
    if cal == WEDEND:
        return end == 1 or dow == 2
    if cal == BI0:
        return end == 1 and bi == 1
    if cal == BI1:
        return end == 1 and bi == 0
    if cal == WEDG:
        return end == 1 or (dow == 2 and g)
    if cal == WEDS:
        return end == 1 or (dow == 2 and stress)
    if cal == BIG:
        return end == 1 and (bi == 1 or g)
    if cal == ENDT:
        return end == 1 or dow == 1
    if cal == ENDH:
        return end == 1 or dow == 3
    if cal == EPU:
        return end == 1 or epu == 1
    return dow == cal - MON


@njit(cache=True)
def edge(q, target, h):
    return min(max(q, target - h), target + h)


@njit(cache=True, parallel=True)
def simulate(
    close,
    mid,
    sd,
    adv,
    lim,
    units,
    delta,
    width,
    gamma,
    high,
    d1,
    scale,
    fix,
    last,
    opt,
    phases,
    flags,
    stress,
    easing,
    market_log,
    beta,
    start,
    settings,
    traces,
):
    n, T = close.shape
    out = np.zeros((n, len(settings), 3))
    plans = np.zeros((n, len(FUND_RULE_INDEX), T))
    for i in prange(n):
        for j in range(len(settings)):
            kind, cal, buy, sell, frac, per, ph, aux = settings[j]
            phase = ph if ph >= 0 else phases[i]
            q = qa = qb = cost = linear = acc = 0.0
            opened = oa = ob = pending = False
            net = opt[i]
            prior = prev_mid = 1.0
            prev_g = 0.0
            anchor = 0
            quotes = -1
            slot = traces[j]
            last_plan = 0.0
            history = np.zeros(11)
            factor_hist = np.zeros(11)
            seen = 0
            for t in range(last[i] + 1):
                if not np.isfinite(close[i, t]):
                    if slot >= 0:
                        plans[i, slot, t] = last_plan
                    continue
                px = close[i, t]
                if quotes >= 0:
                    net += q * (px - prior - 0.02 / 252 * prior)
                quotes += 1
                prior = px
                expiry = t >= fix[i]
                if not expiry and not np.isfinite(delta[i, t]):
                    if slot >= 0:
                        plans[i, slot, t] = last_plan
                    last_plan = q * px
                    continue
                target = 0.0 if expiry else delta[i, t]
                u = units[i, t]
                gap = target - q
                due = False
                reset = not opened
                dest = target
                week = flags[t, 1] == 1
                g = high[i, t]
                w = width[i, t]
                use = schedule(cal, t, flags, g, stress[t])
                if not expiry:
                    acc += prev_g * abs(mid[i, t] - prev_mid)
                    prev_mid = mid[i, t]
                    prev_g = gamma[i, t]
                    history[seen % 11] = prev_mid
                    factor_hist[seen % 11] = market_log[t]
                if kind == NONE:
                    dest = 0.0
                elif opened and not expiry:
                    if kind == REG or kind == MARKET or kind == WW:
                        h = buy if gap >= 0 else sell
                        if kind == WW:
                            h *= w
                        if kind == MARKET:
                            use = t % int(per) == 0
                        fire = use and abs(gap) > h
                        if abs(aux) == 1 and aux * gap < 0:
                            fire = True
                        if 10 <= aux <= 30 and abs(gap) > aux / 100:
                            fire = True
                        if (aux == 101 and gap > 0.10) or (aux == 102 and gap < -0.10):
                            fire = True
                        dest = (edge(q, target, h) if frac < 0 else q + frac * gap) if fire else q
                    elif kind == PERIOD or kind == GRID:
                        due = per > 0 and ((quotes + int(phase)) % max(1, int(per)) == 0 or pending)
                        dest = (
                            target
                            if due
                            or (kind == GRID and use and abs(gap) > buy)
                            or (aux != 0 and aux * gap < 0)
                            else q
                        )
                    elif kind == ROT:
                        h = buy if buy > 0 else min(0.04, max(0.01, w))
                        h *= (
                            0.5 if aux == 2 or (aux == 1 and g) else (1.0 if t % int(per) == int(ph) else 2.0)
                        )
                        dest = target if abs(gap) > h else q
                    elif kind == REGIME:
                        s = int(aux)
                        if s >= 18:
                            ww = (
                                (s == 18 and stress[t])
                                or (s == 19 and easing[t])
                                or (s == 20 and g)
                                or (s >= 21 and (easing[t] or (stress[t] and (s == 22 or g))))
                            )
                            dest = (
                                (edge(q, target, w) if ww else (target if abs(gap) > 0.05 else q))
                                if week
                                else q
                            )
                        elif (s == 9 and not stress[t]) or (s == 10 and easing[t]):
                            dest = edge(q, target, w) if week else q
                        elif s == 2 or (s == 10 and not easing[t]):
                            dest = q + 0.5 * gap if abs(gap) <= 0.02 else target
                        elif 3 <= s <= 8:
                            dest = (
                                target
                                if (start + t + s - 3) % 3 == 0 or abs(gap) > 0.05 or (s >= 6 and g)
                                else q
                            )
                        elif s >= 11 and not stress[t]:
                            strong = s >= 14
                            if not strong and not g and easing[t]:
                                dest = edge(q, target, w) if week else q
                            elif not (strong and g):
                                dest = (
                                    target
                                    if (start + t + s - 11) % 3 == 0
                                    or abs(gap) > (0.02 if strong or g else 0.05)
                                    else q
                                )
                    elif kind == CUM:
                        dest = target if acc >= buy else q
                    elif kind == LAG:
                        reset = per == 0 and use and abs(gap) > buy
                        if not reset:
                            if per > 0:
                                k = max(0, seen - int(per)) % 11
                                old, old_factor = history[k], factor_hist[k]
                            else:
                                old, old_factor = mid[i, anchor], market_log[anchor]
                            own = math.log(mid[i, t] / old) - aux * beta[i] * (market_log[t] - old_factor)
                            dest = 0.5 * math.erfc(-(d1[i, t] - own / scale[i, t]) / math.sqrt(2.0))
                order = lot_order(dest - q, q, expiry, u, u)
                if kind == SPLIT:
                    a = intent(qa, buy, target, 0.02, oa, expiry, u, u)
                    b = intent(qb, 1 - buy, target, sell, ob, expiry, u, u)
                    order = a + b
                    if lim[i, t] * order <= 0:
                        qa += a
                        qb += b
                        oa = oa or a != 0.0
                        ob = ob or b != 0.0
                if slot >= 0:
                    # This projected quantity is observable at 14:30, before the execution constraint is known.
                    last_plan = (q + order) * (mid[i, t] if not expiry else 0.0)
                    plans[i, slot, t] = last_plan
                blocked = lim[i, t] * order > 0
                pending = due and blocked
                if not blocked and order != 0:
                    c = fee(order, px, sd[i, t], adv[i, t])
                    net -= c
                    cost += c
                    linear += linear_fee(order, px)
                    q += order
                    opened = True
                    if kind == CUM:
                        acc = 0.0
                    if kind == LAG and per == 0 and reset:
                        anchor = t
                if slot >= 0:
                    last_plan = q * px
                if expiry and abs(q) < 1e-11:
                    break
                seen += 1
            out[i, j, 0] = net * N if abs(q) < 1e-9 else np.nan
            out[i, j, 1] = cost * N
            out[i, j, 2] = linear * N
    return out, plans


FUND_RULE_INDEX = tuple(["daily", *FUND_STOCK])


def replay(z):
    p = z.p
    names = list(SPECS)
    trace = np.array([FUND_RULE_INDEX.index(k) if k in FUND_RULE_INDEX else -1 for k in names])
    flags = np.column_stack([p.dates[z.ii].dayofweek, p.week[z.ii], p.bi[z.ii], p.epu[z.ii]]).astype(np.int64)
    change = np.diff(np.log(z.mid), axis=1)
    count = np.isfinite(change).sum(axis=0)
    market_log = np.r_[0.0, np.cumsum(np.nansum(change, axis=0) / np.maximum(count, 1))]
    beta = legacy.obj.shared.betas(z.hist, z.hist.mean(axis=0))
    out, plans = simulate(
        z.close,
        z.mid,
        z.sd,
        z.adv,
        z.tape("limit"),
        z.units,
        z.delta,
        z.width,
        z.gamma,
        z.high_gamma,
        z.d1,
        z.scale,
        z.fix,
        z.last,
        z.option,
        z.phase,
        flags,
        p.stress[z.ii],
        p.easing[z.ii],
        market_log,
        beta,
        z.start + p.clock_offset,
        np.array(list(SPECS.values()), dtype=float),
        trace,
    )
    return names, out, plans
