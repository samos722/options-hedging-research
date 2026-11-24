"""Stock hedge cash ledger and the common modeled short-call cash flow."""

import math

import numpy as np
from numba import njit
from scipy.special import ndtr

from inputs import date_table

N_SLOTS = (
    16  # daily, 0.02 daily, 0.05 weekly, WW weekly, five 5-day and seven 7-day phases
)
NOTIONAL = 3_000_000


def contract_terms(dm, spot, sd, term):
    valid = dm > 0
    age = np.arange(dm.shape[1])[None, :]
    if term == "anniversary":
        offset, day, anniversary = date_table(dm)
        current = day[np.maximum(dm - offset, 0)]
        tau = (anniversary[dm[:, 0] - offset, None] - current) / 365.0
    else:
        tau = np.broadcast_to((252 - age) / 252.0, dm.shape)
    expired = valid & (tau <= 0)
    fix = np.where(expired.any(axis=1), expired.argmax(axis=1), dm.shape[1])
    active = valid & (tau > 0)
    root_t = np.sqrt(np.where(active, tau, 1.0))
    s = np.where(active, spot, 1.0)
    sigma = np.where(active, sd * math.sqrt(252.0), 1.0)
    scale = np.maximum(sigma * root_t, 1e-14)
    d1 = (np.log(s) + (0.02 + 0.5 * sigma**2) * np.where(active, tau, 1.0)) / scale
    delta = np.where(active, ndtr(d1), 0.0)
    gamma = np.exp(-0.5 * d1**2) / (math.sqrt(2 * math.pi) * s * scale)
    width = np.cbrt(1.5 * 0.00045 * s * gamma**2 / 300.0)
    premium = s[:, 0] * delta[:, 0] - np.exp(-0.02 * tau[:, 0]) * ndtr(
        d1[:, 0] - scale[:, 0]
    )
    payoff = np.maximum(
        spot[np.arange(len(fix)), np.minimum(fix, dm.shape[1] - 1)] - 1, 0.0
    )
    return delta, width, fix, premium - payoff


@njit(cache=True)
def path_ledgers(spot, sd, adv, limit, weekly, dm, delta, width, fix, option):
    # Shape is clock (0=same, 1=next) x contract x rule/phase x metric.
    net = np.zeros((2, len(spot), N_SLOTS))
    trades = np.zeros_like(net)
    end = np.zeros((2, len(spot), N_SLOTS), np.int32)
    for i in range(len(spot)):
        life = np.sum(dm[i] > 0)
        for clock in range(2):
            for slot in range(N_SLOTS):
                q, pnl, count = 0.0, option[i], 0
                pending, opened = False, False
                for t in range(life):
                    price = spot[i, t]
                    if t:
                        prior = spot[i, t - 1]
                        pnl += q * ((price - prior) - 0.02 / 252 * prior)
                    if clock == 1 and t == 0:
                        continue
                    signal = t - clock
                    expiry = t >= fix[i]
                    target = 0.0 if expiry else delta[i, signal]
                    week = weekly[i, t]
                    due = False
                    if slot >= 4:
                        period = 5 if slot < 9 else 7
                        phase = slot - 4 if slot < 9 else slot - 9
                        due = (t + phase) % period == 0 or pending
                    new = q
                    if (
                        expiry
                        or t == 0
                        or (clock == 1 and not opened)
                        or slot == 0
                        or due
                    ):
                        new = target
                    elif slot == 1 and abs(target - q) > 0.02:
                        new = target
                    elif week:
                        if slot == 3:
                            half = width[i, signal]
                            new = min(max(q, target - half), target + half)
                        elif slot >= 2 and abs(target - q) > 0.05:
                            new = target
                    order = new - q
                    if (limit[i, t] > 0 and order > 0) or (
                        limit[i, t] < 0 and order < 0
                    ):
                        new, order = q, 0.0
                    if t:
                        pending = due and new != target
                    if order:
                        size = abs(order) * price
                        root = math.sqrt(size * NOTIONAL / adv[i, t] + 1.0e-10)
                        pnl -= size * (
                            (0.0002 if order > 0 else 0.0007)
                            + 0.2 * sd[i, t] * root * min(1.0, root / math.sqrt(0.001))
                        )
                        opened, count = True, count + 1
                    q = new
                    if expiry and q == 0.0:
                        end[clock, i, slot] = dm[i, t]
                        break
                net[clock, i, slot], trades[clock, i, slot] = pnl * NOTIONAL, count
    return net, trades, end
