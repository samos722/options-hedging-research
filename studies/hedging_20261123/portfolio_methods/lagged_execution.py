"""Reference order and cash kernels from the pre-prune-20261124 snapshot, used by the A-share verifier."""
import math

import numpy as np
from numba import njit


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
