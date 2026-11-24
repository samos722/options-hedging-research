"""Check physical Gamma, the objective, and same-decision future-price invariance."""

from copy import copy
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import ndtr

from china_risk.china_renewal import CAPITAL, DATA, Renewal, physical_terms
from china_market_data.china_independent_source import CALENDAR, load
from china_preclose_pilot import intraday_window


def audit(entry, cov, p, scenes, ratio, ex, taxes):
    n = len(p.members)
    scale = np.ones_like(p.raw_prices)
    k = 1
    target = p.delta(p.preclose_prices[k, :n], k - 30 / 240)
    start_held = ex.initial(np.r_[p.delta(p.prices[0, :n], 0), 0.0, 0.0])
    held = start_held.copy()

    def order(path):
        pre = path.preclose_prices[k]
        adv = path.adv[k - 1]
        cap = np.where(path.preclose_tradable[k], 0.01 * adv / (CAPITAL * pre), 0.0)
        rule = Renewal(
            path.raw_prices[0, :n], path.sigma[:n], 30, scale, taxes, ex.rate[:n]
        )
        result = rule(k, 10, pre, held, target, cap, adv, 0.0)
        return result, rule

    wants, rule = order(p)
    changed = copy(p)
    for atr in [
        "prices",
        "buy",
        "sell",
        "adv",
        "raw_prices",
        "preclose_prices",
        "preclose_tradable",
    ]:
        setattr(changed, atr, getattr(p, atr).copy())
    changed.prices[k:] *= 1.49
    changed.raw_prices[k:] *= 0.6
    changed.adv[k:] *= 0.025
    changed.buy[k:] = ~changed.buy[k:]
    changed.sell[k:] = ~changed.sell[k:]
    changed.preclose_prices[k + 1 :] *= 1.8
    changed.preclose_tradable[k + 1 :] = ~changed.preclose_tradable[k + 1 :]
    mutated, r2 = order(changed)
    np.testing.assert_array_equal(wants, mutated)
    np.testing.assert_array_equal(rule.widths[0], r2.widths[0])
    w = np.full(n, 1 / n)
    remaining = 30 - k + 30 / 240
    spot, q, g, delta = physical_terms(
        p.raw_prices[0, :n],
        np.ones(n),
        p.preclose_prices[k, :n],
        p.sigma[:n],
        remaining,
        w,
    )
    sd = p.sigma[:n] * np.sqrt(remaining)
    eps = 1e-5

    def perturbed(delta_s):
        return ndtr(np.log((1 + delta_s) * spot / p.raw_prices[0, :n]) / sd + 0.5 * sd)

    fd = (perturbed(eps) - perturbed(-eps)) / (2 * eps * spot)
    np.testing.assert_allclose(fd, g, rtol=1e-7, atol=1e-12)
    adv = p.adv[k - 1, :n]
    linear = (0.0004 + taxes[k] / 2) * spot
    prop = ex.rate[:n] * spot
    impact = 0.2 * p.sigma[:n] * spot * np.sqrt(spot / adv)
    h0 = 0.02 * q
    anchor = rule.rows[0]["median_lambda"]
    # Independently minimize the original objective in log(h/h0); both smooth
    # segments and the exact ticket kink enter the comparison.
    errors = []
    for j in np.flatnonzero(np.isfinite(rule.widths[0])):
        b = q[j] * g[j] * spot[j] * p.sigma[j]
        v = (spot[j] * p.sigma[j]) ** 2

        def obj(x):
            h = h0[j] * np.exp(x)
            c = max(5.0, prop[j] * h) + linear[j] * h + impact[j] * h**1.5
            return b * b * c / (h * h) + anchor * v * h * h / 6

        kink = np.log(5 / prop[j] / h0[j])
        bounds = sorted([-20.0, kink, 20.0])
        candidates = [kink] + [
            minimize_scalar(
                obj, bounds=(a, b), method="bounded", options={"xatol": 1e-12}
            ).x
            for a, b in zip(bounds, bounds[1:])
        ]
        x = min(candidates, key=obj)
        h = q[j] * rule.widths[0][j]
        errors.append(abs(h / h0[j] - np.exp(x)))
        assert abs(obj(np.log(h / h0[j])) / obj(x) - 1) < 1e-12
    assert max(errors) < 2e-7
    return dict(
        start=entry["signal"],
        k=k,
        names=n,
        independent_objectives=len(errors),
        gamma_max_relative_error=np.max(abs(fd / g - 1)),
        max_width_error_in_h0=max(errors),
        unchanged_orders=int(np.count_nonzero(wants[:n] == mutated[:n])),
        unchanged_widths=n,
        first_code=p.members[0],
        first_relative_width=rule.widths[0][0],
        first_delta_gap=(target[0] - held[0]) / w[0],
        first_orders_to_center=bool(wants[0] != 0),
    )


if __name__ == "__main__":
    e, c, p, src = load(CALENDAR[0])
    row = intraday_window(e, c, p, src, True, audit)
    print(row)
    pd.DataFrame([row]).to_csv(
        DATA / "china_renewal_checks.csv", index=False, float_format="%.12g"
    )
