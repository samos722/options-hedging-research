"""Optimal center-reset widths for a locally Brownian share target and ticket costs."""

import numpy as np


def risk_price(h, exposure, minimum, per_share, linear, impact, *, midpoint=False):
    """Marginal variance price at h shares; select a subgradient at fee equality."""
    quantity_fee = per_share * h
    commission_term = np.where(quantity_fee < minimum, 2 * minimum, quantity_fee)
    if midpoint:
        commission_term = np.where(
            quantity_fee == minimum, 1.5 * minimum, commission_term
        )
    return (
        3 * exposure**2 * (commission_term + linear * h + 0.5 * impact * h**1.5) / h**4
    )


def band_widths(
    units,
    gamma,
    spot,
    sigma,
    minimum,
    per_share,
    linear,
    impact,
    multiple=1.0,
    eligible=None,
):
    """Return relative half-widths h/Q, using NaN for missing inputs, and the base lambda."""
    if not np.isfinite(multiple) or multiple <= 0:
        raise ValueError("the risk-price multiple must be positive and finite")
    fields = np.broadcast_arrays(
        *[
            np.asarray(x, float)
            for x in (units, gamma, spot, sigma, minimum, per_share, linear, impact)
        ]
    )
    if fields[0].ndim != 1:
        raise ValueError("expected a one-dimensional cross-section")
    q, g, s, vol, f, p, lcost, d = fields
    valid = np.isfinite(fields).all(axis=0) & (q > 0) & (g > 0) & (s > 0) & (vol > 0)
    valid &= (f >= 0) & (p >= 0) & (lcost >= 0) & (d >= 0)
    if eligible is not None:
        valid &= np.asarray(eligible, bool)
    widths = np.full(q.shape, np.nan)
    if not valid.any():
        return widths, np.nan
    q, g, f, p, lcost, d = (x[valid] for x in (q, g, f, p, lcost, d))
    exp = q * g
    implied = risk_price(0.02 * q, exp, f, p, lcost, d, midpoint=True)
    anchor = np.median(implied)
    if anchor <= 0:
        # Free instruments can always be centered. With no positive median
        # risk price the other names use the documented daily fallback.
        widths[valid] = np.where(implied == 0, 0.0, np.nan)
        return widths, float(anchor)
    price = anchor * multiple
    a = 3 * exp**2 / price
    # Each of three marginal-cost terms is at most one third at this bound.
    high = np.maximum.reduce(
        ((6 * f * a) ** 0.25, np.cbrt(3 * (p + lcost) * a), (1.5 * d * a) ** 0.4)
    )
    low = np.zeros_like(high)
    free = high == 0
    high[free] = 1.0
    for _ in range(52):
        mid = (low + high) / 2
        wider = risk_price(mid, exp, f, p, lcost, d) > price
        low = np.where(wider, mid, low)
        high = np.where(wider, high, mid)
    widths[valid] = np.where(free, 0.0, (low + high) / (2 * q))
    return widths, float(anchor)
