"""Sharp absolute-ES difference bounds under an explicit cap on missing paired outcomes."""

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_bands.us_band_confirm import YEARS


def upper_tail_sum(x, mass):
    return np.sort(x)[::-1] @ np.clip(mass - np.arange(len(x)), 0.0, 1.0)


def envelope(base, alt, missing, m, mass):
    """Maximize candidate ES minus baseline ES. Known losses are paired. Missing true levels are free."""
    if not 0 < mass < len(base) or int(missing) != missing or missing < 0 or len(alt) != len(base) or m < 0:
        raise ValueError(
            "expected a positive tail smaller than known sample, a missing count and a nonnegative loss cap"
        )
    # t counts how much of the unnormalized candidate tail may come from missing observations.
    splits = np.unique(
        np.r_[np.arange(missing + 1), mass - np.arange(np.ceil(mass) + 1)]
    )
    t = splits[(splits >= 0) & (splits <= min(missing, mass))]
    lines = np.array(
        [
            upper_tail_sum(alt, mass - v) - upper_tail_sum(base, mass - v) + m * v
            for v in t
        ]
    )
    best = int(np.argmax(lines))
    v = t[best]
    high = max(np.max(base), np.max(alt)) + 2 * m + 100
    low = min(np.min(base), np.min(alt)) - 2 * m - 100
    x = np.full(missing, low)
    whole = int(v)
    x[:whole] = high
    if np.isclose(v, mass, rtol=0, atol=1e-12):
        # All of the tail can be unknown; a single fractionally weighted atom completes the tail.
        x[: int(np.ceil(mass))] = high
    elif v % 1:
        k = int(round(mass - v))
        b, a = np.sort(base)[::-1], np.sort(alt)[::-1]
        floor, ceil = max(b[k], a[k] - m), min(b[k - 1], a[k - 1] - m)
        assert floor <= ceil + 1e-9
        x[whole] = (floor + ceil) / 2
    achieved = (
        upper_tail_sum(np.r_[alt, x + m], mass) - upper_tail_sum(np.r_[base, x], mass)
    ) / mass
    np.testing.assert_allclose(achieved, lines[best] / mass, rtol=0, atol=3e-10)
    return lines[best] / mass, v


def study():
    old = pd.concat(
        [pd.read_csv(DATA / f"us_band_confirm_{y}_windows.csv") for y in YEARS]
    ).query("method=='band02'")
    kmr = (
        pd.read_csv(DATA / "us_kmr_recovery_window.csv")
        .query("convention=='economic_delta' and haircut==0")
        .iloc[0]
    )
    goog = (
        pd.read_csv(DATA / "us_goog_recovery_window.csv")
        .query("coordinate=='original_stock'")
        .iloc[0]
    )
    base = np.r_[-old.daily_pnl_bp, kmr.daily_loss_bp, goog.daily_loss_ex_claim_bp]
    alt = np.r_[-old.alt_pnl_bp, kmr.alt_loss_bp, goog.alt_loss_ex_claim_bp]
    calendar = pd.concat(
        [pd.read_csv(DATA / f"us_band_confirm_{y}_coverage.csv") for y in YEARS]
    )
    formed = int(calendar.formation_status.eq("formed").sum())
    missing = formed - len(base)
    mass = 0.05 * formed
    assert missing == 3 and formed == 74
    for x in (base, alt):
        # Subtracting the true nonnegative GOOG receivable can only move its last row farther down.
        assert np.count_nonzero(x[:-1] > x[-1]) >= np.ceil(mass)
    known_net = (base - alt).sum()
    slopes = np.unique(
        np.r_[np.arange(1, missing + 1), mass - np.arange(np.ceil(mass) + 1)]
    )
    slopes = slopes[(slopes > 0) & (slopes <= missing)]
    intercepts = [
        upper_tail_sum(alt, mass - t) - upper_tail_sum(base, mass - t) for t in slopes
    ]
    risk_critical = min(-np.array(intercepts) / slopes)
    net_critical = known_net / missing
    if envelope(base, alt, missing, 0, mass)[0] > 0:
        risk_critical = np.nan
    rows = []
    for m in sorted(
        set(
            [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, net_critical]
            + ([risk_critical] if np.isfinite(risk_critical) else [])
        )
    ):
        high, t = envelope(base, alt, missing, m, mass)
        low, _ = envelope(alt, base, missing, m, mass)
        worst_net = (known_net - missing * m) / formed
        rows.append(
            dict(
                missing_abs_gain_cap_bp=m,
                observed_or_identified=len(base),
                formed=formed,
                mean_net_lower_bp=worst_net,
                mean_net_upper_bp=(known_net + missing * m) / formed,
                es_change_lower_bp=-low,
                es_change_upper_bp=high,
                worst_case_missing_tail_weight=t / mass,
                net_breakeven_cap_bp=net_critical,
                risk_breakeven_cap_bp=risk_critical,
                preserves_both_point_targets=worst_net > 1e-10 and high <= 1e-10,
            )
        )
    pd.DataFrame(rows).to_csv(
        DATA / "us_complex_missing_tail_bounds.csv", index=False, float_format="%.12g"
    )


def checks():
    rng = np.random.default_rng(20261123)
    for size, n_missing, mass in ((7, 1, 2.5), (9, 3, 3.7), (12, 3, 5.0), (8, 4, 2.5), (7, 2, 2.0), (7, 0, 0.9)):
        for m in (0.0, 0.1, 1.0, 10.0):
            for _ in range(25):
                b = rng.normal(size=size)
                a = b + rng.normal(size=size)
                worst, _ = envelope(b, a, n_missing, m, mass)
                best, _ = envelope(a, b, n_missing, m, mass)
                x = rng.normal(size=n_missing) * 5
                y = x + rng.uniform(-m, m, size=n_missing)
                actual = (
                    upper_tail_sum(np.r_[a, y], mass)
                    - upper_tail_sum(np.r_[b, x], mass)
                ) / mass
                assert -best - 1e-9 <= actual <= worst + 1e-9


if __name__ == "__main__":
    checks()
    study()
