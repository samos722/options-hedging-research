"""One frozen 2018 holdout score with an independent causal width/order reconstruction."""

from hashlib import sha256
from inspect import getsource
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from delta_bands import DATA
from us_joint_run import replay as original_replay
from portfolio_methods.renewal_band import band_widths, risk_price
from us_risk.us_renewal import RenewalPolicy, book
from us_risk.us_renewal_2018_source import DATES, file_receipts, source_book


def independent_width(q, gamma, spot, sigma, adv, half, capacity):
    p, f = 0.005, 0.35
    linear = spot * (half + 0.0001)
    impact = (
        0.2
        * sigma
        * spot
        * np.sqrt(np.divide(spot, adv, out=np.zeros_like(spot), where=adv > 0))
    )
    valid = (
        (capacity > 0)
        & (gamma > 0)
        & np.isfinite(gamma)
        & np.isfinite(sigma)
        & (sigma > 0)
    )
    width = np.full(len(q), np.nan)
    if not valid.any():
        return width, np.nan

    def rate(i, h, midpoint=False):
        fixed = 2 * f if h * p < f else p * h
        if midpoint and h * p == f:
            fixed = 1.5 * f
        return (
            3
            * (q[i] * gamma[i]) ** 2
            * (fixed + linear[i] * h + 0.5 * impact[i] * h**1.5)
            / h**4
        )

    ids = np.flatnonzero(valid)
    anchor = np.median([rate(i, 0.02 * q[i], True) for i in ids])
    for i in ids:
        kink = f / p
        below, above = (
            rate(i, np.nextafter(kink, -np.inf)),
            rate(i, np.nextafter(kink, np.inf)),
        )
        lam = anchor * 4
        if above <= lam <= below:
            h = kink
        else:
            lo, hi = (
                (q[i] * 1e-10, kink)
                if lam > below
                else (kink, max(1e4 * q[i], 2 * kink))
            )
            h = brentq(lambda x: rate(i, x) - lam, lo, hi, xtol=1e-12)
        width[i] = h / q[i]
    return width, anchor


def crosscheck(z, qty, ledger, features, traces):
    n = len(qty)
    q = 100 * np.asarray(qty)
    # The qualifying strict fixed calls have no changes to their multiplier/strike.
    assert not hasattr(z, "contract_counts")
    returns = pd.concat([z.history_returns[z.names], z.stock_returns.iloc[1:]])
    volume = pd.concat(
        [z.history_dollar_volume[z.names], z.stock_dollar_volume.iloc[1:]]
    )
    state = {
        key: np.floor(q * z.delta.iloc[0].to_numpy() + 0.5)
        for key in ("daily", "band02", "renew_four")
    }
    expected = {(k, rule): order for k, rule, order in traces}
    raw_features = features.set_index("date")
    rows = []
    for k in range(1, 11):
        day = z.dates[k]
        prev = z.dates[k - 1]
        # The physical source checker proves that every entry below is a real in-window NBBO.
        spot = z.stock_preclose_mid.loc[day].to_numpy()
        sigma = returns.loc[:prev].tail(20).std(ddof=1, skipna=False).to_numpy()
        adv = volume.loc[:prev].tail(20).mean(skipna=False).to_numpy()
        cap = np.floor(0.01 * adv / spot)
        cap = np.where(np.isfinite(cap) & np.isfinite(sigma), cap, 0)
        bid = z.stock_bid.loc[prev].to_numpy()
        ask = z.stock_ask.loc[prev].to_numpy()
        half = (ask - bid) / (ask + bid)
        gamma = z.gamma.loc[prev].to_numpy()
        signal = z.signal_preclose.loc[day].to_numpy()
        target = np.floor(q * signal + 0.5)
        if k < 10:
            width, anchor = independent_width(q, gamma, spot, sigma, adv, half, cap)
            f = raw_features.loc[str(day.date())]
            assert int(f.n_valid) == int(np.isfinite(width).sum()) and f.tag == "four"
            np.testing.assert_allclose(
                [f.width_p10, f.width_p50, f.width_p90],
                np.nanpercentile(width, [10, 50, 90]),
                atol=1e-10,
                rtol=1e-8,
            )
            np.testing.assert_allclose(f.anchor, anchor, atol=0, rtol=1e-10)
        else:
            width = np.zeros(n)
        for method, held in state.items():
            order = np.clip(target - held, -cap, cap)
            if k != 10 and method != "daily":
                effective = 0.02 if method == "band02" else np.nan_to_num(width)
                follow = (signal > held / q + effective) | (
                    signal < held / q - effective
                )
                order = np.where(follow, order, 0)
            actual = expected[k, method]
            np.testing.assert_array_equal(actual[:n], order)
            assert not np.any(actual[n:])
            held += order
            rows.append(
                dict(
                    date=str(day.date()),
                    k=k,
                    method=method,
                    verified_stock_orders=n,
                    submitted_tickets=int((order != 0).sum()),
                    zero_capacity=int((cap == 0).sum()),
                    proxy_updates=int(z.preclose_used.loc[day].sum()),
                )
            )
    frame = pd.DataFrame(rows)
    tot = frame.groupby("method").submitted_tickets.sum()
    for row in ledger.itertuples():
        assert tot[row.method] == row.tickets and row.rejected == 0
    return frame


def run():
    coverage = pd.read_csv(DATA / "us_renewal_2018_coverage.csv")
    assert len(coverage) == 8 and set(coverage.start) == set(DATES)
    windows, widths, checks = [], [], []
    method_hash = sha256(
        "".join(
            getsource(fn) for fn in (book, RenewalPolicy, band_widths, risk_price)
        ).encode()
    ).hexdigest()
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("score uses signed local inputs"),
    ):
        for row in coverage.itertuples():
            assert row.bundle_sha256 == file_receipts(row.start)
            if row.status != "complete":
                continue
            z, b, qty, info = source_book(row.start, row.names)
            assert info["status"] == row.status
            trace = []

            def capture(*args, **kwargs):
                w, j, t = original_replay(*args, **kwargs)
                trace.extend(t)
                return w, j, t

            with patch("us_risk.us_renewal.replay", side_effect=capture):
                w, f = book(z, qty, study_controls=False)
            assert sorted(w.method) == ["band02", "daily", "renew_four"]
            checked = crosscheck(z, qty, w, f, trace)
            meta = dict(
                start=row.start,
                terminal=row.terminal,
                names=row.names,
                method_sha256=method_hash,
            )
            full = w.set_index("method")
            frow = full.loc["band02"]
            w["net_vs_band02_bp"] = w.alt_pnl_bp - frow.alt_pnl_bp
            w["cost_saved_vs_band02_bp"] = w.cost_saved_bp - frow.cost_saved_bp
            w["holding_vs_band02_bp"] = (
                w.gross_holding_gain_bp - frow.gross_holding_gain_bp
            )
            np.testing.assert_allclose(
                w.net_vs_band02_bp,
                w.cost_saved_vs_band02_bp + w.holding_vs_band02_bp,
                atol=5e-8,
            )
            windows.append(w.assign(**meta))
            widths.append(f.assign(**meta))
            checks.append(checked.assign(**meta))
    for key, frames in (("windows", windows), ("widths", widths), ("checks", checks)):
        pd.concat(frames, ignore_index=True).to_csv(
            DATA / f"us_renewal_2018_{key}.csv", index=False, float_format="%.12g"
        )
    w = pd.concat(windows, ignore_index=True)
    summary = []
    for (n, method), g in w.groupby(["names", "method"]):
        summary.append(
            dict(
                names=n,
                method=method,
                planned=4,
                valued=len(g),
                mean_net_vs_daily_bp=g.net_gain_bp.mean(),
                mean_cost_saved_vs_daily_bp=g.cost_saved_bp.mean(),
                mean_holding_vs_daily_bp=g.gross_holding_gain_bp.mean(),
                mean_net_vs_band02_bp=g.net_vs_band02_bp.mean(),
                mean_tickets=g.tickets.mean(),
                mean_daily_tickets=g.daily_tickets.mean(),
                worst_observed_loss_bp=-g.alt_pnl_bp.min(),
                worst_start=g.loc[g.alt_pnl_bp.idxmin(), "start"],
            )
        )
    pd.DataFrame(summary).to_csv(
        DATA / "us_renewal_2018_summary.csv", index=False, float_format="%.12g"
    )
    print(
        w[w.method.eq("renew_four")][
            ["names", "start", "net_gain_bp", "net_vs_band02_bp", "alt_pnl_bp"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
