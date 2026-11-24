"""Verify analytic limiting cases, split units, dated inputs and ordinary account replay."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from portfolio_methods.renewal_band import band_widths
from us_fixed_book import simulate
from us_fixed_book_checks import independent, write_example, write_historical_bundle
from us_risk.us_renewal import read, source


def math_checks():
    q = np.array([1000.0])
    g = np.array([0.04])
    s = np.array([45.0])
    vol = np.array([0.018])
    for cost, power in [
        ((1.0, 0.0, 0.0, 0.0), 0.25),
        ((0.0, 0.0, 0.04, 0.0), 1 / 3),
        ((0.0, 0.0, 0.0, 0.003), 0.4),
    ]:
        width, _ = band_widths(q, g, s, vol, *cost, multiple=4)
        np.testing.assert_allclose(width, 0.02 * 4**-power)
    # Both sides of the minimum commission threshold have different derivatives.
    width, _ = band_widths(q, g, s, vol, 0.1, 0.005, 0.02, 0.0001)
    np.testing.assert_allclose(width, 0.02)
    rng = np.random.default_rng(1123)
    q = 100 * rng.integers(1, 45, 120)
    g = rng.uniform(0.001, 0.15, 120)
    s = rng.uniform(8, 400, 120)
    vol = rng.uniform(0.004, 0.07, 120)
    f = 0.35
    p = 0.005
    lcost = s * 0.0003
    d = 0.2 * vol * s * np.sqrt(s / 3e7)
    widths, a = band_widths(q, g, s, vol, f, p, lcost, d, multiple=4)
    for j, w in enumerate(widths):

        def objective(log_width):
            h = np.exp(log_width)
            b = q[j] * g[j] * s[j] * vol[j]
            cost = max(f, p * h) + lcost[j] * h + d[j] * h**1.5
            return b * b * cost / h**2 + 4 * a * (s[j] * vol[j] * h) ** 2 / 6

        result = minimize_scalar(
            objective, bounds=(-15, 15), method="bounded", options={"xatol": 1e-12}
        )
        assert result.success
        np.testing.assert_allclose(np.exp(result.x), w * q[j], rtol=3e-7, atol=1e-6)
    ratio = 7.0
    split_width, split_price = band_widths(
        q * ratio,
        g * ratio,
        s / ratio,
        vol,
        f,
        p / ratio,
        lcost / ratio,
        d / ratio**1.5,
        multiple=4,
    )
    np.testing.assert_allclose(split_width, widths)
    np.testing.assert_allclose(a, split_price)
    # With all predicted costs zero the daily stock target is free to recenter.
    free, _ = band_widths(q, g, s, vol, 0, 0, 0, 0)
    np.testing.assert_array_equal(free, 0)
    print(
        "Verified fixed, proportional, impact, fee kink, 120 independent minimizations and stock-split units."
    )


def synthetic(root):
    path = root / "example"
    write_example(path)
    tables, _ = simulate(path, renewal_bands=True, valuation_check=True)
    independent(path, tables, center_band=True)
    orig = tables["orders"]
    tape = pd.read_csv(path / "tape.csv", dtype={"asset": str, "option_id": str})
    k = tape.date.sort_values().unique()[1]
    ix = tape.date.eq(k)
    for col in [
        "close_gamma",
        "close_delta",
        "option_bid",
        "option_ask",
        "close_bid",
        "close_ask",
        "close_mark",
    ]:
        tape.loc[ix, col] *= 0.91
    tape.to_csv(path / "tape.csv", index=False)
    new, _ = simulate(path, renewal_bands=True)

    def pick(x):
        return (
            x[x.date.astype(str).eq(k)].set_index(["method", "asset"]).requested_shares
        )

    pd.testing.assert_series_equal(pick(orig), pick(new["orders"]))
    f = tables["renewal_widths"]
    retried = new["renewal_widths"]
    pd.testing.assert_frame_equal(f.iloc[:1], retried.iloc[:1])
    tape.drop(columns=["close_gamma"]).to_csv(path / "tape.csv", index=False)
    blank, _ = simulate(path, renewal_bands=True)
    assert blank["renewal_widths"].n_valid.eq(0).all()
    np.testing.assert_allclose(
        blank["summary"].query("method=='renew_four'").net_gain_bp, 0, atol=1e-10
    )
    print(
        "Verified dated inputs, gamma fallback and independent filled-order cash ledger."
    )


def licensed(root):
    cases = [(2014, "2014-05-28", 50), (2023, "2023-01-03", 100)]
    for year, start, n in cases:
        ref = (
            read(f"{year}_windows")
            .query("start==@start and names==@n")
            .set_index("method")
        )
        meta, z, lots = next(
            v for v in source(year) if v[0]["start"] == start and v[0]["names"] == n
        )
        assert meta["status"] == "complete"
        z.block_unknown_capacity = True
        where = root / start
        write_historical_bundle(where, z, lots)
        t, _ = simulate(where, renewal_bands=True, valuation_check=True)
        got = t["summary"].set_index("method")
        fields = [
            "alt_pnl_bp",
            "daily_pnl_bp",
            "gross_holding_gain_bp",
            "net_gain_bp",
            "cost_saved_bp",
            "impact_bp",
            "tickets",
            "rejected",
        ]
        np.testing.assert_allclose(
            got[fields], ref.loc[got.index, fields], atol=1e-7, rtol=0
        )
        independent(where, t, center_band=True)
        from us_risk.us_discrete_width import read as discrete_read

        day_tables, _ = simulate(where, daily_clock_bands=True, valuation_check=True)
        day_got = day_tables["summary"].set_index("method")
        day_ref = (
            discrete_read(f"{year}_windows")
            .query("start==@start and names==@n")
            .set_index("method")
        )
        pd.testing.assert_index_equal(
            day_got.sort_index().index, day_ref.sort_index().index
        )
        np.testing.assert_allclose(
            day_got[fields], day_ref.loc[day_got.index, fields], atol=1e-7, rtol=0
        )
        independent(where, day_tables, center_band=True)
    print(
        "Matched real 50/100-name account results and cash, including the AAPL seven-for-one split."
    )


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--licensed", action="store_true")
    args = ap.parse_args()
    math_checks()
    with TemporaryDirectory() as path:
        root = Path(path)
        synthetic(root)
        if args.licensed:
            licensed(root)
