"""Check the delta transport, split units, clocks and saved paired ledgers."""

from argparse import ArgumentParser
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import ndtr

from conditional_tail_policy import top_mean
from split_policy import HERE
from us_market_data.us_delta_signal import METHODS, SIGNALS, surfaces, transport


def check_transport():
    base, strike, rate, vol, tau = 92.0, 90.0, 0.03, 0.38, 0.13

    def european(spot, time):
        return (np.log(spot / strike) + (rate + vol**2 / 2) * time) / (vol * np.sqrt(time))

    z = european(base, tau)
    delta = ndtr(z)
    gamma = np.exp(-z * z / 2) / (np.sqrt(2 * np.pi) * base * vol * np.sqrt(tau))
    spot = np.array([base - 1e-4, base, base + 1e-4, 60.0, 140.0])
    s, _ = transport(delta, gamma, base, spot, strike, 1.0, delta)
    for tag in ("linear", "bounded", "bounded_clock"):
        np.testing.assert_allclose(s[tag][1], delta, atol=1e-15)
        np.testing.assert_allclose((s[tag][2] - s[tag][0]) / 2e-4, gamma, rtol=2e-8)
    np.testing.assert_allclose(s["bounded"], ndtr(european(spot, tau)), atol=5e-15)
    for u in (0.2, 0.93, 1.0):
        s, _ = transport(delta, gamma, base, spot, strike, u, delta)
        split, _ = transport(delta, 3 * gamma, base / 3, spot / 3, strike / 3, u, delta)
        for tag in SIGNALS:
            np.testing.assert_allclose(s[tag], split[tag], atol=1e-14)
        np.testing.assert_allclose(s["bounded_clock"], ndtr(european(spot, u * tau)), atol=6e-15)
    vals, valid = transport(
        [np.nan, 0.5, 0, 1, 0.3, 0.7],
        [0.1, 0.1, 0.2, 0.2, 0, 0.02],
        100,
        [100, np.nan, 101, 99, 92, 103],
        100,
        1.0,
        0.4,
    )
    np.testing.assert_array_equal(valid, [False, False, True, True, True, True])
    for method in ["linear", "bounded", "bounded_clock"]:
        np.testing.assert_allclose(vals[method][:5], [0.4, 0.4, 0.2, 0.8, 0.3])
    extreme = np.nextafter(0.0, 1.0)
    for move in [99.0, 100.0, 101.0]:
        s, _ = transport(extreme, 1.0, 100.0, move, 100.0, 1.0, extreme)
        assert all(np.isfinite(v) and 0 <= v <= 1 for v in s.values())
        if move == 100.0:
            assert s["bounded"] == s["bounded_clock"] == extreme


def check_clock():
    # Alter the same-day close and closing Greeks while keeping the 15:45 information fixed.
    m = SimpleNamespace(
        n=1,
        dates=pd.to_datetime(["2024-01-04", "2024-01-05"]),
        expiry=pd.to_datetime(["2024-02-16"]),
        stock_close=np.array([[100.0], [101.0]]),
        contracts=np.ones((2, 1)),
        strikes=np.full((2, 1), 100.0),
        regular=np.ones(2, bool),
        splits=np.ones((2, 1)),
        preclose=np.array([[np.nan], [102.0]]),
        signals={"prior": np.full((2, 1), 0.5), "preclose": np.array([[0.5], [0.52]])},
    )
    z = SimpleNamespace(
        delta=pd.DataFrame([0.5, 0.53]),
        gamma=pd.DataFrame([0.01, 0.02]),
        preclose_used=pd.DataFrame([False, True]),
    )
    before, original_close, *_ = surfaces(z, m)
    z.delta.iloc[-1, 0] = 0.95
    z.gamma.iloc[-1, 0] = 0.3
    m.stock_close[-1, 0] = 130.0
    after, new_close, *_ = surfaces(z, m)
    for sig in SIGNALS:
        np.testing.assert_array_equal(before[sig], after[sig])
        if sig != "stale":
            assert original_close[sig][-1, 0] != new_close[sig][-1, 0]


def check_ledgers(year):
    w = pd.read_csv(HERE / f"us_delta_{year}_windows.csv.gz")
    i = pd.read_csv(HERE / f"us_delta_{year}_impact.csv.gz")
    s = pd.read_csv(HERE / "us_delta_paired_summary.csv").query("year==@year")
    a = pd.read_csv(HERE / "us_delta_accuracy.csv").query("year==@year")
    key = ["start", "names", "signal", "method"]
    assert not w.duplicated(key).any()
    assert len(w) == len(w.groupby(["start", "names"])) * len(SIGNALS) * len(METHODS)
    np.testing.assert_allclose(w.gross_holding_gain_bp + w.cost_saved_bp, w.net_gain_bp, atol=2e-8)
    zero = i[i.eta.eq(0)].merge(w, on=key, validate="one_to_one", suffixes=("_stress", ""))
    assert len(zero) == len(w) and zero.verified.all()
    for col in ["daily_pnl_bp", "alt_pnl_bp", "net_gain_bp"]:
        np.testing.assert_allclose(zero[col + "_stress"], zero[col], atol=2e-8)
    guard = w.loc[w.method.eq("quantity_guard")]
    np.testing.assert_array_equal(guard.relaxed_impossible + guard.unproven_integer_failures, guard.infeasible)
    assert (guard.sunk_impossible <= guard.relaxed_impossible).all()
    assert (guard.infeasible <= guard.decisions).all()
    for row in s.itertuples():
        sample = w[(w.names == row.names) & (w.method == row.method) & (w.signal == row.signal)]
        d, b = top_mean(-sample[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T)
        np.testing.assert_allclose(
            [len(sample), sample.net_gain_bp.mean(), d, b, b - d],
            [row.windows, row.net_gain_bp, row.daily_es95_bp, row.alt_es95_bp, row.es_change_bp],
            atol=2e-8,
        )
    for _, g in a.groupby(["names", "signal"]):
        c = g.set_index("subset").observations
        assert c["all"] == c["stock_quote_and_greeks"] + c.get("fallback", 0)
        assert c["stock_quote_and_greeks"] == c.get("predicted_move_ge_0.10", 0) + c.get(
            "predicted_move_lt_0.10", 0
        )
    print(f"Checked {year}: {len(w)} terminal ledgers and {len(i)} financed impact replays.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("years", nargs="*", type=int)
    args = parser.parse_args()
    check_transport()
    check_clock()
    for year in args.years:
        check_ledgers(year)
    print("Analytic curve, causal order clock, split-unit and endpoint checks passed.")
