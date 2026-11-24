"""Independent cash, shares, split-unit scenarios and dates for the repaired 2021 books."""

from copy import copy
from collections import defaultdict

import numpy as np
import pandas as pd

from delta_bands import DATA
from us_band import WIDTHS
from us_bands.us_band_close_2021 import repair_quotes
from us_bands.us_band_contract_2021 import repair_contract
from us_bands.us_band_recovery_2021 import METHODS, PREFIX
from us_joint_hedge import Market, call_value
from us_market_data.us_long_validation import load, sized


def independent(m, rule):
    # Account from scalar dated stock trades, option marks, and independent debt balances.
    n = m.n
    h = np.floor(100 * m.contracts[0] * m.signals["prior"][0] + 0.5)
    cash = (
        100 * m.contracts[0] @ m.option_bid[0]
        - h @ m.mid[0, :n]
        - 1.65 * m.contracts[0].sum()
    )
    base = cash + h @ m.mid[0, :n] - 100 * m.contracts[0] @ m.option_mid[0]
    fees = dict(spread=0.0, commission=0.0, slippage=0.0, funding=0.0)
    claims = defaultdict(float)
    fills, denied = 0, 0
    for k in range(1, len(m.dates)):
        h = h * m.splits[k, :n]
        current = m.signals["preclose" if m.regular[k] else "prior"][k]
        limitprice = np.where(
            np.isfinite(m.preclose[k, :n]) & m.regular[k],
            m.preclose[k, :n],
            m.mid[k - 1, :n] / m.splits[k, :n],
        )
        capacity = np.floor(0.01 * m.adv[k - 1, :n] / limitprice)
        want = np.floor(current * 100 * m.contracts[k] + 0.5) - h
        order = np.clip(want, -capacity, capacity)
        if k != len(m.dates) - 1:
            if rule == "alternate" and k % 2:
                order[:] = 0
            elif rule in WIDTHS:
                current_hedge = h / (100 * m.contracts[k])
                order[
                    (current >= current_hedge - WIDTHS[rule])
                    & (current <= current_hedge + WIDTHS[rule])
                ] = 0
        for day in pd.date_range(m.dates[k - 1] + pd.Timedelta(days=1), m.dates[k]):
            interest = max(0.0, -cash) * 0.05 / 365
            fees["funding"] += interest
            cash -= interest
            if day == m.dates[k]:
                for j, pay, amount in m.events.get(day, []):
                    if j < n:
                        claims[pay] += h[j] * amount
            cash += claims.pop(day, 0.0)
        for j in np.flatnonzero(order):
            if not m.tradeable[k, j]:
                denied += 1
                continue
            qty = order[j]
            absolute = abs(qty)
            price = m.ask[k, j] if qty > 0 else m.bid[k, j]
            commission = max(0.35, absolute * 0.005)
            slip = absolute * m.mid[k, j] * 0.0001
            fees["commission"] += commission
            fees["slippage"] += slip
            fees["spread"] += qty * (price - m.mid[k, j])
            cash -= qty * price + commission + slip
            h[j] += qty
            fills += 1
    wealth = (
        cash
        + sum(claims.values())
        + h @ m.mid[-1, :n]
        - 100 * m.contracts[-1] @ m.option_mid[-1]
        - base
    )
    scale = 10000 / m.net_notional
    return dict(
        alt_pnl_bp=wealth * scale,
        tickets=fills,
        rejected=denied,
        funding_bp=fees["funding"] * scale,
        commission_bp=fees["commission"] * scale,
        slippage_bp=fees["slippage"] * scale,
        equity_spread_bp=fees["spread"] * scale,
    )


def scenario_units(m, k):
    spot = m.context(k, "preclose")
    scene = m.scenario(k, spot)
    ratio = m.splits[k, : m.n]
    # Revalue in pre-split shares and multiply by the original lot count.
    p = scene.p2[:, : m.n] * ratio
    expiry0 = (m.expiry - m.dates[k - 1]).days.to_numpy() / 365
    expiry1 = (m.expiry - m.dates[k + 1]).days.to_numpy() / 365
    strike = m.strikes[k] * ratio
    old = call_value(m.stock_close[k - 1], m.strikes[k - 1], m.iv[k - 1], expiry0)
    premium = m.option_mid[k - 1] + call_value(p, strike, m.iv[k - 1], expiry1) - old
    value = 100 * (np.maximum(np.maximum(p - strike, 0), premium) @ m.contracts[k - 1])
    np.testing.assert_allclose(value, scene.liability, rtol=1e-12, atol=2e-8)
    next_day = copy(m)
    next_day.contracts = m.contracts.copy()
    next_day.contracts[k + 1 :] *= 11
    next_day.strikes = m.strikes.copy()
    next_day.strikes[k + 1 :] *= 0.4
    np.testing.assert_array_equal(scene.liability, next_day.scenario(k, spot).liability)


def main():
    w = (
        pd.read_csv(DATA / f"{PREFIX}windows.csv.gz")
        .query("source_stage!='original'")
        .set_index(["start", "names", "method"])
    )
    count = 0
    for (start, n), part in w.groupby(level=[0, 1]):
        z, b = load(start, n, "preclose")
        if "quote_activity" in z.market_status:
            checks = repair_quotes(z, b)
            assert all(r["use"] != "unresolved" for r in checks)
        if "contract_or_row" in z.market_status:
            repair_contract(z, b)
        z.block_unknown_capacity = not z.history_complete
        lots = next(v for name, v, _ in sized(z, b) if name == "oi_10pct")
        m = Market(z, lots, existing_mark=True)
        for k in np.flatnonzero((m.splits[:, :n] != 1).any(axis=1)):
            if k + 1 < len(m.dates) and m.has_history:
                scenario_units(m, k)
                count += 1
        for rule in METHODS:
            other = independent(m, rule)
            actual = part.loc[(start, n, rule)]
            np.testing.assert_allclose(
                actual[list(other)].to_numpy(float),
                list(other.values()),
                rtol=0,
                atol=5e-8,
            )
    print(
        f"Independently reconciled {len(w)} repaired mechanical ledgers and {count} effective-date split scenario panels."
    )


if __name__ == "__main__":
    main()
