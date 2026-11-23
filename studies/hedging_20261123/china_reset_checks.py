"""Independent scalar lot, order, directional-fill, repair, tax and financing checks."""

from types import SimpleNamespace

import numpy as np

from china_reentry import CAPITAL, Forecast
from china_reset import projected, stock_at


def check():
    rng = np.random.default_rng(27491)
    n, m, size = 3, 5, 19
    units = np.array([0.00015, 0.00009, 0.00011, 0.00015, 0.0002])
    h0 = np.array([15, 20, 42, 6, 7])
    held = h0 * units
    raw_target = np.array([0.007, 0.0024, 0.0008])
    weight = np.array([0.3, 0.25, 0.45])
    cap = np.array([28, 21, 19, 5, 8]) * units
    fixed = SimpleNamespace(units=units)
    for f in (0, 1, 2):
        mask = abs(raw_target - held[:n]) > 0.02 * weight
        target = raw_target.copy()
        target[0] += 0.02
        mask[0] = True
        q = stock_at(target, held, weight, fixed, cap, mask, f)
        for i in range(n):
            delta_lots = abs(target[i] - held[i]) / units[i]
            width = np.floor(0.02 * weight[i] / units[i] + 0.5)
            retain = np.floor(width * f / 2 + 0.5)
            desired = (
                np.sign(target[i] - held[i])
                * max(0, np.floor(delta_lots + 0.5) - retain)
                if mask[i]
                else 0
            )
            assert q[i] == max(
                -min(h0[i], np.floor(cap[i] / units[i])),
                min(desired, np.floor(cap[i] / units[i])),
            )

    # Shares in normalized lots. Each scenario independently blocks either direction on each date.
    p = object.__new__(Forecast)
    p.k, p.units = 1, units
    p.hist = SimpleNamespace(
        **{
            field: rng.random((size, m)) > 0.25
            for field in ("first_buy", "first_sell", "next_buy", "next_sell")
        }
    )
    p.p1, p.p2 = (rng.uniform(0.9, 1.1, (size, m)) for _ in range(2))
    p.adv, p.sigma = rng.uniform(5e7, 1e8, m), rng.uniform(0.016, 0.04, m)
    p.tax1, p.tax2 = np.r_[np.full(n, 0.0005), 0, 0], np.r_[np.full(n, 0.0006), 0, 0]
    p.commission, p.spread = (
        np.full(m, 0.00017),
        np.r_[np.full(n, 0.0004), 0.00005, 0.00005],
    )
    p.execution = SimpleNamespace(ticket_lots=rng.integers(3, 14, (3, m)))
    p.rate1, p.rate2 = 0.0002, 0.0007
    p.next_div = np.r_[0.0013, 0.0008, 0, 0, 0.00012]
    div = np.r_[0, 0.002, 0, 0, 0]
    p.cap2 = rng.integers(3, 12, (size, m))
    p.ref_end = h0 + rng.integers(-3, 7, (size, m))
    path = SimpleNamespace(
        members=list(range(n)),
        option_value=lambda spot, k: (0.015 * np.maximum(spot - 0.86, 0)).sum(axis=-1),
    )
    orders = rng.integers(-6, 9, (9, m))
    orders[0] = 0
    for start_cash in (-0.007, 0.001):
        wealth, reach, frequency, average_gap, max_gap, all_gap = projected(
            p, orders, held, start_cash, div, path, repair_detail=True, include_gap=True
        )
        from china_repair_value import mark_reserve

        returns = rng.uniform(-0.12, 0.12, (20, m))
        reserves = mark_reserve(all_gap, units, p.p2, returns)
        for a, order in enumerate(orders):
            can_rejoin = True
            observed_gaps, matched_states = [], 0
            for s in range(size):
                lots = h0.copy()
                cash = start_cash - p.rate1 * max(-start_cash, 0) + held @ div
                for t in (1, 2):
                    px = (p.p1 if t == 1 else p.p2)[s]
                    tax = p.tax1 if t == 1 else p.tax2
                    buy = (p.hist.first_buy if t == 1 else p.hist.next_buy)[s]
                    sell = (p.hist.first_sell if t == 1 else p.hist.next_sell)[s]
                    if t == 2:
                        cash -= p.rate2 * max(-cash, 0)
                        cash += (lots * units) @ p.next_div
                    for i in range(m):
                        want = (
                            order[i]
                            if t == 1
                            else max(
                                -min(lots[i], p.cap2[s, i]),
                                min(p.ref_end[s, i] - lots[i], p.cap2[s, i]),
                            )
                        )
                        q = (
                            want
                            if (want > 0 and buy[i]) or (want < 0 and sell[i])
                            else 0
                        )
                        lots[i] += q
                        signed = q * units[i] * px[i]
                        amount = abs(signed)
                        fee = amount * (
                            p.spread[i]
                            + 0.2 * p.sigma[i] * np.sqrt(amount * CAPITAL / p.adv[i])
                        ) + tax[i] * max(-signed, 0)
                        batch = p.execution.ticket_lots[t, i]
                        fee += sum(
                            max(
                                5 / CAPITAL,
                                min(batch, abs(q) - j)
                                * units[i]
                                * px[i]
                                * p.commission[i],
                            )
                            for j in range(0, abs(q), batch)
                        )
                        cash -= signed + fee
                difference = lots - p.ref_end[s]
                matched_states += int(np.array_equal(lots, p.ref_end[s]))
                can_rejoin &= np.array_equal(lots, p.ref_end[s])
                assert np.array_equal(difference, all_gap[a, s])
                signed = difference * units * p.p2[s]
                observed_gaps.append(abs(signed).sum() * 10000)
                np.testing.assert_allclose(
                    reserves[a, s],
                    max(
                        [0.0]
                        + [-sum(v * u for v, u in zip(signed, h)) for h in returns]
                    ),
                    atol=1e-15,
                )
                final = (
                    cash
                    + (lots * units) @ p.p2[s]
                    - path.option_value(p.p2[s, :n], p.k + 1)
                )
                np.testing.assert_allclose(wealth[a, s], final, rtol=0, atol=2e-16)
            assert reach[a] == can_rejoin
            np.testing.assert_allclose(
                [frequency[a], average_gap[a], max_gap[a]],
                [matched_states / size, np.mean(observed_gaps), max(observed_gaps)],
                atol=1e-12,
            )
    print(
        "Verified board lots and scalar two-close wealth under blocked buys, sells, partial repairs, tax and debt."
    )


if __name__ == "__main__":
    check()
