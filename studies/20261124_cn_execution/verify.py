"""Independent replay in currency and physical share units on historical contracts."""

import math

import numpy as np
import pandas as pd
from execution import (
    CACHE,
    HERE,
    NOTIONAL,
    RULES,
    Quotes,
    objective,
    replay,
    verified_table,
)


def cash_path(market, raw, a, index, rule):
    spot, sd, adv, lim, week, delta, _, _, fix, option, days = a
    i = index
    value = NOTIONAL * option[i]
    shares = fees = 0.0
    fills = 0
    for t in range(1, len(raw)):
        if days[i, t] < 0:
            break
        p0, p1 = raw[t - 1 : t + 1]
        s0, s1 = spot[i, t - 1 : t + 1]
        changes = s1 / s0
        value += shares * p0 * (changes - 1 - 0.02 / 252)
        unit = NOTIONAL * s0 / p0
        equivalent = NOTIONAL * s1 / p1
        # Restate incoming total-return-model holdings at today's unadjusted price.
        inventory = shares * (equivalent / unit)
        expiry = t >= fix[i]
        target = 0.0 if expiry else delta[i, t - 1]
        delta_gap = target - shares / unit
        weekday = market.index[days[i, t]].weekday()
        test = rule == "daily" or (
            rule == "band03_slow_sells" and (delta_gap > 0 or delta_gap < -0.03)
        )
        test |= (
            abs(delta_gap) > 0.05
            and (week[i, t] or (rule == "wedfri05" and weekday == 2))
            and rule in ("week05", "wedfri05")
        )
        trade = 0.0
        if expiry:
            trade = -inventory
        elif not fills or test:
            gap = target * unit - shares
            lots = math.copysign(math.floor(abs(gap) / 100 + 0.5), gap)
            trade = 100 * max(lots, -math.floor(inventory / 100 + 1e-9))
            assert trade % 100 == 0
        if trade * lim[i, t] > 0:
            trade = 0.0
        if trade:
            gross = abs(trade) * p1
            root = math.sqrt(gross / adv[i, t] + 1e-10)
            c = gross * (
                (0.0002 if trade > 0 else 0.0007)
                + 0.2 * sd[i, t] * root * min(1.0, root / math.sqrt(0.001))
            )
            fees += c
            value -= c
            fills += 1
        shares = inventory + trade
        if expiry and shares == 0:
            return np.array([value, fees, fills])
    raise ValueError("incomplete")


def check():
    market = objective.market_inputs()
    prices = Quotes(objective.ROOT, market, verified_table)
    tested = 0
    for ym in ("2013-01", "2015-06", "2020-03", "2024-10"):
        with np.load(objective.base.MONTHS / f"{ym}.npz", allow_pickle=True) as z:
            ids = np.flatnonzero(z["dm"][:, 0] == z["first_session"])[::71]
            sub = {k: z[k][ids] for k in ("S", "sd", "adv", "mk", "lim", "dm")}
            a = objective.calendar_inputs(sub, market)[4]
            spot, sd, adv, limit, week, delta, _, _, fix, opt, day = a
            flags = objective.check_days(market, week, day, fix)
            inputs = np.stack(
                [
                    prices.stock(str(c))[:, np.maximum(d, 0)]
                    for c, d in zip(z["code"][ids], day, strict=True)
                ]
            )
            raw = inputs[:, 0].copy()
            bar = inputs[:, 1].copy()
            rounded = replay(
                spot,
                sd,
                adv,
                limit,
                week,
                flags[objective.WED],
                delta,
                fix,
                opt,
                day,
                raw,
                bar,
            )[0][:, 1]
            for i in range(len(ids)):
                if not rounded[i, :, 3].all():
                    continue
                for r, rule in enumerate(RULES):
                    result = cash_path(market, raw[i], a, i, rule)
                    np.testing.assert_allclose(
                        result[:2], rounded[i, r, :2], rtol=0, atol=0.001
                    )
                    np.testing.assert_equal(result[2], rounded[i, r, 2])
                    tested += 1
    assert tested >= 80
    table = pd.read_csv(HERE / "annual.csv")
    for year in (2015, 2025):
        sample = []
        for mo in range(1, 12 if year == 2025 else 13):
            with np.load(CACHE / f"{year * 100 + mo}.npz") as z:
                sample.append(z["r50"][:, 1, :, 0])
        books = np.concatenate(sample)
        k = len(books) // 20
        tails = np.partition(books, k - 1, axis=0)[:k].mean(axis=0)
        for r, rule in enumerate(RULES):
            a = table[
                (table.year == year)
                & (table.group == "r50")
                & (table.rule == rule)
                & (table["mode"] == "lots")
            ].iloc[0]
            np.testing.assert_allclose(a.tail_cny, tails[r], rtol=0, atol=0.001)
    print(
        f"Checked {tested} physical-share cash replays and 2015/2025 order statistics."
    )


if __name__ == "__main__":
    check()
