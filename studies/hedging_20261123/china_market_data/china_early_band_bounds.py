"""Bound ten-day seller wealth on missing 14:30 clocks by physical stock inventory."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy.special import ndtr

from china_band import outside
from china_market_data.china_early_band import book_inputs, replay
from china_reentry import CAPITAL
from conditional_tail_policy import top_mean
from delta_bands import DATA
from size_execution import BP, call_price


def orders(h, lo, hi, *, path, name, day, band, uncertain, tradable):
    """Enclose feasible signed stock lots for each prior inventory h."""
    if not tradable:
        return np.zeros_like(h), np.zeros_like(h)
    n = len(path.members)
    initial = path.raw_prices[0, name]
    per_lot = initial * 100 / CAPITAL
    vol = path.sigma[name] * np.sqrt(path.expiry_days - (day - 30 / 240))

    def delta(s):
        return ndtr(np.log(s / initial) / vol + 0.5 * vol) / n

    max_units = 0.01 * path.adv[day - 1, name] / (CAPITAL * (lo / initial))
    max_lots = int(np.floor(max_units / per_lot))

    def quantity(target):
        want = target - h * per_lot
        want = np.where(abs(want) < 1e-14, 0.0, want)
        q = np.clip(want, -max_units, max_units)
        return np.clip(
            np.sign(q) * np.floor(abs(q) / per_lot + 0.5),
            -np.minimum(max_lots, h),
            max_lots,
        ).astype(int)

    target_lo, target_hi = delta(lo), delta(hi)
    qlo, qhi = quantity(target_lo), quantity(target_hi)
    if uncertain:
        # Orders come from monotone delta and may be capacity clipped or absent.
        # The largest capacity occurs at lo. Include the entire interval to zero.
        qlo, qhi = np.minimum(qlo, 0), np.maximum(qhi, 0)
        if band and day < 10:
            entirely_inside = ~outside(target_lo, h * per_lot, 1 / n, 0.02) & ~outside(
                target_hi, h * per_lot, 1 / n, 0.02
            )
            qlo, qhi = (
                np.where(entirely_inside, 0, qlo),
                np.where(entirely_inside, 0, qhi),
            )
    elif band and day < 10:
        take = outside(target_lo, h * per_lot, 1 / n, 0.02)
        qlo, qhi = np.where(take, qlo, 0), np.where(take, qhi, 0)
    if not path.buy[day, name]:
        qlo, qhi = np.minimum(qlo, 0), np.minimum(qhi, 0)
    if not path.sell[day, name]:
        qlo, qhi = np.maximum(qlo, 0), np.maximum(qhi, 0)
    assert np.all(qlo <= qhi)
    return qlo, qhi


def cash_after_fill(q, close, adv, sigma, commission):
    signed = q * 100 * close
    value = np.abs(signed)
    whole, remainder = np.divmod(np.abs(q), 10000)
    brokerage = whole * max(5.0, 1000000 * close * commission) + np.where(
        remainder > 0, np.maximum(5.0, remainder * 100 * close * commission), 0
    )
    return (
        -signed
        - brokerage
        - value * (0.0004 + 0.2 * sigma * np.sqrt(value / adv))
        - 0.001 * np.maximum(-signed, 0)
    )


def update(h, low_cash, high_cash, qlo, qhi, *, close, adv, sigma, commission):
    if np.all(qlo == qhi):
        post = h + qlo
        change = cash_after_fill(qlo, close, adv, sigma, commission)
        reachable, bins = np.unique(post, return_inverse=True)
        low = np.full(len(reachable), np.inf)
        high = -low.copy()
        np.minimum.at(low, bins, low_cash + change)
        np.maximum.at(high, bins, high_cash + change)
        return reachable, low, high
    post = np.arange((h + qlo).min(), (h + qhi).max() + 1)
    low = np.full(len(post), np.inf)
    high = -low.copy()
    for offset in range(0, len(h), 64):
        block = slice(offset, offset + 64)
        q = post[None, :] - h[block, None]
        ok = (q >= qlo[block, None]) & (q <= qhi[block, None])
        change = cash_after_fill(q, close, adv, sigma, commission)
        low = np.minimum(
            low, np.where(ok, low_cash[block, None] + change, np.inf).min(axis=0)
        )
        high = np.maximum(
            high, np.where(ok, high_cash[block, None] + change, -np.inf).max(axis=0)
        )
    use = np.isfinite(low)
    assert np.array_equal(use, np.isfinite(high)) and np.all(
        low[use] <= high[use] + 1e-6
    )
    return post[use], low[use], high[use]


def bounds(path, signal, low, high, live, fee, band, *, widths=None):
    n = len(path.members)
    max_cash = np.zeros(len(path.dates))
    wealth_lo = wealth_hi = 0.0
    for j in range(n):
        initial = path.raw_prices[0, j]
        unit = 100 * initial / CAPITAL
        target = ndtr(0.5 * path.sigma[j] * np.sqrt(path.expiry_days)) / n
        h = np.array([int(np.floor(target / unit + 0.5))])
        premium = CAPITAL / n * call_price(1.0, path.sigma[j], path.expiry_days, 1.0)
        cash_lo = premium - h * 100 * initial
        cash_hi = cash_lo.copy()
        max_cash[0] += cash_hi.max()
        for k in range(1, len(path.dates)):
            px = signal[k, j]
            uncertain = not np.isfinite(px)
            a, b = (low[k, j], high[k, j]) if uncertain else (px, px)
            if live[k, j] and not (np.isfinite([a, b]).all() and 0 < a <= b):
                raise ValueError(
                    f"Invalid support at {path.dates[k]} on {path.members[j]}"
                )
            qlo, qhi = orders(
                h,
                a,
                b,
                path=path,
                name=j,
                day=k,
                band=band,
                uncertain=uncertain,
                tradable=live[k, j],
            )
            carry = 1 + 0.03 * path.calendar_days[k - 1] / 365
            # This cohort's only dividend is paid on its ex date to previous-close shares.
            cash_credit = h * 100 * path.cash_dividends[k, j] * initial
            h, cash_lo, cash_hi = update(
                h,
                carry * cash_lo + cash_credit,
                carry * cash_hi + cash_credit,
                qlo,
                qhi,
                close=path.raw_prices[k, j],
                adv=path.adv[k - 1, j],
                sigma=path.sigma[j],
                commission=fee / 10000.0,
            )
            max_cash[k] += cash_hi.max()
        liability = (
            CAPITAL
            / n
            * call_price(path.prices[-1, j], path.sigma[j], path.expiry_days - 10, 1.0)
        )
        equity = h * 100 * path.raw_prices[-1, j] - liability
        lo_wealth = (cash_lo + equity).min()
        hi_wealth = (cash_hi + equity).max()
        wealth_lo += lo_wealth
        wealth_hi += hi_wealth
        if widths is not None:
            widths[j] += (hi_wealth - lo_wealth) * BP / CAPITAL
    if max_cash[:-1].max() >= 0:
        raise ValueError(
            "Cannot certify the aggregate financing rate over the admissible paths"
        )
    return np.array([wealth_lo, wealth_hi]) * BP / CAPITAL, max_cash[
        :-1
    ].max() / CAPITAL * 100


def run():
    from china_market_data.china_early_clock import STARTS
    from china_market_data.china_early_clock_source import load

    observed = pd.read_csv(
        DATA / "china_early_band_previous_close_windows.csv"
    ).set_index(["signal", "commission_bp", "method"])
    results, priorities = [], []
    for start in STARTS:
        src = load(start)
        path, previous, events, _ = book_inputs(start)
        np.testing.assert_array_equal(path.raw_prices, src["valuation_close"])
        for side in ("buy", "sell"):
            np.testing.assert_array_equal(getattr(path, side), src[side])
        np.testing.assert_allclose(path.sigma, src["sigma"], rtol=0, atol=1e-12)
        signal = src["preclose"].to_numpy()
        # Full halts are certified. Missing live marks include both all price-supported
        # orders and zero; no authenticated missing-quote day is forced to trade.
        live = ~src["known_halts"].to_numpy()
        low = src["day_low"].to_numpy()
        high = src["day_high"].to_numpy()
        unknown = ~np.isfinite(signal[1:]) & live[1:]
        for fee in (3, 10):
            vals = {}
            widths = np.zeros(len(path.members))
            max_debt = -np.inf
            for name in ("daily", "band02"):
                check, _ = bounds(
                    path,
                    previous.to_numpy(),
                    low,
                    high,
                    np.ones_like(live),
                    fee,
                    name == "band02",
                )
                truth = -observed.loc[(start, fee, name), "alt_loss_bp"]
                np.testing.assert_allclose(check, truth, rtol=0, atol=2e-8)
                result, cash = bounds(
                    path, signal, low, high, live, fee, name == "band02", widths=widths
                )
                vals[name] = result
                max_debt = max(max_debt, cash)
            # Two endpoint completions and a no-trade completion are deliberately
            # hypothetical. Independent double-entry replay must lie inside each bound.
            uncertain_cells = ~np.isfinite(signal)
            for substitute in (low, high, None):
                fallback = previous.to_numpy() if substitute is None else substitute
                marks = np.where(uncertain_cells, fallback, signal)
                path.preclose_prices = marks / path.raw_prices[0]
                path.preclose_tradable = live & (
                    ~uncertain_cells if substitute is None else True
                )
                ledgers, _ = replay(path, events, fee)
                for entry in ledgers:
                    lo_wealth, hi_wealth = vals[entry["method"]]
                    assert lo_wealth - 2e-8 <= -entry["alt_loss_bp"] <= hi_wealth + 2e-8
            dl, dh = vals["daily"]
            al, ah = vals["band02"]
            np.testing.assert_allclose(
                widths.sum(), (ah - dl) - (al - dh), rtol=0, atol=2e-8
            )
            for j in np.flatnonzero(unknown.any(axis=0)):
                priorities.append(
                    dict(
                        signal=start,
                        commission_bp=fee,
                        symbol=path.members[j],
                        missing_order_dates=unknown[:, j].sum(),
                        net_interval_width_bp=widths[j],
                    )
                )
            results.append(
                dict(
                    signal=start,
                    commission_bp=fee,
                    names=len(path.members),
                    decision_cells=unknown.size,
                    unknown_cells=unknown.sum(),
                    unknown_names=unknown.any(axis=0).sum(),
                    daily_loss_lo=-dh,
                    daily_loss_hi=-dl,
                    band_loss_lo=-ah,
                    band_loss_hi=-al,
                    net_gain_lo=al - dh,
                    net_gain_hi=ah - dl,
                    max_possible_prefunding_cash_pct=max_debt,
                )
            )
    pd.DataFrame(priorities).to_csv(
        DATA / "china_early_band_clock_priority.csv", index=False, float_format="%.12g"
    )
    f = pd.DataFrame(results)
    f.to_csv(
        DATA / "china_early_band_bounds_windows.csv", index=False, float_format="%.12g"
    )
    summary()


def summary():
    w = pd.read_csv(DATA / "china_early_band_bounds_windows.csv")
    rows = []
    for fee, g in w.groupby("commission_bp"):
        low_d, high_d, low_b, high_b = top_mean(
            g[["daily_loss_lo", "daily_loss_hi", "band_loss_lo", "band_loss_hi"]]
            .to_numpy()
            .T
        )
        rows.append(
            dict(
                commission_bp=fee,
                registered=len(g),
                decisions=g.decision_cells.sum(),
                unknown_cells=g.unknown_cells.sum(),
                net_gain_lo=g.net_gain_lo.mean(),
                net_gain_hi=g.net_gain_hi.mean(),
                daily_es_lo=low_d,
                daily_es_hi=high_d,
                band_es_lo=low_b,
                band_es_hi=high_b,
                es_change_lo=low_b - high_d,
                es_change_hi=high_b - low_d,
            )
        )
    f = pd.DataFrame(rows)
    f.to_csv(
        DATA / "china_early_band_bounds_summary.csv", index=False, float_format="%.12g"
    )
    print(f.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["score", "summary"])
    if parser.parse_args().action == "score":
        run()
    else:
        summary()
