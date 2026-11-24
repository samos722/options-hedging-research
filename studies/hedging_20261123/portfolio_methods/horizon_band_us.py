"""Choose a ten-session US hedge once, using only the opening book and trailing returns."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
from scipy.special import ndtr

from delta_bands import DATA
from portfolio_methods.horizon_band import blocks, prediction, training_thresholds
from us_band import band_trade
from us_joint_hedge import BP, call_value
from us_joint_run import Account
from us_reset_data import distribution_source, eligible_cash, panels, schedule
from us_tail_fee import TicketMarket, fees

COHORTS = ("2019", "2021", "2023", "complement", "2025")


def delta(spot, strike, vol, years):
    scale = vol * np.sqrt(years)
    return ndtr(np.log(spot / strike) / scale + 0.5 * scale)


def forecast(m, hist, dividends, changes, u=None):
    n, dates = m.n, m.dates
    if len(dates) != 11 or not m.existing_mark:
        raise ValueError("ten-session existing-book comparison required")
    if any(a < dates[0] for day in dates[1:] for a in changes.get(day, ())):
        return prediction(reason="announced_contract_change")
    gross, idx = blocks(hist[:, :n])
    if len(idx) < 60:
        return prediction(reason="insufficient_history", count=len(idx))

    a = Account(m)
    assert not a.held[n:].any()
    held = np.broadcast_to(a.held[:n], (2, len(idx), n)).copy()
    cash = np.full(held.shape[:2], a.cash)
    charge = np.zeros_like(cash)
    stock_gain = np.zeros_like(cash)
    recv = np.full_like(cash, a.receivable)
    pending = dict(a.payments)
    price = np.broadcast_to(m.mid[0, :n], held.shape[1:]).copy()
    underlying = np.broadcast_to(m.stock_close[0], price.shape).copy()
    iv, strike = m.iv[0], m.strikes[0]
    years = np.array([(m.expiry - d).days.to_numpy() / 365 for d in dates])
    model0 = call_value(underlying[0], strike, iv, years[0])
    delta0 = delta(underlying[0], strike, iv, years[0])
    observed = m.signals["prior"][0]
    previous = np.broadcast_to(observed, price.shape)
    exposure = 100 * m.contracts[0]
    adv, half, sigma = m.adv[0, :n], m.half[0, :n], m.sigma[1, :n]
    working_adv = np.where(np.isfinite(sigma), adv, 0.0)
    valid = np.ones(len(idx), dtype=bool)
    for k, day in enumerate(dates[1:], 1):
        rate, due = eligible_cash(dividends, day, dates[0], len(m.assets))
        for d in pd.date_range(dates[k - 1] + pd.Timedelta(days=1), day):
            interest = np.maximum(-cash, 0) * m.costs.annual_funding / 365
            cash -= interest
            charge += interest
            if d == day:
                for i, pay, amount in due:
                    if i < n:
                        right = held[:, :, i] * amount
                        recv += right
                        pending[pay] = pending.get(pay, 0.0) + right
            paid = pending.pop(d, 0.0)
            recv -= paid
            cash += paid
        last = price
        daily = gross[idx[:, k - 1]]
        price = last * daily - rate[:n]
        underlying = underlying * daily - rate[:n]
        valid &= (price > 0).all(axis=1) & (underlying > 0).all(axis=1)
        # Invalid paths never enter the forecast; placeholders permit vectorized arithmetic.
        price[~valid] = 1
        underlying[~valid] = 1
        stock_gain += (held * (price - last + rate[:n])).sum(axis=-1)
        current = np.clip(
            observed + delta(underlying, strike, iv, years[k]) - delta0, 0, 1
        )
        signal, mark = (current, price) if m.regular[k] else (previous, last)
        target = np.floor(signal * exposure + 0.5)
        cap = np.floor(m.max_adv_fraction * working_adv / mark)
        q = np.clip(target - held, -cap, cap)
        if k != 10:
            q[1] = band_trade(signal, exposure, held[1], q[1], 0.02)
        cost = fees(q, price, half, sigma, adv, m.costs, m.eta).sum(axis=-1)
        cash -= (q * price).sum(axis=-1) + cost
        charge += cost
        held += q
        previous = current

    model = m.option_mid[0] + call_value(underlying, strike, iv, years[-1]) - model0
    liability = np.maximum(np.maximum(model, underlying - strike), 0) @ exposure
    wealth = cash + recv + (held * price).sum(axis=-1) - liability - a.origin
    expected = stock_gain + m.option_mid[0] @ exposure - liability - charge
    np.testing.assert_allclose(wealth[:, valid], expected[:, valid], rtol=0, atol=1e-7)
    return prediction(
        wealth[:, valid] * BP / m.net_notional,
        charge[:, valid] * BP / m.net_notional,
        u=u,
    )


def run(cohort):
    items = list(panels(cohort))
    dated = distribution_source(cohort, items)
    thresholds = (
        training_thresholds("us") if cohort in ("2023", "complement", "2025") else {}
    )
    out = []
    for meta, z, lots in items:
        if meta["status"] != "complete":
            continue
        z.block_unknown_capacity = True
        m = TicketMarket(z, lots)
        cash, changes, _ = schedule(z, dated)
        threshold = thresholds.get((m.n,), {})
        result = (
            forecast(
                m, z.history_returns.to_numpy(), cash, changes, threshold.get("u_bp")
            )
            | threshold
        )
        out.append(dict(signal=meta["start"], year=meta["year"], names=m.n, **result))
    frame = pd.DataFrame(out)
    frame.to_csv(
        DATA / f"horizon_band_us_{cohort}.csv", index=False, float_format="%.12g"
    )
    print(cohort, len(frame), frame.reason.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("cohorts", nargs="+", choices=COHORTS)
    for y in p.parse_args().cohorts:
        run(y)
