"""Trace daily and weekend-band holdings day by day and attribute their difference to calendar dates."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261123_cn_book_risk"))
from replay_books import GROUPS, MONTHS, NOTIONAL, market_inputs, prepare_2025  # noqa: E402
from dynamic import fee, separate  # noqa: E402
from engine import calendar_inputs  # noqa: E402

CACHE = ROOT / "outputs" / HERE.name
BP = NOTIONAL / 10000


@njit(cache=True)
def trace(spot, sd, adv, limit, weekly, delta, fix, day, n_days):
    """Per contract: holding, financing and fee differences (weekend 0.05 band minus daily), also by market day."""
    total = np.zeros((len(spot), 3))
    by_day = np.zeros((n_days, 4))  # holding, financing, fees saved, live contracts
    for i in range(len(spot)):
        shares = np.zeros(2)
        opened = np.zeros(2, np.bool_)
        for t in range(1, spot.shape[1]):
            if day[i, t] < 0:
                break
            previous, price = spot[i, t - 1], spot[i, t]
            expiry = t >= fix[i]
            target = 0.0 if expiry else delta[i, t - 1]
            held = shares[1] - shares[0]
            mark = held * (price - previous)
            carry = -held * 0.02 / 252 * previous
            charge = np.zeros(2)
            for j in range(2):
                q = shares[j]
                dest = target
                if j == 1 and opened[j] and not expiry:
                    dest = target if weekly[i, t] and abs(target - q) > 0.05 else q
                order = dest - q
                if order != 0 and order * limit[i, t] <= 0:
                    charge[j] = fee(order, price, sd[i, t], adv[i, t])
                    shares[j] = dest
                    opened[j] = True
            saved = charge[0] - charge[1]
            total[i, 0] += mark
            total[i, 1] += carry
            total[i, 2] += saved
            d = day[i, t]
            by_day[d, 0] += mark
            by_day[d, 1] += carry
            by_day[d, 2] += saved
            by_day[d, 3] += 1
            if expiry and shares[0] == 0.0 and shares[1] == 0.0:
                break
    return total, by_day


def cohort(z, month, market, daily, contracts, quotes):
    live = z["dm"][:, 0] == z["first_session"]
    sub = {k: z[k][live] for k in ("S", "sd", "adv", "mk", "lim", "dm")}
    args = calendar_inputs(sub, market)[4]
    spot, sd, adv, limit, weekly, delta, _width, _gamma, fix, _option, day = args
    total, by_day = trace(spot, sd, adv, limit, weekly, delta, fix, day, len(market))
    engine = separate(*args, market.stress.to_numpy(), market.easing.to_numpy(), True)
    np.testing.assert_allclose(total.sum(axis=1) * NOTIONAL, engine[:, 17, 0] - engine[:, 0, 0], rtol=0, atol=0.01)
    np.testing.assert_allclose(total[:, 2] * NOTIONAL, engine[:, 0, 1] - engine[:, 17, 1], rtol=0, atol=0.01)
    daily += by_day
    rows = np.arange(len(spot))
    log_price = np.log(np.where(sub["dm"] > 0, spot, 1.0))
    step = np.abs(np.diff(log_price, axis=1))
    step[np.arange(spot.shape[1] - 1)[None, :] >= fix[:, None]] = 0.0
    contracts.append(pd.DataFrame(dict(
        month=month, code=z["code"][live].astype(str),
        holding_bp=total[:, 0] * NOTIONAL / BP, financing_bp=total[:, 1] * NOTIONAL / BP, saved_bp=total[:, 2] * NOTIONAL / BP,
        log_return=log_price[rows, fix], absolute_path=step.sum(axis=1), daily_cost_bp=engine[:, 0, 1] / BP,
        limit_days=(sub["lim"] != 0).sum(axis=1),
    )))
    if month % 100 in (1, 4, 7, 10) or month >= 202501:
        valid = sub["dm"][:, 1:] > 0
        r = np.diff(log_price, axis=1)
        names = np.repeat(z["code"][live].astype(str)[:, None], spot.shape[1] - 1, axis=1)
        quotes.append(pd.DataFrame(dict(code=names[valid], day=sub["dm"][:, 1:][valid], r=r[valid].astype(np.float32),
                                        lim=(sub["lim"][:, 1:][valid] != 0))))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    market = market_inputs()
    daily = np.zeros((len(market), 4))
    contracts, quotes = [], []
    for path in sorted(MONTHS.glob("*.npz")):
        month = int(path.stem.replace("-", ""))
        with np.load(path, allow_pickle=True) as z:
            cohort(dict(z), month, market, daily, contracts, quotes)
    for month, z in prepare_2025(market, GROUPS):
        cohort(z, month, market, daily, contracts, quotes)
        if month == 202511:
            break
    by_day = pd.DataFrame(daily, index=market.index, columns=["holding", "financing", "saved", "live"])
    by_day = by_day[by_day.live > 0]
    by_day.to_parquet(CACHE / "by_day.parquet")
    pd.concat(contracts, ignore_index=True).to_parquet(CACHE / "contracts.parquet", index=False)
    q = pd.concat(quotes, ignore_index=True).drop_duplicates(["code", "day"]).sort_values(["code", "day"], kind="stable")
    q.to_parquet(CACHE / "quotes.parquet", index=False)
    print("contracts", sum(len(c) for c in contracts), "| stock-days", len(q), "| sessions", len(by_day))


if __name__ == "__main__":
    main()
