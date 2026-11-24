"""Independent cash-account check for the selected hedge, including pooled tail ranking."""

import numpy as np
import pandas as pd

from sources import HERE, market_inputs, memberships, prepare_2025
from inputs import MONTHS
from simulator import NOTIONAL, contract_terms


def cash_books(z, month, market):
    ids = next(v for k, v in memberships(z, month) if k == "lowvol")
    unique, loc = np.unique(ids, return_inverse=True)
    loc = loc.reshape(ids.shape)
    spot, sd, adv = (z[k][unique].astype(float) for k in ("S", "sd", "adv"))
    dates, weekly, lim = (z[k][unique] for k in ("dm", "mk", "lim"))
    delta, width, fix, option = contract_terms(dates, spot, sd, "anniversary")
    ds = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    policy = market.easing.to_numpy()
    paths = []
    for alternative in (False, True):
        holding = np.zeros(len(spot))
        opened = np.zeros(len(spot), bool)
        closed = np.zeros(len(spot), bool)
        cash = option.copy()
        cost = np.zeros(len(spot))
        for t in range(1, spot.shape[1]):
            live = (dates[:, t] > 0) & (~closed)
            if not live.any():
                break
            locs = np.flatnonzero(live)
            q = holding[locs]
            price = spot[locs, t]
            expiry = t >= fix[locs]
            tgt = np.where(expiry, 0.0, delta[locs, t - 1])
            order = tgt - q
            if alternative:
                half = width[locs, t - 1]
                weekly_order = np.where(
                    weekly[locs, t],
                    np.sign(order) * np.maximum(abs(order) - half, 0),
                    0.0,
                )
                small_order = order * np.where(abs(order) <= 0.02, 0.5, 1.0)
                ordinary = opened[locs] & (~expiry)
                use_ww = policy[np.searchsorted(ds, dates[locs, t]) - 1]
                order = np.where(
                    ordinary, np.where(use_ww, weekly_order, small_order), order
                )
            order = np.where(lim[locs, t] * order > 0, 0.0, order)
            value = order * price
            root = np.sqrt(abs(value) * NOTIONAL / adv[locs, t] + 1e-10)
            impact = 0.2 * sd[locs, t] * root * np.minimum(1, root / np.sqrt(0.001))
            fee = abs(value) * (np.where(order > 0, 0.0002, 0.0007) + impact)
            cash[locs] -= value + fee + q * spot[locs, t - 1] * 0.02 / 252
            cost[locs] += fee
            holding[locs] += order
            opened[locs] |= order != 0
            closed[locs] |= expiry & (holding[locs] == 0)
        assert closed.all() and (holding == 0).all()
        paths.append(
            np.stack([cash[loc].sum(axis=1), cost[loc].sum(axis=1)], axis=-1) * NOTIONAL
        )
    return np.stack(paths, axis=1)


def verify_period(raw, reference):
    assert len(reference) == 1
    r = reference.iloc[0]
    pnl = raw[:, :, 0]
    tail = [pd.Series(col).nsmallest(r.tail_books).mean() for col in pnl.T]
    errors = [
        abs(tail[0] - r.daily_tail_cny),
        abs(tail[1] - r.tail_cny),
        abs((pnl[:, 1] - pnl[:, 0]).mean() - r.mean_gain_bp * 30_000),
    ]
    assert max(errors) < 0.001, max(errors)
    return max(errors)


def main():
    market = market_inputs()
    ref = pd.concat(
        [
            pd.read_csv(HERE / name, dtype={"period": str})
            for name in ("development.csv", "later.csv", "interim2025.csv")
        ]
    ).query("rule=='policy_switch'")
    errors = []
    for year in range(2013, 2025):
        months = []
        for m in range(1, 13):
            with np.load(MONTHS / f"{year}-{m:02d}.npz") as z:
                months.append(cash_books(dict(z), 100 * year + m, market))
        errors.append(
            verify_period(np.concatenate(months), ref[ref.period == str(year)])
        )
    months = []
    for month, z in prepare_2025(market):
        if month == 202512:
            continue
        val = cash_books(z, month, market)
        errors.append(verify_period(val, ref[ref.period == str(month)]))
        months.append(val)
    errors.append(
        verify_period(np.concatenate(months), ref[ref.period == "2025_settled"])
    )
    print(
        f"Verified 77,500 matched books at the original execution fees. Max aggregate error {max(errors):.8f} yuan."
    )


if __name__ == "__main__":
    main()
