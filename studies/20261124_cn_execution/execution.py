"""Fixed rules at original costs, with continuous controls and 100-share order replay."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, set_num_threads
from quotes import Quotes

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_annual_objective"))
import run as objective
from sources import verified_table
from dynamic import linear_fee

RULES = ["daily", "week05", "wedfri05", "band03_slow_sells"]
MENU = [
    next(m for m in objective.MENU + objective.SECOND_ROUND if m[0] == name)
    for name in RULES
]
STATS = (
    "regular_orders",
    "regular_cny",
    "weekend_regular_cny",
    "over_1pct_adv",
    "over_5pct_adv",
    "close5_orders",
    "over_1pct_close5",
    "over_5pct_close5",
    "over_10pct_close5",
)
CACHE = objective.ROOT / "outputs" / HERE.name / "verified"
NOTIONAL = objective.NOTIONAL
fee = objective.fee


@njit(cache=True)
def replay(spot, sd, adv, limit, week, wed, delta, fix, option, day, raw, close5):
    return replay_menu(spot, sd, adv, limit, week, wed, delta, fix, option, day, raw, close5,
                       np.arange(4), np.array([0., 0.05, 0.05, 0.03]), delta, week, np.empty(0, np.bool_))


DAILY, WEEK, TWICE, SLOW_SELL, WW, LPR, GAMMA, EDGE, BAND, SLOW_BUY = range(10)
ASYMMETRIC_WEEK = 11  # Buy threshold in band, sell threshold in width[i,t].
SCHEDULED_BAND = 10  # width[i,t] is the pre-order threshold for that market session.


@njit(cache=True)
def replay_menu(spot, sd, adv, limit, week, wed, delta, fix, option, day, raw, close5,
                kinds, bands, width, gamma, easing, split_fees=False):
    out = np.zeros((len(spot), 2, len(kinds), 5 if split_fees else 4))
    stats = np.zeros((len(spot), len(kinds), len(STATS)))
    for i in range(len(spot)):
        for rounded in range(2):
            for r in range(len(kinds)):
                linear = 0.0
                kind, band = kinds[r], bands[r]
                q, net, cost, count = 0.0, option[i], 0.0, 0
                for t in range(1, spot.shape[1]):
                    if day[i, t] < 0:
                        break
                    prior, price = spot[i, t - 1], spot[i, t]
                    net += q * (price - prior - 0.02 / 252 * prior)
                    expiry = t >= fix[i]
                    initial = count == 0
                    target = 0.0 if expiry else delta[i, t - 1]
                    gap = target - q
                    weekend = week[i, t]
                    want = target if expiry or initial else q
                    if not expiry and not initial:
                        if kind == DAILY or (kind == BAND and abs(gap) > band):
                            want = target
                        elif kind == SCHEDULED_BAND and abs(gap) > width[i, t]:
                            want = target
                        elif kind == ASYMMETRIC_WEEK and weekend and (gap > band or gap < -width[i, t]):
                            want = target
                        elif kind == SLOW_SELL and (gap > 0 or gap < -band):
                            want = target
                        elif kind == SLOW_BUY and (gap < 0 or gap > band):
                            want = target
                        elif weekend or (kind == TWICE and wed[i, t]):
                            use_ww = (kind == WW or (kind == LPR and easing[day[i, t] - 1])
                                      or (kind == GAMMA and gamma[i, t - 1]))
                            if use_ww:
                                half = width[i, t - 1]
                                want = min(max(q, target - half), target + half)
                            elif kind == EDGE and abs(gap) > band:
                                want = target - band if gap > 0 else target + band
                            elif kind in (WEEK, TWICE, LPR, GAMMA) and abs(gap) > band:
                                want = target
                    order = want - q
                    if rounded:
                        yesterday, today = raw[i, t - 1], raw[i, t]
                        if not (np.isfinite(yesterday) and np.isfinite(today)):
                            break
                        if not expiry and order != 0:
                            # Order quantity uses the previous known share-price conversion.
                            prior_shares = NOTIONAL * prior / yesterday
                            today_shares = NOTIONAL * price / today
                            lots = np.sign(order) * np.floor(
                                abs(order) * prior_shares / 100 + 0.5
                            )
                            if lots < 0:
                                # The execution account cannot sell more than its economic inventory.
                                lots = max(
                                    lots, -np.floor(q * today_shares / 100 + 1e-9)
                                )
                            order = 100 * lots / today_shares
                            want = q + order
                    if order and not (
                        (limit[i, t] > 0 and order > 0)
                        or (limit[i, t] < 0 and order < 0)
                    ):
                        charge = fee(order, price, sd[i, t], adv[i, t])
                        net -= charge
                        cost += charge
                        if split_fees:
                            linear += linear_fee(order, price)
                        count += 1
                        q = want
                        if rounded and not initial and not expiry:
                            amount = abs(order) * price * NOTIONAL
                            s = stats[i, r]
                            s[0] += 1
                            s[1] += amount
                            s[2] += amount * weekend
                            s[3] += amount > 0.01 * adv[i, t]
                            s[4] += amount > 0.05 * adv[i, t]
                            v = close5[i, t]
                            if np.isfinite(v):
                                s[5] += 1
                                s[6] += amount > 0.01 * v
                                s[7] += amount > 0.05 * v
                                s[8] += amount > 0.1 * v
                    if expiry and q == 0:
                        out[i, rounded, r, 3] = 1
                        break
                out[i, rounded, r, 0] = net * NOTIONAL
                out[i, rounded, r, 1] = cost * NOTIONAL
                out[i, rounded, r, 2] = count
                if split_fees:
                    out[i, rounded, r, 4] = linear * NOTIONAL
    return out, stats


def month(z, m, market, prices):
    rosters = {
        g: ids for g, ids in objective.memberships(z, m) if g in objective.GROUPS
    }
    ids = np.unique(np.concatenate([a.ravel() for a in rosters.values()]))
    sub = {k: z[k][ids] for k in ("S", "sd", "adv", "lim", "mk", "dm")}
    args = objective.calendar_inputs(sub, market)[4]
    spot, sd, adv, limit, week, delta, _, _, fix, option, day = args
    week = week.astype(bool)
    flags = objective.check_days(market, week, day, fix)
    aligned = np.stack(
        [
            prices.stock(str(code))[:, np.maximum(d, 0)]
            for code, d in zip(z["code"][ids], day, strict=True)
        ]
    )
    out, stats = replay(
        spot,
        sd,
        adv,
        limit,
        week,
        flags[objective.WED],
        delta,
        fix,
        option,
        day,
        np.ascontiguousarray(aligned[:, 0]),
        np.ascontiguousarray(aligned[:, 1]),
    )
    # Only DAILY, CHECK and SLOW_SELLS are selected. They never read the factor or lag inputs.
    params = [np.array([row[j] for row in MENU]) for j in (1, 2, 3, 4)]
    original = objective.ledger(
        spot,
        sd,
        adv,
        limit,
        flags,
        delta,
        delta,
        delta,
        delta,
        np.zeros(len(ids)),
        fix,
        option,
        day,
        *params,
        np.zeros(len(ids), int),
    )
    np.testing.assert_allclose(
        out[:, 0, :, :2], original[:, :, :2] * NOTIONAL, atol=0.001, rtol=0
    )
    np.testing.assert_array_equal(out[:, 0, :, 2:], original[:, :, 2:])
    assert (out[:, 0, :, 3] == 1).all()
    has_raw = (out[:, 1, :, 3] == 1).all(axis=1)
    payload = {}
    counts = []
    with (
        np.load(objective.CACHE / f"{m}.npz") as old,
        np.load(objective.CACHE / f"second_{m}.npz") as other,
    ):
        for g, book_ids in rosters.items():
            loc = np.searchsorted(ids, book_ids)
            full = has_raw[loc].all(axis=1)
            books = out[loc, :, :, :3].sum(axis=1)
            before = books[:, 0]
            for r, name in enumerate(RULES):
                earlier = (
                    old[g][:, objective.RULES.index(name)]
                    if name in objective.RULES
                    else other[g][:, objective.RULES2.index(name)]
                )
                np.testing.assert_allclose(
                    before[:, r, :2], earlier[:, :2] * NOTIONAL, atol=0.01, rtol=0
                )
                np.testing.assert_array_equal(before[:, r, 2], earlier[:, 2])
            payload[g] = books[full]
            # Each stock occurs at most once per book. Repeated orders are scenario weights.
            weights = np.bincount(loc[full].ravel(), minlength=len(ids))
            payload[g + "_counts"] = np.einsum("n,nrk->rk", weights, stats)
            counts.append(
                (
                    g,
                    len(loc),
                    int(full.sum()),
                    loc.shape[1],
                    int((~has_raw[np.unique(loc)]).sum()),
                )
            )
    CACHE.mkdir(parents=True, exist_ok=True)
    payload["coverage"] = np.array([x[1:] for x in counts])
    payload["groups"] = np.array([x[0] for x in counts])
    payload["missing_codes"] = z["code"][ids][~has_raw].astype(str)
    temp = CACHE / f"{m}-writing.npz"
    np.savez_compressed(temp, **payload)
    temp.replace(CACHE / f"{m}.npz")
    if not has_raw.all() or m % 100 == 12 or m == 202511:
        print(
            m,
            "missing contracts",
            int((~has_raw).sum()),
            "complete books",
            sum(x[2] for x in counts),
            flush=True,
        )


def main():
    set_num_threads(8)
    market = objective.market_inputs()
    prices = Quotes(objective.ROOT, market, verified_table)
    for path in sorted(objective.base.MONTHS.glob("*.npz")):
        m = int(path.stem.replace("-", ""))
        if not (CACHE / f"{m}.npz").exists():
            with np.load(path, allow_pickle=True) as f:
                month(dict(f), m, market, prices)
    for m, z in objective.base.prepare_2025(market, objective.GROUPS):
        if not (CACHE / f"{m}.npz").exists():
            month(z, m, market, prices)
        if m == 202511:
            break

    # A resumed run must publish the same source overlap counts as a fresh replay.
    for path in sorted((objective.ROOT / "data/pre289/raw").glob("*.csv")):
        prices.stock(path.stem)
    if prices.audit:
        audit = pd.DataFrame(
            prices.audit, columns=["code", "year", "overlap", "within_1cent", "added"]
        )
        audit.groupby("year")[["overlap", "within_1cent", "added"]].sum().to_csv(
            HERE / "quote_checks.csv", lineterminator="\n"
        )


if __name__ == "__main__":
    main()
