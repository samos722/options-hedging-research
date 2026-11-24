"""Replay common cohorts. Monthly matched ledgers stay in the ignored local outputs."""

import argparse
import sys
from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, set_num_threads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261123_cn_portfolio_rotation"))
from compare import (
    BOOKS,
    METHODS,
    MONTHS,
    ROOT,
    allocations,
    market_inputs,
    memberships,
    prepare_2025,
)
from compare import (
    CACHE as PREVIOUS,
)
from dynamic import book_risk, fee, priority, separate
from engine import NEW, book_beta, calendar_inputs, portfolio
from simulator import NOTIONAL

GROUPS = (
    "r50",
    "r100",
    "div",
    "large",
    "small",
    "highvol",
    "ind_equip",
    "ind_mat",
    "ind_elec",
    "lowvol",
)
RULESET = METHODS + NEW
CACHE = ROOT / "outputs" / HERE.name


@njit(cache=True)
def periodic(spot, sd, adv, lim, week, delta, fix, option, day):
    out = np.zeros((len(spot), 12, 4))
    for i in range(len(spot)):
        for s in range(12):
            p = 5 if s < 5 else 7
            ph = s if s < 5 else s - 5
            q, costs, n, pending, net = 0.0, 0.0, 0, False, option[i]
            for t in range(1, day.shape[1]):
                if day[i, t] < 0:
                    break
                prior = spot[i, t - 1]
                net += q * (spot[i, t] - prior - 0.02 / 252 * prior)
                expiry = t >= fix[i]
                target = 0.0 if expiry else delta[i, t - 1]
                due = (t + ph) % p == 0 or pending
                dest = (
                    target
                    if expiry
                    or n == 0
                    or due
                    or (week[i, t] and abs(target - q) > 0.05)
                    else q
                )
                gap = dest - q
                if (lim[i, t] > 0 and gap > 0) or (lim[i, t] < 0 and gap < 0):
                    dest = q
                pending = due and dest != target
                if dest != q:
                    c = fee(dest - q, spot[i, t], sd[i, t], adv[i, t])
                    net -= c
                    costs += c
                    n += 1
                    q = dest
                if expiry and q == 0:
                    out[i, s, 3] = day[i, t]
                    break
            out[i, s, 0], out[i, s, 1], out[i, s, 2] = (
                net * NOTIONAL,
                costs * NOTIONAL,
                n,
            )
    return out


def monthly(z, month, market):
    rosters = {g: v for g, v in memberships(z, month) if g in GROUPS}
    assert set(rosters) == set(GROUPS)
    unique = np.unique(np.concatenate([v.ravel() for v in rosters.values()]))
    sub = {
        k: z[k][unique]
        for k in ("S", "sd", "adv", "mk", "lim", "dm", "industry", "history")
    }
    data, week, due, option, args, _dates, first, ticks = calendar_inputs(sub, market)
    spot, sd, adv, lim, wk, delta, _width, _gamma, fix, _opt, day = args
    single = separate(*args, market.stress.to_numpy(), market.easing.to_numpy(), True)
    periodic_slots = periodic(spot, sd, adv, lim, wk, delta, fix, option, day)
    assert (periodic_slots[:, :, 3] > 0).all() and (single[:, :, 3] > 0).all()
    sectors = np.unique(sub["industry"].astype(str), return_inverse=True)[1]
    fixed = fixed_band(spot, sd, adv, lim, delta, fix, option, day)
    payload = {}
    with np.load(PREVIOUS / f"{month}.npz") as prev:
        for g in GROUPS:
            ids = rosters[g]
            loc = np.searchsorted(unique, ids)
            high = book_risk(sub["history"], loc)
            phase = np.arange(ids.shape[1]) % 3
            slot = [
                0,
                None,
                17,
                1,
                None,
                None,
                None,
                None,
                2,
                3 + phase,
                np.where(high, 0, 3 + phase),
                6 + phase,
                9,
                10,
                np.where(high, 14 + phase, 11 + phase),
                None,
                18,
                19,
                np.where(high, 1, 17),
                20,
                np.where(high, 22, 21),
            ]
            result = np.empty((len(ids), len(RULESET), 3))
            assert len(slot) == len(METHODS)
            allocation = allocations(g, ids, z["history"], month)
            # Fixed 0.02 band uses the standard separate periodic engine below.
            for r, s in enumerate(slot):
                if s is not None:
                    result[:, r] = single[loc, s, :3].sum(axis=1)
                elif r == 1:
                    result[:, r] = fixed[loc].sum(axis=1)
                elif r in (4, 5, 6, 7):
                    a = allocation[r]
                    result[:, r] = np.where(
                        (a == 0)[:, :, None],
                        single[loc, 0, :3],
                        periodic_slots[loc, np.maximum(a - 4, 0), :3],
                    ).sum(axis=1)
                else:
                    ranked = priority(
                        loc,
                        high,
                        ticks,
                        spot,
                        sd,
                        adv,
                        lim,
                        delta,
                        np.full(len(spot), first + due, np.int32),
                        option,
                        first,
                    )
                    assert (ranked[:, 3] > 0).all()
                    result[:, r] = ranked[:, :3]
            if g in prev:
                np.testing.assert_allclose(
                    result[:, : len(slot), 0], prev[g][:, :, 0], rtol=0, atol=0.001
                )
                np.testing.assert_array_equal(
                    result[:, : len(slot), 2], prev[g][:, :, 1]
                )
            elif month < 202500:
                with np.load(BOOKS / f"{month // 100}-{month % 100:02}.npz") as old:
                    np.testing.assert_allclose(
                        result[:, :8, 0], old[g][0, 1, :, :, 0].T, atol=0.001, rtol=0
                    )
            beta = book_beta(sub["history"], loc)
            modes = np.arange(4)
            new = portfolio(loc, beta, sectors, data, week, due, option, modes)
            assert (new[:, :, 3] > 0).all(), (g, month, new[:, :, 3].min())
            if g.startswith("ind_"):
                np.testing.assert_array_equal(new[:, 0], new[:, 1])
            control = portfolio(
                loc[:2], beta[:2], sectors, data, week, due, option, np.array([4])
            )
            np.testing.assert_allclose(
                control[:, 0, :3], result[:2, 0], rtol=0, atol=0.001
            )
            result[:, len(slot) :] = new[:, :, :3]
            assert np.isfinite(result).all() and (result[:, :, 1:] >= 0).all()
            payload[g] = result
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / f"{month}-writing.npz"
    np.savez(tmp, **payload)
    tmp.replace(CACHE / f"{month}.npz")


@njit(cache=True)
def fixed_band(spot, sd, adv, lim, delta, fix, option, day):
    output = np.zeros((len(spot), 3))
    for i in range(len(spot)):
        q, net, costs, trades = 0.0, option[i], 0.0, 0
        for t in range(1, day.shape[1]):
            if day[i, t] < 0:
                break
            prior = spot[i, t - 1]
            net += q * (spot[i, t] - prior - 0.02 / 252 * prior)
            expiry = t >= fix[i]
            target = 0.0 if expiry else delta[i, t - 1]
            gap = target - q
            if (
                (expiry or trades == 0 or abs(gap) > 0.02)
                and not ((lim[i, t] > 0 and gap > 0) or (lim[i, t] < 0 and gap < 0))
                and gap
            ):
                c = fee(gap, spot[i, t], sd[i, t], adv[i, t])
                costs += c
                net -= c
                trades += 1
                q = target
            if expiry and q == 0:
                break
        output[i, 0], output[i, 1], output[i, 2] = (
            net * NOTIONAL,
            costs * NOTIONAL,
            trades,
        )
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=201301)
    parser.add_argument("--end", type=int, default=202511)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    set_num_threads(min(get_num_threads(), args.threads))
    market = market_inputs()
    for path in sorted(MONTHS.glob("*.npz")):
        m = int(path.stem.replace("-", ""))
        if (
            args.start <= m <= min(202412, args.end)
            and not (CACHE / f"{m}.npz").exists()
        ):
            with np.load(path) as z:
                monthly(dict(z), m, market)
            print("Settled", m, flush=True)
    if args.end >= 202501:
        for m, z in prepare_2025(market, GROUPS):
            if (
                args.start <= m <= min(args.end, 202511)
                and not (CACHE / f"{m}.npz").exists()
            ):
                monthly(z, m, market)
                print("Settled", m, flush=True)
            if m >= min(args.end, 202511):
                break


if __name__ == "__main__":
    main()
