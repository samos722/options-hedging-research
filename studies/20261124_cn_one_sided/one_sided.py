"""Replay slow rules applied to sells only, buys only, or both sides, on real and order-shuffled paths."""

import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261124_cn_index_overlay"))
import overlay as shared  # noqa: E402
from overlay import base, calendar_inputs, contract_terms, fee, market_inputs, reorder  # noqa: E402
from frontier import BAND, EVERY, SHUFFLES, WEEKEND  # noqa: E402

CACHE = ROOT / "outputs" / HERE.name
BOTH, SLOW_SELLS, SLOW_BUYS = 0, 1, 2
SLOW = [("every5", EVERY, 5.0), ("every10", EVERY, 10.0), ("band03", BAND, 0.03), ("band05", BAND, 0.05), ("week05", WEEKEND, 0.05)]
MENU = [("daily", -1, 0.0, BOTH)]
for side, tag in ((BOTH, ""), (SLOW_SELLS, "_slow_sells"), (SLOW_BUYS, "_slow_buys")):
    MENU += [(name + tag, kind, param, side) for name, kind, param in SLOW]
RULES = [m[0] for m in MENU]
KINDS, PARAMS, SIDES = (np.array([m[i] for m in MENU]) for i in (1, 2, 3))


@njit(cache=True, parallel=True)
def ledger(spot, sd, adv, limit, weekly, delta, fix, option, day, kinds, params, sides, phase):
    """Net P&L, cost, fills and time-average excess holding against the daily rule's target, per contract and rule."""
    out = np.zeros((len(spot), len(kinds), 5))
    for i in prange(len(spot)):
        for r in range(len(kinds)):
            kind, p, side = kinds[r], params[r], sides[r]
            q, pnl, cost, count, pending = 0.0, option[i], 0.0, 0, False
            excess, steps = 0.0, 0
            for t in range(1, spot.shape[1]):
                if day[i, t] < 0:
                    break
                price, prior = spot[i, t], spot[i, t - 1]
                pnl += q * ((price - prior) - 0.02 / 252 * prior)
                expiry = t >= fix[i]
                target = 0.0 if expiry else delta[i, t - 1]
                gap = target - q
                dest, due = target, False
                slow = side == BOTH or (side == SLOW_SELLS and gap < 0) or (side == SLOW_BUYS and gap > 0)
                if kind >= 0 and count > 0 and not expiry and slow:
                    if kind == EVERY:
                        due = (t + phase[i]) % int(p) == 0 or pending
                        dest = target if due else q
                    elif kind == BAND:
                        dest = target if abs(gap) > p else q
                    else:
                        dest = target if weekly[i, t] and abs(gap) > p else q
                order = dest - q
                if (limit[i, t] > 0 and order > 0) or (limit[i, t] < 0 and order < 0):
                    dest, order = q, 0.0
                pending = due and dest != target
                if order != 0.0:
                    c = fee(order, price, sd[i, t], adv[i, t])
                    pnl -= c
                    cost += c
                    count += 1
                q = dest
                if not expiry:
                    excess += (q - target) * price
                    steps += 1
                if expiry and q == 0.0:
                    out[i, r, 4] = 1.0
                    break
            out[i, r, 0], out[i, r, 1], out[i, r, 2] = pnl, cost, count
            out[i, r, 3] = excess / max(steps, 1)
    return out


def cohort(z, month, market, sample):
    keep = ("S", "sd", "adv", "mk", "lim", "dm")
    n = len(z["S"])
    phase = np.random.default_rng([9100, month]).integers(0, 420, size=n)
    real = calendar_inputs({k: z[k] for k in keep}, market)[4]
    spot, sd, adv, limit, weekly, delta, _w, _g, fix, option, day = real
    with np.load(base.CACHE / f"{sample}_{month}.npz") as saved:
        reference = saved["real"], saved["shuffled"]
    columns = [base.RULES.index(name) for name in ["daily"] + [s[0] for s in SLOW]]
    paths = []
    for path in ["real", *range(SHUFFLES)]:
        s, lim, d = spot, limit, delta
        if path != "real":
            key = np.random.default_rng([9200, month, path]).random(len(market))
            s = reorder(spot, day, fix, key)
            d, _width, again, payoff = contract_terms(z["dm"], s, sd, "anniversary")
            np.testing.assert_array_equal(again, fix)
            np.testing.assert_allclose(payoff, option, rtol=0, atol=1e-9)
            lim = np.zeros_like(limit)
        paths.append(ledger(s, sd, adv, lim, weekly, d, fix, option, day, KINDS, PARAMS, SIDES, phase))
    target = reference[0]
    mask = np.ones(n, bool)
    if len(target) != n:  # contracts the frontier study dropped as unsettled
        mask[:] = False
        j = 0
        for i in range(n):
            if j < len(target) and abs(paths[0][i, 0, 0] - target[j, 0, 0]) < 1e-12:
                mask[i] = True
                j += 1
        assert j == len(target)
    for k, out in enumerate(paths):  # daily plus the five two-sided rules must equal the frontier ledgers
        expected = reference[0] if k == 0 else reference[1][k - 1]
        np.testing.assert_allclose(out[mask][:, : len(columns), :3], expected[:, columns], rtol=0, atol=1e-9)
        assert (out[mask][:, :, 4] > 0).all(), (sample, month)
        sells = [RULES.index(r) for r in RULES if r.endswith("_slow_sells")]
        buys = [RULES.index(r) for r in RULES if r.endswith("_slow_buys")]
        if k:  # without limit blocks the one-sided rules sit on one side of the daily target
            assert out[mask][:, sells, 3].min() > -1e-12 and out[mask][:, buys, 3].max() < 1e-12
    last = np.log(spot[np.arange(n), fix])[mask]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{sample}_{month}.npz", real=paths[0][mask][:, :, :4],
                        shuffled=np.stack([p[mask][:, :, :4] for p in paths[1:]]), log_return=last)
    print(sample, month, int(mask.sum()), flush=True)


def main():
    market = market_inputs()
    for sample, month, z in shared.cohorts(market):
        if not (CACHE / f"{sample}_{month}.npz").exists():
            cohort(z, month, market, sample)


if __name__ == "__main__":
    main()
