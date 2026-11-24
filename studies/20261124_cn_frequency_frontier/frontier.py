"""Replay fifteen fixed-interval and fixed-band rules on real and order-shuffled price paths.

Per-contract ledgers go to the ignored outputs folder; choose.py forms books and applies the registered choice.
"""

import sys
from pathlib import Path

import numpy as np
from numba import njit, prange

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "20261124_cn_full_universe"))
sys.path.insert(0, str(HERE.parent / "20261123_cn_book_risk"))
import replay as universe  # noqa: E402
from replay_books import GROUPS, MONTHS, fixed_band, market_inputs, prepare_2025  # noqa: E402
from dynamic import fee, separate  # noqa: E402
from engine import calendar_inputs  # noqa: E402
from simulator import NOTIONAL  # noqa: E402

CACHE = ROOT / "outputs" / HERE.name
DAILY, EVERY, BAND, WEEKEND = 0, 1, 2, 3
MENU = (
    [("daily", DAILY, 0.0)]
    + [(f"every{n}", EVERY, float(n)) for n in (2, 3, 5, 7, 10, 15, 20)]
    + [(f"band{int(100 * h):02d}", BAND, h) for h in (0.01, 0.02, 0.03, 0.05, 0.08)]
    + [(f"week{int(100 * h):02d}", WEEKEND, h) for h in (0.03, 0.05, 0.08)]
)
RULES = [name for name, _, _ in MENU]
KINDS = np.array([kind for _, kind, _ in MENU])
PARAMS = np.array([param for _, _, param in MENU])
SHUFFLES = 3


@njit(cache=True, parallel=True)
def ledger(spot, sd, adv, limit, weekly, delta, fix, option, day, kinds, params, phase):
    """Net P&L, trading cost and fills per contract and rule, in units of one contract's notional."""
    out = np.zeros((len(spot), len(kinds), 4))
    for i in prange(len(spot)):
        for r in range(len(kinds)):
            kind, p = kinds[r], params[r]
            q, pnl, cost, count, pending = 0.0, option[i], 0.0, 0, False
            for t in range(1, spot.shape[1]):
                if day[i, t] < 0:
                    break
                price, prior = spot[i, t], spot[i, t - 1]
                pnl += q * ((price - prior) - 0.02 / 252 * prior)
                expiry = t >= fix[i]
                target = 0.0 if expiry else delta[i, t - 1]
                gap = target - q
                dest, due = target, False
                if count > 0 and not expiry:
                    if kind == EVERY:
                        due = (t + phase[i]) % int(p) == 0 or pending
                        dest = target if due else q
                    elif kind == BAND:
                        dest = target if abs(gap) > p else q
                    elif kind == WEEKEND:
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
                if expiry and q == 0.0:
                    out[i, r, 3] = 1.0
                    break
            out[i, r, 0], out[i, r, 1], out[i, r, 2] = pnl, cost, count
    return out


@njit(cache=True)
def reorder(spot, day, fix, key):
    """Reorder each contract's pre-expiry log returns by a key shared across contracts on the same market day."""
    out = spot.copy()
    for i in range(len(spot)):
        m = fix[i]
        change = np.log(spot[i, 1 : m + 1] / spot[i, :m])
        level = 0.0
        for t, j in enumerate(np.argsort(key[day[i, 1 : m + 1]])):
            level += change[j]
            out[i, t + 1] = np.exp(level)
        out[i, m] = spot[i, m]
    return out


def cohort(z, month, market, sample):
    keep = ("S", "sd", "adv", "mk", "lim", "dm")
    real = calendar_inputs({k: z[k] for k in keep}, market)[4]
    spot, sd, adv, limit, weekly, delta, _width, _gamma, fix, option, day = real
    phase = np.random.default_rng([9100, month]).integers(0, 420, size=len(spot))
    truth = ledger(spot, sd, adv, limit, weekly, delta, fix, option, day, KINDS, PARAMS, phase)
    if sample != "outside":  # the three settings that the published engine also implements
        engine = separate(*real, market.stress.to_numpy(), market.easing.to_numpy(), True)
        band = fixed_band(spot, sd, adv, limit, delta, fix, option, day)
        for rule, reference in (("daily", engine[:, 0]), ("week05", engine[:, 17]), ("band02", band)):
            mine = truth[:, RULES.index(rule)]
            np.testing.assert_allclose(mine[:, :2] * NOTIONAL, reference[:, :2], rtol=0, atol=0.01)
            np.testing.assert_array_equal(mine[:, 2], reference[:, 2])
    shuffled = np.empty((SHUFFLES,) + truth.shape)
    blank = np.zeros_like(z["lim"])
    for s in range(SHUFFLES):
        key = np.random.default_rng([9200, month, s]).random(len(market))
        path = reorder(spot, day, fix, key)
        assert np.abs(path[np.arange(len(spot)), fix] / spot[np.arange(len(spot)), fix] - 1).max() < 1e-9
        again = calendar_inputs(dict(S=path, sd=z["sd"], adv=z["adv"], mk=z["mk"], lim=blank, dm=z["dm"]), market)[4]
        np.testing.assert_array_equal(again[8], fix)
        np.testing.assert_allclose(again[9], option, rtol=0, atol=1e-9)
        shuffled[s] = ledger(again[0], sd, adv, again[3], weekly, again[5], fix, option, day, KINDS, PARAMS, phase)
    open_ = (truth[:, :, 3] > 0).all(axis=1) & (shuffled[:, :, :, 3] > 0).all(axis=(0, 2))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{sample}_{month}.npz", real=truth[open_, :, :3], shuffled=shuffled[:, open_, :, :3])
    print(sample, month, int(open_.sum()), "dropped", int((~open_).sum()), flush=True)


def main():
    market = market_inputs()
    for path in sorted(MONTHS.glob("*.npz")):
        month = int(path.stem.replace("-", ""))
        with np.load(path, allow_pickle=True) as source:
            z = dict(source)
        live = z["dm"][:, 0] == z["first_session"]
        cohort({k: z[k][live] for k in ("S", "sd", "adv", "mk", "lim", "dm")}, month, market, "roster")
    for month, z in prepare_2025(market, GROUPS):
        live = z["dm"][:, 0] == z["first_session"]
        cohort({k: z[k][live] for k in ("S", "sd", "adv", "mk", "lim", "dm")}, month, market, "y2025")
        if month == 202511:
            break
    panel = universe.load_panel()
    code = panel.stkcd.to_numpy()
    edges = np.concatenate([[0], np.flatnonzero(code[1:] != code[:-1]) + 1, [len(panel)]])
    bounds = {code[lo]: (lo, hi) for lo, hi in zip(edges[:-1], edges[1:])}
    sessions = market.index.strftime("%Y%m%d").astype(int).to_numpy()
    returns = universe.calendar_returns(panel, sessions[(sessions >= panel.day.min()) & (sessions <= panel.day.max())])
    for month in universe.MAIN:
        z, *_ = universe.month_inputs(panel, bounds, returns, market, month)
        outside = ~z["in_roster"]
        cohort({k: z[k][outside] for k in ("S", "sd", "adv", "mk", "lim", "dm")}, month, market, "outside")


if __name__ == "__main__":
    main()
