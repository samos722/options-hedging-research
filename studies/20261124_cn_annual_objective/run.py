"""Replay the registered rules of both rounds on the annual report's books, on real and order-shuffled paths.

Book ledgers go to the ignored outputs folder; summarize.py scores them and applies the registered choices.
"""

import math
import sys
from pathlib import Path

import numpy as np
from numba import njit, prange
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for name in ("20261124_cn_index_overlay", "20261124_cn_one_sided"):
    sys.path.insert(0, str(HERE.parent / name))
import one_sided  # noqa: E402
import overlay as shared  # noqa: E402
from evaluate import memberships  # noqa: E402
from frontier import NOTIONAL, SHUFFLES, calendar_inputs, fee, market_inputs, reorder  # noqa: E402
from dynamic import lot_order, linear_fee
from inputs import date_table  # noqa: E402
from simulator import contract_terms  # noqa: E402

base = shared.base  # the frequency frontier study
CACHE = ROOT / "outputs" / HERE.name
ANNUAL_BOOKS = ROOT / "outputs" / "20261123_cn_book_risk"
GROUPS = base.GROUPS
KEEP = ("S", "sd", "adv", "mk", "lim", "dm", "history")
DAILY, EVERY, SLOW_SELLS, CHECK, PARTIAL, IDIO, LAG, BUY_CAP, SELL_CAP, EDGE = range(10)
FRI, MON, TUE, WED, THU, BIWEEK, WEDFRI = range(7)
NEVER = 9.0
MENU = [  # name, kind, first parameter, second parameter, check-day flag
    ("daily", DAILY, 0.0, 0.0, FRI),
    ("week05", CHECK, 0.05, NEVER, FRI),
    ("every5", EVERY, 5.0, 0.0, FRI),
    ("band03_slow_sells", SLOW_SELLS, 0.03, 0.0, FRI),
    ("wk_mon05", CHECK, 0.05, NEVER, MON),
    ("wk_tue05", CHECK, 0.05, NEVER, TUE),
    ("wk_wed05", CHECK, 0.05, NEVER, WED),
    ("wk_thu05", CHECK, 0.05, NEVER, THU),
    ("biweek05", CHECK, 0.05, NEVER, BIWEEK),
    ("week05_cap10", CHECK, 0.05, 0.10, FRI),
    ("partial20", PARTIAL, 0.2, 0.0, FRI),
    ("week05_idio", IDIO, 0.05, 0.0, FRI),
    ("biweek05_idio", IDIO, 0.05, 0.0, BIWEEK),
    ("lag5_idio", LAG, 5.0, 1.0, FRI),
    ("lag10_idio", LAG, 10.0, 1.0, FRI),
    ("lag5", LAG, 5.0, 0.0, FRI),
]
SECOND_ROUND = [  # neighbours of the week-end band, registered after the first round
    ("daily", DAILY, 0.0, 0.0, FRI),
    ("week05", CHECK, 0.05, NEVER, FRI),
    ("week00", CHECK, 0.0, NEVER, FRI),
    ("week03", CHECK, 0.03, NEVER, FRI),
    ("week08", CHECK, 0.08, NEVER, FRI),
    ("week05_cap15", CHECK, 0.05, 0.15, FRI),
    ("week05_cap20", CHECK, 0.05, 0.20, FRI),
    ("week05_cap30", CHECK, 0.05, 0.30, FRI),
    ("week05_buycap10", BUY_CAP, 0.05, 0.10, FRI),
    ("week05_sellcap10", SELL_CAP, 0.05, 0.10, FRI),
    ("wedfri05", CHECK, 0.05, NEVER, WEDFRI),
    ("week05_edge", EDGE, 0.05, 0.0, FRI),
]
RULES = [m[0] for m in MENU]
RULES2 = [m[0] for m in SECOND_ROUND]
PROBE = [("lag0", LAG, 0.0, 0.0, FRI)]  # must reproduce the daily ledger; dropped before saving


@njit(cache=True)
def phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


@njit(cache=True, parallel=True)
def ledger(spot, sd, adv, limit, flags, delta, d1, scale, cum, beta, fix, option, day, kinds, first, second, flag, phase, units=None):
    """Net P&L, trading cost, fills and a settled marker per contract and rule, in units of one contract's notional."""
    out = np.zeros((len(spot), len(kinds), 4 if units is None else 5))
    for i in prange(len(spot)):
        for r in range(len(kinds)):
            linear = 0.0
            kind, a, b, f = kinds[r], first[r], second[r], flag[r]
            q, pnl, cost, count, pending, anchor = 0.0, option[i], 0.0, 0, False, 0
            for t in range(1, spot.shape[1]):
                if day[i, t] < 0:
                    break
                price, prior = spot[i, t], spot[i, t - 1]
                pnl += q * ((price - prior) - 0.02 / 252 * prior)
                expiry = t >= fix[i]
                target = 0.0 if expiry else delta[i, t - 1]
                gap = target - q
                dest, due, full = target, False, True
                if count > 0 and not expiry:
                    if kind == EVERY:
                        due = (t + phase[i]) % int(a) == 0 or pending
                        dest = target if due else q
                    elif kind == SLOW_SELLS:
                        dest = target if gap > 0 or -gap > a else q
                    elif kind == CHECK:
                        dest = target if (flags[f, i, t] and abs(gap) > a) or abs(gap) > b else q
                    elif kind == BUY_CAP:
                        dest = target if (flags[f, i, t] and abs(gap) > a) or gap > b else q
                    elif kind == SELL_CAP:
                        dest = target if (flags[f, i, t] and abs(gap) > a) or -gap > b else q
                    elif kind == EDGE:
                        dest = q
                        if flags[f, i, t] and abs(gap) > a:
                            dest = target - a if gap > 0 else target + a
                    elif kind == PARTIAL:
                        dest = q + a * gap
                    elif kind == IDIO and not (flags[f, i, t] and abs(gap) > a):
                        full = False  # hedge the market-driven part of the move since the anchor
                        own = math.log(prior / spot[i, anchor]) - beta[i] * (cum[i, t - 1] - cum[i, anchor])
                        dest = phi(d1[i, t - 1] - own / scale[i, t - 1])
                    elif kind == LAG:
                        s = max(t - 1 - int(a), 0)
                        own = math.log(prior / spot[i, s])
                        if b > 0:
                            own -= beta[i] * (cum[i, t - 1] - cum[i, s])
                        dest = phi(d1[i, t - 1] - own / scale[i, t - 1])
                order = dest - q
                if units is not None:
                    order = lot_order(order, q, expiry, units[i,t-1], units[i,t])
                    dest = q + order
                blocked = (limit[i, t] > 0 and order > 0) or (limit[i, t] < 0 and order < 0)
                if blocked:
                    dest, order = q, 0.0
                pending = due and blocked
                if order != 0.0:
                    c = fee(order, price, sd[i, t], adv[i, t])
                    pnl -= c
                    cost += c
                    if units is not None:
                        linear += linear_fee(order, price)
                    count += 1
                    if full:
                        anchor = t - 1
                q = dest
                if expiry and q == 0.0:
                    out[i, r, 3] = 1.0
                    break
            if units is not None:
                out[i, r, 4] = linear
            out[i, r, 0], out[i, r, 1], out[i, r, 2] = pnl, cost, count
    return out


def tenor(dm):
    """Years to the anniversary and the cells where the option is alive, as in the contract terms."""
    offset, ordinal, anniversary = date_table(dm)
    tau = (anniversary[dm[:, 0] - offset, None] - ordinal[np.maximum(dm - offset, 0)]) / 365.0
    return tau, (dm > 0) & (tau > 0)


def moneyness(spot, sd, tau, active):
    sigma = np.where(active, sd * math.sqrt(252.0), 1.0)
    time = np.where(active, tau, 1.0)
    scale = np.maximum(sigma * np.sqrt(time), 1e-14)
    return (np.log(np.where(active, spot, 1.0)) + (0.02 + 0.5 * sigma**2) * time) / scale, scale


def factor(spot, day, sessions):
    """Cumulative equal-weight log return of the cohort by market session, read at each contract's quotes."""
    step = (day[:, 1:] >= 0) & (day[:, 1:] - day[:, :-1] == 1)
    change = np.log(spot[:, 1:][step] / spot[:, :-1][step])
    at = day[:, 1:][step]
    count = np.bincount(at, minlength=sessions)
    mean = np.divide(np.bincount(at, change, sessions), count, out=np.zeros(sessions), where=count > 0)
    return np.where(day >= 0, np.cumsum(mean)[np.maximum(day, 0)], 0.0)


def check_days(market, weekly, day, fix):
    weekday = market.index.dayofweek.to_numpy()
    week = market.index.isocalendar()
    key = (week.year.to_numpy() * 100 + week.week.to_numpy()).astype(np.int64)
    last = np.append(key[1:] != key[:-1], True)
    before = np.cumsum(last) - last
    valid = day >= 0
    at = np.maximum(day, 0)
    alive = valid & (np.arange(day.shape[1]) <= fix[:, None])  # the source marks its final session as a week end
    np.testing.assert_array_equal(weekly[alive], last[at][alive])
    flags = np.zeros((7,) + day.shape, bool)
    flags[FRI] = weekly
    for j, f in enumerate((MON, TUE, WED, THU)):
        flags[f] = valid & (weekday[at] == j)
    flags[BIWEEK] = weekly & (before[at] % 2 == 0)
    flags[WEDFRI] = weekly | flags[WED]
    return flags


def replay(z, month, market, menu=MENU):
    """All rules on the real path and the three shuffled paths: (path, contract, rule, 4)."""
    real = calendar_inputs({k: z[k] for k in KEEP[:6]}, market)[4]
    spot, sd, adv, limit, weekly, delta, _width, _gamma, fix, option, day = real
    flags = check_days(market, weekly.astype(bool), day, fix)
    tau, active = tenor(z["dm"])
    beta = shared.betas(z["history"], z["history"].mean(axis=0))
    phase = np.random.default_rng([9100, month]).integers(0, 420, size=len(spot))
    kinds, first, second, flag = (np.array([m[i] for m in menu + PROBE]) for i in (1, 2, 3, 4))
    out = []
    for path in ["real", *range(SHUFFLES)]:
        s, lim, d = spot, limit, delta
        if path != "real":
            key = np.random.default_rng([9200, month, path]).random(len(market))
            s = reorder(spot, day, fix, key)
            d, _w, again, payoff = contract_terms(z["dm"], s, sd, "anniversary")
            np.testing.assert_array_equal(again, fix)
            np.testing.assert_allclose(payoff, option, rtol=0, atol=1e-9)
            lim = np.zeros_like(limit)
        d1, scale = moneyness(s, sd, tau, active)
        np.testing.assert_allclose(ndtr(d1)[active], d[active], rtol=0, atol=1e-12)
        got = ledger(s, sd, adv, lim, flags, d, d1, scale, factor(s, day, len(market)), beta, fix, option, day,
                     kinds, first, second, flag, phase)
        np.testing.assert_allclose(got[:, -1, :2], got[:, 0, :2], rtol=0, atol=1e-9)  # zero lag is the daily rule
        out.append(got[:, :-1])
    return np.stack(out)


def reconcile(out, sample, month, shared_rules=("daily", "every5", "week05"), names=RULES):
    """Rows the frequency study kept, after checking the shared rules against both earlier contract ledgers."""
    with np.load(base.CACHE / f"{sample}_{month}.npz") as saved:
        earlier = [saved["real"], *saved["shuffled"]]
    with np.load(one_sided.CACHE / f"{sample}_{month}.npz") as saved:
        sided = [saved["real"], *saved["shuffled"]]
    mask = np.ones(out.shape[1], bool)
    if len(earlier[0]) != out.shape[1]:
        mask[:] = False
        j = 0
        for i in range(out.shape[1]):
            if j < len(earlier[0]) and abs(out[0, i, 0, 0] - earlier[0][j, 0, 0]) < 1e-12:
                mask[i] = True
                j += 1
        assert j == len(earlier[0])
    for k in range(len(out)):
        for rule in shared_rules:
            np.testing.assert_allclose(out[k][mask][:, names.index(rule), :3], earlier[k][:, base.RULES.index(rule)],
                                       rtol=0, atol=1e-9)
        rule = "band03_slow_sells"
        if rule in names:
            np.testing.assert_allclose(out[k][mask][:, names.index(rule), :3], sided[k][:, one_sided.RULES.index(rule), :3],
                                       rtol=0, atol=1e-9)
    return mask


def roster_month(z, month, market, sample):
    valid = np.flatnonzero(z["dm"][:, 0] == z["first_session"])
    out = replay({k: z[k][valid] for k in KEEP}, month, market)
    reconcile(out, sample, month)
    payload = {}
    columns = [RULES.index("daily"), RULES.index("week05")]
    with np.load(ANNUAL_BOOKS / f"{month}.npz") as published:
        for group, ids in memberships(z, month):
            if group not in GROUPS:
                continue
            loc = np.searchsorted(valid, ids)
            np.testing.assert_array_equal(valid[loc], ids)
            picked = out[:, loc]
            assert (picked[..., 3] > 0).all(), (group, month)
            books = picked[..., :3].sum(axis=2)
            np.testing.assert_allclose(books[0][:, columns, :2] * NOTIONAL, published[group][:, [0, 2], :2], rtol=0, atol=0.01)
            np.testing.assert_array_equal(books[0][:, columns, 2], published[group][:, [0, 2], 2])
            payload[group] = books[0]
            payload[group + "_shuffled"] = books[1:, :, :, :2].astype(np.float32)
    assert len(payload) == 2 * len(GROUPS)
    return payload


def outside_month(z, month, market):
    out = replay(z, month, market)
    mask = reconcile(out, "outside", month)
    kept = out[:, mask]
    assert (kept[..., 3] > 0).all(), month
    payload = {}
    for j, (group, names) in enumerate((("r50", 50), ("r100", 100))):
        rng = np.random.default_rng([9300, month, j, 1])  # the frequency study's draws for this sample
        ids = np.argsort(rng.random((500, kept.shape[1])), axis=1)[:, :names]
        books = kept[:, ids][..., :3].sum(axis=2)
        payload[group] = books[0]
        payload[group + "_shuffled"] = books[1:, :, :, :2].astype(np.float32)
    return payload


def save(payload, name):
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = CACHE / f"{name}-writing.npz"
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE / f"{name}.npz")
    print("settled", name, flush=True)


def second_roster(z, month, market, sample):
    valid = np.flatnonzero(z["dm"][:, 0] == z["first_session"])
    out = replay({k: z[k][valid] for k in KEEP}, month, market, SECOND_ROUND)
    payload = {}
    with np.load(CACHE / f"{month}.npz") as first:
        for group, ids in memberships(z, month):
            if group not in GROUPS:
                continue
            picked = out[:, np.searchsorted(valid, ids)]
            assert (picked[..., 3] > 0).all(), (group, month)
            books = picked[..., :3].sum(axis=2)
            np.testing.assert_allclose(books[0][:, :2], first[group][:, :2], rtol=0, atol=1e-9)  # daily and week05
            payload[group] = books[0]
            payload[group + "_shuffled"] = books[1:, :, :, :2].astype(np.float32)
    return payload


def second_outside(z, month, market):
    out = replay(z, month, market, SECOND_ROUND)
    mask = reconcile(out, "outside", month, ("daily", "week05"), RULES2)
    kept = out[:, mask]
    assert (kept[..., 3] > 0).all(), month
    payload = {}
    with np.load(CACHE / f"outside_{month}.npz") as first:
        for j, (group, names) in enumerate((("r50", 50), ("r100", 100))):
            rng = np.random.default_rng([9300, month, j, 1])
            ids = np.argsort(rng.random((500, kept.shape[1])), axis=1)[:, :names]
            books = kept[:, ids][..., :3].sum(axis=2)
            np.testing.assert_allclose(books[0][:, :2], first[group][:, :2], rtol=0, atol=1e-9)
            payload[group] = books[0]
            payload[group + "_shuffled"] = books[1:, :, :, :2].astype(np.float32)
    return payload


def main(second):
    market = market_inputs()
    tag = "second_" if second else ""
    roster, outside = (second_roster, second_outside) if second else (roster_month, outside_month)
    for path in sorted(base.MONTHS.glob("*.npz")):
        month = int(path.stem.replace("-", ""))
        if not (CACHE / f"{tag}{month}.npz").exists():
            with np.load(path, allow_pickle=True) as source:
                save(roster(dict(source), month, market, "roster"), f"{tag}{month}")
    for month, z in base.prepare_2025(market, GROUPS):
        if not (CACHE / f"{tag}{month}.npz").exists():
            save(roster(z, month, market, "y2025"), f"{tag}{month}")
        if month == 202511:
            break
    pending = [m for m in base.universe.MAIN if not (CACHE / f"{tag}outside_{m}.npz").exists()]
    if pending:
        for sample, month, z in shared.cohorts(market):
            if sample == "outside" and month in pending:
                save(outside(z, month, market), f"{tag}outside_{month}")


if __name__ == "__main__":
    main("--second" in sys.argv)
