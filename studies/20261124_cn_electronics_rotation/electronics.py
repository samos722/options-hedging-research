"""Freeze each book's issuance exposures, then replay its staggered stock orders at the original fees."""
import sys
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_strict_annual"))
import replay as previous
from dynamic import book_risk

ex, obj = previous.ex, previous.obj
CACHE = obj.ROOT / "outputs" / HERE.name
GROUP = "ind_elec"
WIDTHS = {"015": .015, "020": .020, "025": .025, "ww": None}
GUARDS = ("none", "corr", "gamma", "either")
CONTROL = "b020_r1_none"
SETTINGS = {f"b{b}_r{n}_{g}": (b, n, g) for b, n, g in product(WIDTHS, (1, 2, 3), GUARDS)}
NEW = [r for r in SETTINGS if r != CONTROL]
MIX = ["mid_band", "even_A", "even_B", "split_A33", "split_A50", "split_A67"]
ALL = previous.RULES + NEW + MIX


def prepare(z, m, market, prices):
    ids = next(a for g, a in obj.memberships(z, m) if g == GROUP)
    assert ids.shape == (500, 50) and (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
    unique, loc = np.unique(ids, return_inverse=True)
    loc = loc.reshape(ids.shape)
    quotes = {k: z[k][unique] for k in ("S","sd","adv","lim","mk","dm")}
    args = obj.calendar_inputs(quotes, market)[4]
    day = args[-1]
    codes = z["code"][unique].astype(str)
    ranks = np.argsort(np.argsort(codes[loc], axis=1), axis=1)
    high = book_risk(z["history"], ids)
    assert (high.sum(axis=1) == 25).all()
    raw = np.stack([prices.stock(code)[0, np.maximum(d, 0)] for code, d in zip(codes, day, strict=True)])
    return args, raw, loc, ranks, high, ids


def cutoffs(args, band, period, phase, protection):
    _, _, _, _, _, _, ww, gamma, _, _, day = args
    base = np.clip(ww[:, :-1], .01, .04) if band == "ww" else WIDTHS[band]
    elapsed = day[:, 1:] - day[:, :1]
    multiplier = np.where(elapsed % period == phase, 1., 2.)
    if protection == "always":
        multiplier.fill(.5)
    elif protection == "gamma":
        multiplier[gamma[:, :-1]] = .5
    thresholds = np.zeros(ww.shape)
    thresholds[:, 1:] = base * multiplier
    return thresholds


def stock_path(args, raw, thresholds, kind=ex.SCHEDULED_BAND):
    spot, sd, adv, limit, week, delta, _, gamma, fix, opt, day = args
    out, _ = ex.replay_menu(spot, sd, adv, limit, week, week, delta, fix, opt, day, raw,
                            np.full_like(raw, np.nan), np.array([kind]), np.array([0.0]),
                            thresholds, gamma, np.empty(0, dtype=bool))
    assert np.all(out[:, 1, 0, 3] == 1), "Missing quote or open position in the original book"
    return out[:, 1, 0, :3]


def monthly(z, m, market, prices):
    args, raw, loc, ranks, high, _ = prepare(z, m, market, prices)
    paths = {}
    def sleeves(band, period, protection):
        # An always-protected stock checks every day regardless of its original batch.
        if protection == "always":
            period = 1
        key = band, period, protection
        if key not in paths:
            paths[key] = np.stack([stock_path(args, raw, cutoffs(args, band, period, phase, protection))
                                   for phase in range(period)], axis=1)
        phase = ranks % period
        return paths[key][loc, phase]

    daily = stock_path(args, raw, np.zeros_like(args[0]), ex.DAILY)[loc].sum(axis=1)
    results = []
    for band, period, guard in SETTINGS.values():
        stocks = sleeves(band, period, "gamma" if guard in ("gamma", "either") else "none")
        if guard in ("corr", "either"):
            stocks = np.where(high[:, :, None], sleeves(band, 1, "always"), stocks)
        results.append(stocks.sum(axis=1))
    cash = np.stack(results, axis=1)
    with np.load(previous.CACHE / f"{m}.npz") as z08:
        np.testing.assert_array_equal(z08["rules"], previous.RULES)
        prior = z08[GROUP]
        np.testing.assert_allclose(daily[:, :2], prior[:, 0], rtol=0, atol=.001)
        np.testing.assert_allclose(cash[:, list(SETTINGS).index(CONTROL), :2],
                                   prior[:, previous.RULES.index("band02")], rtol=0, atol=.001)
    tmp = CACHE / f"{m}.partial.npz"
    np.savez(tmp, rules=list(SETTINGS), cash=cash)
    tmp.replace(CACHE / f"{m}.npz")


def run_months(cache, compute, include_month=None, refresh=False):
    cache.mkdir(parents=True, exist_ok=True)
    market = obj.market_inputs()
    prices = ex.Quotes(obj.ROOT, market, ex.verified_table)
    for path in sorted(obj.base.MONTHS.glob("*.npz")):
        m = int(path.stem.replace("-", ""))
        if (include_month is None or include_month(m)) and (refresh or not (cache / f"{m}.npz").exists()):
            with np.load(path, allow_pickle=True) as z:
                compute(dict(z), m, market, prices)
            if m % 100 == 12:
                print("closed and reconciled", m, flush=True)
    for m, z in obj.base.prepare_2025(market, obj.GROUPS):
        if (include_month is None or include_month(m)) and (refresh or not (cache / f"{m}.npz").exists()):
            compute(z, m, market, prices)
        if m == 202511:
            break


if __name__ == "__main__":
    run_months(CACHE, monthly)
