"""Replay the fixed menu on exactly the original books, with cross-study controls."""
import sys
from pathlib import Path

import numpy as np
from numba import set_num_threads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_execution"))
import execution as ex
from replay_books import RULESET

obj = ex.objective
CACHE = obj.ROOT / "outputs" / HERE.name
MENU = [
    ("daily", ex.DAILY, 0.0), ("week05", ex.WEEK, .05), ("wedfri05", ex.TWICE, .05),
    ("band03_slow_sells", ex.SLOW_SELL, .03), ("ww300", ex.WW, 0.0),
    ("policy_band", ex.LPR, .05), ("gamma_band", ex.GAMMA, .05),
    ("week05_edge", ex.EDGE, .05), ("week00", ex.WEEK, 0.0),
]
for prefix, kind, widths in (("band", ex.BAND, (.005, .01, .02, .03)),
                             ("slow_sell", ex.SLOW_SELL, (.005, .01, .02)),
                             ("slow_buy", ex.SLOW_BUY, (.005, .01, .02))):
    for band in widths:
        tag = f"{band:.3f}"[2:].rstrip("0")
        MENU.append((prefix + tag, kind, band))
RULES = [r for r, _, _ in MENU]


def month(z, m, market, prices):
    rosters = {g: a for g, a in obj.memberships(z, m) if g in obj.GROUPS}
    assert set(rosters) == set(obj.GROUPS)
    ids = np.unique(np.concatenate([a.ravel() for a in rosters.values()]))
    sub = {k: z[k][ids] for k in ("S", "sd", "adv", "lim", "mk", "dm")}
    args = obj.calendar_inputs(sub, market)[4]
    spot, sd, adv, limit, week, delta, width, gamma, fix, option, day = args
    wed = obj.check_days(market, week, day, fix)[obj.WED]
    raw = np.stack([prices.stock(str(code))[0, np.maximum(d, 0)]
                    for code, d in zip(z["code"][ids], day, strict=True)])
    out, _ = ex.replay_menu(spot, sd, adv, limit, week, wed, delta, fix, option, day, raw,
                            np.full_like(raw, np.nan), np.array([k for _, k, _ in MENU]),
                            np.array([b for _, _, b in MENU]), width, gamma, market.easing.to_numpy())
    assert np.all(out[..., 3] == 1), f"Unsettled position in {m}"
    save = {"rules": np.array(RULES)}
    with (np.load(ex.CACHE / f"{m}.npz") as four, np.load(obj.ANNUAL_BOOKS / f"{m}.npz") as old,
          np.load(obj.CACHE / f"second_{m}.npz") as stage2):
        for g, a in rosters.items():
            loc = np.searchsorted(ids, a)
            assert a.shape[0] == 500
            # Each row is the same original book. Keep peak allocation below one group of books.
            books = np.stack([out[book, :, :, :3].sum(axis=0) for book in loc])
            np.testing.assert_allclose(books[:, :, :4], four[g], atol=.001, rtol=0)
            for r, rule in enumerate(RULES):
                if rule in RULESET:
                    np.testing.assert_allclose(books[:, 0, r], old[g][:, RULESET.index(rule)], atol=.001, rtol=0)
                if rule in obj.RULES2:
                    expected = stage2[g][:, obj.RULES2.index(rule)] * [ex.NOTIONAL, ex.NOTIONAL, 1]
                    np.testing.assert_allclose(books[:, 0, r], expected, atol=.001, rtol=0)
            save[g] = books[:, 1, :, :2]
    temporary = CACHE / f"{m}.partial.npz"
    np.savez(temporary, **save)
    temporary.replace(CACHE / f"{m}.npz")
    if m % 100 in (1, 12) or m == 202511:
        print(m, "reconciled", flush=True)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    set_num_threads(8)
    market = obj.market_inputs()
    prices = ex.Quotes(obj.ROOT, market, ex.verified_table)
    for path in sorted(obj.base.MONTHS.glob("*.npz")):
        m = int(path.stem.replace("-", ""))
        if not (CACHE / f"{m}.npz").is_file():
            with np.load(path, allow_pickle=True) as z:
                month(dict(z), m, market, prices)
    for m, z in obj.base.prepare_2025(market, obj.GROUPS):
        if m > 202511:
            break
        if not (CACHE / f"{m}.npz").is_file():
            month(z, m, market, prices)
        if m == 202511:
            break


if __name__ == "__main__":
    main()
