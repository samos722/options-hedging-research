"""Replay 22 from the same individual contracts and ETF cash mechanics as 21."""

from pathlib import Path
import sys
from itertools import product

import numpy as np
from numba import njit, prange, set_num_threads
from scipy.sparse import csr_matrix, vstack

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_tail_repair"))
import hybrid_ledger as old

sys.path.insert(0, str(old.HERE))

OUT = old.OUT.parent / HERE.name
PERIOD = (3, 7, 15, 20)
GUARD = ("base", "down", "both")
SELECT = ("all", "even", "raw25", "raw50", "raw75", "res25", "res50", "res75")
OVER = ("none", "159915_full", "159915_long", "159915_short", "510300_full", "510300_long", "510300_short")
SPECS = list(product(PERIOD, GUARD))
GRID = list(product(SELECT, SPECS, OVER))
NAMES = [f"{s}-{n}-{h}-{e}" for s, (n, h), e in GRID]
PRIOR = {"r100": "all-15-base-159915_full", "C03": "even-3-base-159915_full"}


def autocorr(history):
    left, right = history[:, :-1], history[:, 1:]
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    scale = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return np.divide((left * right).sum(axis=1), scale, out=np.full(len(left), np.inf), where=scale > 0)


def weights(z, portfolios=old.GROUP):
    hist = z.hist
    market = hist.mean(axis=0)
    beta = (hist @ market) / (market @ market) if market.any() else np.zeros(len(hist))
    scores = {"raw": autocorr(hist), "res": autocorr(hist - beta[:, None] * market)}
    mats = []
    for selection in SELECT:
        gs = []
        for group in portfolios:
            ids = z.books[group]
            if selection == "even":
                ids = np.sort(ids, axis=1)[:, 1::2]
            elif selection != "all":
                score = scores[selection[:3]]
                order = np.lexsort((z.p.codes[z.valid][ids], score[ids]), axis=1)
                count = ids.shape[1] * int(selection[3:]) // 100
                ids = np.take_along_axis(ids, order[:, :count], axis=1)
            gs.append(
                csr_matrix(
                    (np.ones(ids.size), (np.repeat(np.arange(len(ids)), ids.shape[1]), ids.ravel())),
                    shape=(len(ids), len(z.valid)),
                )
            )
        mats.append(vstack(gs).tocsr())
    return mats


@njit(cache=True)
def trend_flags(close, mid, vol):
    out = np.zeros(close.shape, np.int8)
    for i in range(len(close)):
        prev = older = 0.0
        for t in range(close.shape[1]):
            if prev > 0 and older > 0 and mid[i, t] > 0:
                change = np.log(mid[i, t] / prev)
                if change <= -vol[i] and prev < older:
                    out[i, t] = -1
                elif change >= vol[i] and prev > older:
                    out[i, t] = 1
            if np.isfinite(close[i, t]):
                older, prev = prev, close[i, t]
    return out


def active_dates(tape):
    # Drop only weekdays entering with zero ETF and a zero target. No cash flow on those dates.
    keep = []
    may_hold = False
    for t, row in enumerate(tape):
        weekend = bool(row[7])
        if t == 0 or t == len(tape) - 1 or weekend or may_hold:
            keep.append(t)
        tradable = row[6] > 0 and row[8] and np.isfinite(row[2])
        if tradable:
            may_hold = weekend
    return np.asarray(keep)


@njit(cache=True, parallel=True)
def fund_modes(targets, tape):
    books, specs, T = targets.shape
    out = np.empty((books, specs, 3, 3))
    for b in prange(books):
        for j in range(specs):
            target = targets[b, j]
            for mode in range(3):
                x = target if mode == 0 else (np.maximum(target, 0.0) if mode == 1 else np.minimum(target, 0.0))
                out[b, j, mode] = old.fund_path(x, tape, 1.0, 1, np.empty((0, 3)))
    return out


def month(z, funds, groups=old.GROUP, reference=old.OUT):
    mats = weights(z, groups)
    spec = [(2, 1, 0)] + [(0, n, 2 + GUARD.index(h)) for n, h in SPECS]
    flags = trend_flags(z.close, z.mid, z.hist.std(axis=1))
    cash, plan, _ = old.stock_run(z, spec, trend=flags)
    daily = mats[0] @ cash[:, 0]
    T = z.dt - z.start + 1
    gap = plan[:, :1, :T] - plan[:, 1:, :T]
    diff = (cash[:, 1:] - cash[:, :1]).reshape(len(cash), -1)
    out = np.empty((len(daily), len(SELECT), len(SPECS), len(OVER), 3))
    for j, W in enumerate(mats):
        out[:, j, :, 0] = daily[:, None, :] + (W @ diff).reshape(len(daily), len(SPECS), 3)
    for f, code in enumerate(old.CODES):
        beta, tape = old.fund_inputs(z, funds[code])
        ix = active_dates(tape)
        slim = np.ascontiguousarray(tape[ix])
        weighted = np.ascontiguousarray(gap[:, :, ix] * beta[:, None, None] * old.N).reshape(len(cash), -1)
        for j, W in enumerate(mats):
            targets = (W @ weighted).reshape(len(daily), len(SPECS), -1)
            extra = fund_modes(targets, slim)
            out[:, j, :, 1 + 3 * f : 4 + 3 * f] = out[:, j, :, :1] + extra
            # Independently replay all three ETF directions on the full calendar for a sampled book.
            jbook, jspec = (z.m + 17 * j) % len(daily), (z.m + j) % len(SPECS)
            full = np.zeros(T)
            full[ix] = targets[jbook, jspec]
            for mode, path in enumerate((full, np.maximum(full, 0.0), np.minimum(full, 0.0))):
                check = old.fund_path(path, tape, 1.0, 1, np.empty((0, 3)))
                np.testing.assert_allclose(check, extra[jbook, jspec, mode], rtol=1e-10, atol=1e-5)
    flat = out.reshape(len(daily), len(NAMES), 3)
    assert np.isfinite(flat).all() and (flat[:, :, 1] + 1e-4 >= flat[:, :, 2]).all()
    with np.load(reference / f"{z.m}.npz") as f:
        np.testing.assert_allclose(daily, f["daily"], atol=1e-5, rtol=1e-12)
        old_names = f["names"].tolist()
        for j, g in enumerate(groups):
            ref = f[g]
            for sel, n, overlay in product(("all", "even"), (3, 15), ("none", "159915_full", "510300_full")):
                code = overlay.split("_")[0]
                old_key = f"A{n}W_{100 if sel == 'all' else 50}_{code}_" + (
                    "0_none" if code == "none" else "100_weekend"
                )
                idx = NAMES.index(f"{sel}-{n}-base-{overlay}")
                np.testing.assert_allclose(
                    flat[500 * j : 500 * (j + 1), idx],
                    ref[:, old_names.index(old_key)],
                    rtol=1e-11,
                    atol=0.0001,
                )
    return daily, flat


if __name__ == "__main__":
    set_num_threads(12)
    panel = old.load()
    funds = {code: old.fund(code) for code in old.CODES}
    OUT.mkdir(parents=True, exist_ok=True)
    for m in panel.starts:
        if m == 201601:
            continue
        path = OUT / f"{m}.npz"
        if path.exists():
            continue
        d, values = month(old.prepare(panel, m), funds)
        tmp = path.with_suffix(".partial.npz")
        np.savez(tmp, names=NAMES, daily=d, **dict(zip(old.GROUP, np.split(values, 2))))
        tmp.replace(path)
        print(m, flush=True)
