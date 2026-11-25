"""Close executions for the two ETF overlays with a full archived 13-year input history."""

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from scipy.sparse import csr_matrix
from cohorts import load, prepare, CACHE, GROUPS, N
from rules import legacy, FUND_STOCK, OVER

CODES = ("159915", "510300")
SOURCE = np.array([FUND_STOCK.index(r) for r, _, _, _ in OVER])
STEPS = np.array([v for _, _, v, _ in OVER])
BANDS = np.array([v for _, _, _, v in OVER])
SETTING_COUNT = len(OVER)


@njit(cache=True, parallel=True)
def execute(targets, denominators, end, week, can, ret, px, ref, overnight, sd, adv, volume):
    books = len(denominators)
    cash = np.zeros((books, SETTING_COUNT, 3))
    for b in prange(books):
        unit = denominators[b]
        for j in range(SETTING_COUNT):
            s = SOURCE[j]
            step = STEPS[j]
            threshold = BANDS[j] * unit
            value = net = cost = linear = 0.0
            for t in range(end + 1):
                if t:
                    net += value * ret[t] - abs(value) * (0.02 if value >= 0 else 0.08) / 252
                before = value * overnight[t] * ref[t]
                value *= 1 + ret[t]
                if volume[t] <= 0 or (not can[t] and t < end):
                    continue
                target = targets[b, s, t] * N
                if t == end or (step == 0 and not week[t]):
                    target = 0.0
                if t != end and ((step > 1 and t % step != 0) or abs(target - before) <= threshold):
                    continue
                if target == 0.0:
                    order = -value
                else:
                    qty = (
                        np.sign(target - before) * np.floor(abs(target - before) / (ref[t] * 100) + 0.5) * 100
                    )
                    order = qty * px[t]
                if order != 0:
                    root = np.sqrt(abs(order) / adv[t] + 1e-10)
                    lin = abs(order) * (0.0002 if order > 0 else 0.0007)
                    paid = lin + abs(order) * 0.2 * sd[t] * root * min(1.0, root / np.sqrt(0.001))
                    net -= paid
                    value += order
                    linear += lin
                    cost += paid
            cash[b, j, 0] = net if abs(value) < 1e-6 else np.nan
            cash[b, j, 1] = cost
            cash[b, j, 2] = linear
    return cash


def weights(z):
    ix = np.concatenate([b.ravel() for b in z.books.values()])
    row = np.concatenate(
        [np.repeat(np.arange(500) + j * 500, b.shape[1]) for j, b in enumerate(z.books.values())]
    )
    return csr_matrix((np.ones(len(ix)), (row, ix)), shape=(len(GROUPS) * 500, len(z.valid)))


def fund(code):
    df = pd.read_parquet(CACHE / f"fund_{code}.parquet").sort_index()
    df["r"] = df.adjusted.pct_change(fill_method=None)
    df["vol"] = df.r.rolling(20).std().shift()
    df["adv"] = df.amount.rolling(20).mean().shift()
    df["prev"] = df.raw.shift() / df.split
    return df


def monthly(z, fs, plans, cash, names):
    # At the known anniversary the equity target is zero for all live contracts.
    T = z.dt - z.start + 1
    W = weights(z)
    idx = [names.index(r) for r in FUND_STOCK]
    base = (W @ cash[:, idx, :].reshape(len(z.valid), -1)).reshape(-1, len(idx), 3)[:, SOURCE]
    den = np.repeat(list(GROUPS.values()), 500) * N
    gap = plans[:, :1, :T] - plans[:, 1:, :T]
    result = []
    for code, df in fs.items():
        pre = df.r.reindex(z.p.ret_dates[z.rid - 60 : z.rid]).to_numpy()
        tape = df.reindex(z.p.dates[z.ii[:T]])
        cols = ["r", "vol", "adv", "prev", "raw", "volume"]
        if not np.isfinite(pre).all() or not np.isfinite(tape[cols]).all().all() or tape.volume.iloc[-1] <= 0:
            raise ValueError(("incomplete ETF history", z.m, code))
        beta = legacy.obj.shared.betas(z.hist, pre)
        target = (W @ (beta[:, None, None] * gap).reshape(len(z.valid), -1)).reshape(-1, len(FUND_STOCK), T)
        ref = tape.mid.fillna(tape.prev).to_numpy()
        # Split-adjusted previous raw close is known at the decision. During the session shares are sized
        # with the last valid intraday quote or that pre-session reference when the archive lacks it.
        rr = tape.r.to_numpy().copy()
        rr[0] = 0.0
        can = np.isfinite(z.p.mid[z.ii[:T]]).any(axis=1)
        addition = execute(
            target,
            den,
            T - 1,
            z.p.week[z.ii[:T]],
            can,
            rr,
            tape.raw.to_numpy(),
            ref,
            1 / tape.prev.to_numpy(),
            tape.vol.to_numpy(),
            tape.adv.to_numpy(),
            tape.volume.to_numpy(),
        )
        assert np.isfinite(addition).all() and (addition[:, :, 1] + 1e-6 >= addition[:, :, 2]).all()
        result.append(base + addition)
    return np.concatenate(result, axis=1)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    set_num_threads(args.threads)
    p = load()
    folder = CACHE / "etf_final"
    folder.mkdir(exist_ok=True)
    fs = {c: fund(c) for c in CODES}
    labels = [f"ETF{c}_{r}_{tag}" for c in CODES for r, tag, _, _ in OVER]
    for j, m in enumerate(p.starts):
        if m == 201601 or j % args.parts != args.part or (folder / f"{m}.npz").exists():
            continue
        z = prepare(p, m)
        with np.load(CACHE / "paths_final" / f"{m}.npz") as f:
            np.testing.assert_array_equal(z.valid, f["valid"])
            out = monthly(z, fs, f["plans"], f["cash"], list(f["names"]))
        tmp = folder / f"{m}.part.npz"
        np.savez(tmp, names=labels, **dict(zip(GROUPS, np.split(out, len(GROUPS)))))
        tmp.replace(folder / f"{m}.npz")
        print(m, flush=True)


if __name__ == "__main__":
    main()
