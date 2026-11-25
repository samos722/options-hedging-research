"""Inventory-dependent risk triggers on the live book's 14:30 exposures and prior close marks."""

import sys
import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from scipy.special import ndtr
from market_sources import HERE
from cohorts import load, prepare, CACHE, N
from rules import fee, linear_fee, lot_order, correlation_ranks
from engine import book_beta

sys.path.insert(0, str(HERE.parent / "20261124_cn_book_trigger"))
from replay_trigger import select_risk
from book_cash import HARD


@njit(cache=True, parallel=True)
def run(ids, beta, high, sector, phase, ph20, period, dat, hist, week, due, opt, h0):
    B, n = ids.shape
    cash = np.zeros((B, 9, 3))
    for b in prange(B):
        members = ids[b]
        sec = sector[members]
        sizes = np.bincount(sec, minlength=11)
        for mode in range(9):
            q = np.zeros(n)
            opened = np.zeros(n, np.bool_)
            pending = np.zeros(n, np.bool_)
            done = np.zeros(n, np.bool_)
            target = np.zeros(n)
            dest = np.zeros(n)
            x = np.zeros(n)
            risk = np.zeros(n)
            can = np.zeros(n, np.bool_)
            chosen = np.zeros(n, np.bool_)
            due_i = np.zeros(n, np.bool_)
            score = np.zeros(n)
            want = np.zeros(n, np.bool_)
            last_x = np.zeros(n)
            net = opt[members].sum()
            equity = peak = cost = linear = 0.0
            stressed = False
            for t in range(len(week)):
                expiry = t >= due
                wk = week[t]
                res = np.zeros(11)
                pos = np.zeros(11)
                neg = np.zeros(11)
                for j in range(n):
                    i = members[j]
                    row = dat[t, i]
                    usable = row[8] > 0 and not done[j]
                    signal = usable and (row[9] > 0 or expiry)
                    target[j] = 0.0 if expiry else row[0]
                    gap = target[j] - q[j]
                    x[j] = last_x[j] if not signal and 5 <= mode <= 7 else 0.0
                    can[j] = chosen[j] = due_i[j] = want[j] = False
                    dest[j] = q[j]
                    if not signal:
                        score[j] = -1.0
                        continue
                    unconditional = expiry or not opened[j]
                    if mode == 0:
                        score[j] = (
                            -1.0
                            if unconditional
                            else abs(gap) * row[1] * row[4] * (1.5 if high[b, j] else 1.0)
                        )
                        want[j] = unconditional or abs(gap) > 0.05
                    elif mode <= 4:
                        if unconditional or (mode == 4 and stressed):
                            dest[j] = target[j]
                        elif wk >= 0:
                            dest[j] = min(max(q[j], target[j] - row[2]), target[j] + row[2])
                        if mode <= 3:
                            k = sec[j] if mode == 2 else 0
                            x[j] = (target[j] - dest[j]) * row[1] * beta[b, j]
                            res[k] += x[j]
                            pos[k] += max(0.0, x[j])
                            neg[k] -= min(0.0, x[j])
                    elif mode <= 7:
                        period_i = 20 if mode == 7 else period[i]
                        phase_i = ph20[b, j] if mode == 7 else phase[b, j]
                        due_i[j] = mode != 6 and (int(row[10] + phase_i) % period_i == 0 or pending[j])
                        want[j] = unconditional or due_i[j] or (mode != 6 and wk >= 0 and abs(gap) > 0.075)
                        can[j] = not want[j]
                        x[j] = -gap * row[1] if can[j] else 0.0
                    else:
                        dest[j] = target[j]
                if mode == 0:
                    kth = n - (n + 3) // 4
                    threshold = np.partition(score, kth)[kth]
                    ties = n - kth - np.sum(score > threshold)
                    for j in range(n):
                        selected = score[j] > threshold
                        if score[j] == threshold and ties > 0:
                            selected = True
                            ties -= 1
                        if want[j] or selected:
                            dest[j] = target[j]
                elif 1 <= mode <= 3:
                    need = np.zeros(11)
                    triggered = False
                    for k in range(11):
                        count = sizes[k] if mode == 2 else n
                        if abs(res[k]) > 0.015 * count:
                            triggered = True
                            need[k] = min(
                                1.0, (abs(res[k]) - 0.0075 * count) / (pos[k] if res[k] > 0 else neg[k])
                            )
                    if triggered:
                        if mode == 3:
                            left = abs(res[0]) - 0.0075 * n
                            for j in range(n):
                                row = dat[t, members[j]]
                                risk[j] = (
                                    fee(target[j] - dest[j], row[1], row[4], row[5]) / abs(x[j])
                                    if x[j] * res[0] > 0
                                    else np.inf
                                )
                            for j in np.argsort(risk, kind="mergesort"):
                                if left <= 0 or not np.isfinite(risk[j]):
                                    break
                                frac = min(1.0, left / abs(x[j]))
                                dest[j] += frac * (target[j] - dest[j])
                                left -= frac * abs(x[j])
                        else:
                            for j in range(n):
                                k = sec[j] if mode == 2 else 0
                                if x[j] * res[k] > 0:
                                    dest[j] += need[k] * (target[j] - dest[j])
                elif 5 <= mode <= 7:
                    if wk >= 0:
                        select_risk(members, hist[wk], x, can, h0 * (0.25 if mode == 6 else 0.5), chosen)
                    for j in range(n):
                        if want[j] or chosen[j]:
                            dest[j] = target[j]
                change = 0.0
                for j in range(n):
                    if done[j]:
                        continue
                    row = dat[t, members[j]]
                    if row[8] <= 0:
                        continue
                    carry = q[j] * row[7]
                    change += carry - row[11]
                    net += carry
                    if row[9] > 0 or expiry:
                        order = lot_order(dest[j] - q[j], q[j], expiry, row[6], row[6])
                        blocked = row[12] * order > 0
                        pending[j] = due_i[j] and blocked
                        if order != 0 and not blocked:
                            c = fee(order, row[3], row[4], row[5])
                            cost += c
                            linear += linear_fee(order, row[3])
                            net -= c
                            change -= c
                            q[j] += order
                            opened[j] = True
                        if expiry and abs(q[j]) < 1e-11:
                            done[j] = True
                        last_x[j] = 0.0 if done[j] else (q[j] - target[j]) * row[3]
                if mode == 4:
                    equity += change
                    peak = max(peak, equity)
                    dd = (peak - equity) / n
                    if dd > 0.02:
                        stressed = True
                    if dd < 0.01:
                        stressed = False
                if expiry and done.all():
                    break
            cash[b, mode, 0] = net * N if done.all() else np.nan
            cash[b, mode, 1] = cost * N
            cash[b, mode, 2] = linear * N
    return cash


def tape(z):
    usable = np.isfinite(z.close)
    prev = pd.DataFrame(z.close).T.ffill().shift().T.to_numpy()
    carry = np.where(np.isfinite(prev), z.close - prev - 0.02 / 252 * prev, 0.0)
    tau = np.maximum(z.tau, 0)
    d1 = (np.log(z.close) + (0.02 + 126 * z.sd**2) * tau) / z.scale
    marks = z.close * ndtr(d1) - np.exp(-0.02 * tau) * ndtr(d1 - z.scale)
    maturity = np.arange(len(z.ii))[None, :] >= z.fix[:, None]
    marks = np.where(maturity, np.maximum(z.close[np.arange(len(z.valid)), z.fix, None] - 1, 0), marks)
    prior = pd.DataFrame(marks).T.ffill().shift().T.to_numpy()
    prior[:, 0] = z.premium
    data = np.stack(
        [
            z.delta,
            z.mid,
            z.width,
            z.close,
            z.sd,
            z.adv,
            z.units,
            carry,
            usable,
            np.isfinite(z.delta),
            usable.cumsum(axis=1) - 1,
            marks - prior,
            z.tape("limit"),
        ],
        axis=2,
    ).transpose(1, 0, 2)
    wk = np.full(len(z.ii), -1)
    days = np.flatnonzero(z.p.week[z.ii])
    wk[days] = np.arange(len(days))
    # All eligible names have at least 250 prior observed returns, hence pass the archived 20-day age gate.
    h = np.stack([z.p.ret[z.rid + d - 60 : z.rid + d, z.valid].T for d in days])
    h -= h.mean(axis=2, keepdims=True)
    return np.ascontiguousarray(np.nan_to_num(data)), h, wk


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    set_num_threads(args.threads)
    p = load()
    folder = CACHE / "risk"
    folder.mkdir(exist_ok=True)
    for num, m in enumerate(p.starts):
        if m == 201601 or (folder / f"{m}.npz").exists() or num % args.parts != args.part:
            continue
        z = prepare(p, m)
        data, h, wk = tape(z)
        sectors = np.unique(p.industry[z.valid], return_inverse=True)[1]
        periods = np.select([z.sd[:, 0] < 0.0223, z.sd[:, 0] < 0.0289], [10, 20], 40)
        tables = {}
        with np.load(CACHE / "paths_final" / f"{m}.npz") as f:
            daily = f["cash"][:, list(f["names"]).index("daily")]
        for g, ids in z.books.items():
            ph = np.zeros_like(ids)
            for k in (10, 20, 40):
                idx = (m // 100 - 2013) * 12 + m % 100 - 1
                v = np.random.default_rng([9000, k, idx]).integers(k, size=ids.shape)
                ph[periods[ids] == k] = v[periods[ids] == k]
                if k == 20:
                    ph20 = v
            threshold = 0.0002508591232163414 if g == "r50" else 0.000220669181424236
            out = run(
                ids,
                book_beta(z.hist, ids),
                correlation_ranks(z.hist, ids)[0] < ids.shape[1] // 2,
                sectors,
                ph,
                ph20,
                periods,
                data,
                h,
                wk,
                z.dt - z.start,
                z.option,
                threshold,
            )
            np.testing.assert_allclose(out[:, -1], daily[ids].sum(axis=1), rtol=1e-11, atol=0.002)
            assert np.isfinite(out).all()
            tables[g] = out[:, :-1]
        tmp = folder / f"{m}.part.npz"
        np.savez(tmp, names=HARD, **tables)
        tmp.replace(folder / f"{m}.npz")
        print(m, flush=True)


if __name__ == "__main__":
    main()
