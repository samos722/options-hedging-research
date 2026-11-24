"""Offline reconstruction of Step 317. Validate every archived book before reporting a new term.

The schedule and stale exposures follow surviving final_book319.simulate(mv=None).
The positive marginal-risk selection follows final_book309's surviving greedy loop,
using the original 60-observation sample covariance on actual stock returns. AI-assisted.
Run the controls first (python random100.py old), then the anniversary (python random100.py new).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

from portfolio_methods import anniversary as ann
import split_policy as sp

HERE = Path(__file__).resolve().parents[1]
SEED = dict(h1617=2361, early=2362, late=2363, h1315=2364)


@njit
def select_g(history, x, can, threshold):
    """Select stocks using covariance-risk contributions on centered trailing daily returns."""
    n, width = history.shape
    pick = np.zeros(n, dtype=np.bool_)
    for iteration in range(10):
        combined = np.zeros(width)
        for i in range(n):
            if x[i] != 0:
                for d in range(width):
                    combined[d] += x[i] * history[i, d]
        risk = math.sqrt(np.dot(combined, combined) / width) / n
        if risk <= threshold:
            break
        contribution = np.zeros(n)
        for i in range(n):
            if can[i] and x[i] != 0:
                contribution[i] = x[i] * np.dot(history[i], combined)
        changed = False
        # This fixed 100-stock design resets up to 10 positive contributors per round.
        for entry in range(10):
            i = np.argmax(contribution)
            if contribution[i] <= 0:
                break
            changed = True
            pick[i] = True
            x[i] = 0.0
            contribution[i] = 0.0
        if not changed:
            break
    return pick


@njit(parallel=True)
def simulate(indices, periods, phases, spot, delta, sd, adv, lim, roll, life, weekly,
             drop, dateidx, codes, returns, first, threshold):
    nb, n = indices.shape
    output = np.zeros((nb, n, 7))
    for b in prange(nb):
        ids = indices[b]
        cmin = np.min(dateidx[ids, 0])
        cmax = cmin
        for i in range(n):
            cmax = max(cmax, dateidx[ids[i], life[ids[i]] - 1])
        ptr = np.zeros(n, dtype=np.int64)
        holding = np.zeros(n)
        xlast = np.zeros(n)
        pending = np.zeros(n, dtype=np.bool_)
        reg = np.zeros(n, dtype=np.bool_)
        tgt = np.zeros(n)
        for c in range(cmin, cmax + 1):
            active = np.zeros(n, dtype=np.bool_)
            can = np.zeros(n, dtype=np.bool_)
            q = holding.copy()
            x = np.zeros(n)
            for i in range(n):
                ix, t = ids[i], ptr[i]
                if t >= life[ix]:
                    continue
                if dateidx[ix, t] != c:
                    if t > 0:
                        x[i] = xlast[i]
                    continue
                active[i] = True
                tgt[i] = min(2.0, max(-2.0, delta[ix, t]))
                reg[i] = (t + phases[b, i]) % periods[b, i] == 0 or pending[i]
                if reg[i] or (weekly[ix, t] and abs(q[i] - tgt[i]) > .075):
                    q[i] = tgt[i]
                can[i] = weekly[ix, t] and t > 0 and not roll[ix, t]
                if not roll[ix, t]:
                    x[i] = (q[i] - tgt[i]) * spot[ix, t]
            if np.any(can):
                lo = max(0, c - 59)
                width = c - lo + 1
                history = np.empty((n, width))
                for i in range(n):
                    code = codes[ids[i]]
                    if c + 1 - max(first[code], lo) < 20:
                        x[i] = 0.0
                        if can[i] and abs(q[i] - tgt[i]) > .05:
                            q[i] = tgt[i]
                        can[i] = False
                    total = 0.
                    for d in range(width):
                        history[i, d] = returns[code, lo + d]
                        total += history[i, d]
                    for d in range(width):
                        history[i, d] -= total / width
                pick = select_g(history, x, can, threshold)
                for i in range(n):
                    if pick[i]:
                        q[i] = tgt[i]
            for i in range(n):
                if not active[i]:
                    continue
                ix, t = ids[i], ptr[i]
                if t == 0 or roll[ix, t]:
                    q[i] = tgt[i]
                trade = q[i] - holding[i]
                if trade * lim[ix, t] > 0:
                    q[i] = holding[i]
                    trade = 0.0
                if t > 0:
                    pending[i] = reg[i] and q[i] != tgt[i]
                size = abs(trade) * spot[ix, t]
                rp = math.sqrt(size * 3e6 / adv[ix, t] + 1e-10)
                fee = size * (.0002 if trade > 0 else .0007)
                impact = size * .2 * sd[ix, t] * rp * min(rp / math.sqrt(.001), 1.)
                gross = 0. if t == 0 else holding[i] * (spot[ix,t] - spot[ix,t-1] - .02 / 252 * spot[ix,t-1])
                output[b,i,0] += gross * 1e4
                output[b,i,1] += fee * 1e4
                output[b,i,2] += impact * 1e4
                if not drop[ix, t]:
                    output[b,i,3] += (gross - fee - impact) * 1e4
                output[b,i,4] += trade != 0.
                xlast[i] = (q[i] - tgt[i]) * spot[ix, t]
                holding[i] = q[i]
                ptr[i] += 1
        for i in range(n):
            output[b,i,5] = holding[i]
            output[b,i,6] = max(output[b,i,4] - 1, 0.)
            output[b,i,4] = output[b,i,6] * 252 / life[ids[i]]
    return output


def cuts():
    """Use the archived feature-table precision. One 2016-10 observation lies at the upper boundary."""
    pieces = []
    for part in ("h1617","early"):
        features = sp.P3 / f"final_book314/feats_{part}.csv"
        pieces.append(pd.read_csv(features, usecols=["sd"])["sd"].to_numpy())
    return np.quantile(np.concatenate(pieces), [1/3,2/3])


def run(part, clock, cut, threshold, limit=None):
    folder = sp.P3 / ("final_book292" if part == "h1315" else "final_book283")
    with np.load(folder / f"arr_{part}.npz", allow_pickle=True) as data:
        windows = data["window"].astype(str)
        a = {k:data[k] for k in sp.PATH_FIELDS}
    with np.load(folder / f"cal_{part}.npz") as data:
        z = dict(data)
    oldlife = a["mask"].sum(1).astype(np.int64)
    status = np.zeros(len(oldlife), int)
    if clock == "new":
        dates = ann.date_table(z["dm"])
        a["delta"], a["roll"], a["mask"], status, blocked, delay = ann.prepare(
            a["S"], a["sd"], a["lim"], z["dm"], oldlife, *dates)
        ann.verify_delta(a, z["dm"], oldlife, dates)
        ann.verify_exit(z["dm"], a["lim"], oldlife, dates, a["mask"], a["roll"], status, delay)
    life = a["mask"].sum(1).astype(np.int64)
    daily = sp.contract_results(*(a[k] for k in sp.PATH_FIELDS))[:,sp.DAILY]
    freq = np.array([10,20,40])[np.searchsorted(cut, a["sd"][:,0])]
    calendar = z["cal"]
    dateidx = np.searchsorted(calendar, z["dm"]).astype(np.int32)
    rng = np.random.default_rng(SEED[part])
    with np.load(sp.P3 / f"final_book317/book_{part}_100_b0.npz") as zold:
        original = dict(zold)
    labels = original["wins"].astype(str)
    results, validation = [], []
    for j,w in enumerate(labels):
        if limit is not None and j>=limit:
            break
        pool = np.flatnonzero(windows==w)
        members = pool[np.argsort(rng.random((500,len(pool))),axis=1)[:200,:100]]
        periods = freq[members]
        phases = np.zeros_like(periods)
        for p in (10,20,40):
            v = np.random.default_rng([9000,p,j]).integers(p,size=(500,100))[:200]
            phases[periods==p] = v[periods==p]
        ledgers = simulate(members, periods, phases, a["S"], a["delta"], a["sd"], a["adv"],
                           a["lim"], a["roll"], life, a["mk"], a["drop"], dateidx,
                           z["cidx"], z["Rc"], z["first"], threshold)
        out = sp.aggregate(ledgers[:,:,:5], daily[members])
        if clock == "old":
            errs={k:float(np.max(np.abs(out[k] - original[k][j]))) for k in ("V","Vx","Tr")}
            validation.append(dict(part=part,cohort=w,books=len(members),**errs))
        else:
            out["open_names"] = (ledgers[:,:,5] != 0.).sum(1)
            out["unsettled_names"] = (status[members] != 0).sum(1)
            out["Tr_old_life"] = (ledgers[:,:,6] * 252 / oldlife[members]).mean(1)
            results.append(out)
        if j % 10 == 0:
            print(part, w, clock, flush=True)
    if clock == "old":
        return pd.DataFrame(validation)
    data = {k:np.stack([r[k] for r in results]) for k in results[0]}
    rows=[]
    budgets=pd.read_csv(HERE/'anniversary_budgets.csv')
    for scope,keep in ann.scopes(part,labels):
        saved={k:v[keep] for k,v in data.items()}
        b=budgets.loc[(budgets.part==part)&(budgets.scope==scope),"budget"].item()
        row=sp.summarize("r100_G",part,0,scope,saved,labels[keep],b)
        if part in ("late","h1315"):
            ann.independently_check_stress(saved, labels[keep], b, row)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    clock = sys.argv[1]
    if clock not in ("old","new"): raise ValueError(clock)
    parts = sys.argv[2:3] or list(SEED)
    limit = int(sys.argv[3]) if len(sys.argv)>3 else None
    if clock == "new":
        controls=pd.concat([pd.read_csv(HERE/f"random100_old_{p}.csv") for p in SEED])
        for p in SEED:
            audit = controls[controls.part == p]
            with np.load(sp.P3 / f"final_book317/book_{p}_100_b0.npz") as archived:
                np.testing.assert_array_equal(audit.cohort.astype(str), archived["wins"].astype(str))
            assert audit.books.eq(200).all()
        assert controls[["V", "Vx"]].max().max() < .05 and controls.Tr.max() < 1e-6
    cut=cuts()
    with (sp.P3/"final_book283/calib.json").open() as f: threshold=.5*json.load(f)["100"]
    for part in parts:
        rows=run(part,clock,cut,threshold,limit)
        if limit is None:
            rows.to_csv(HERE/f"random100_{clock}_{part}.csv",index=False)
        print(rows.select_dtypes(include=np.number).max(), flush=True)
