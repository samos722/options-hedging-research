"""Replay the complete crossed menu on each original monthly book."""

import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_beta_limits"))
import run42
from run40 import CELLS as CELLS40
from run40 import OUT as OUT40

prev = run42.prev
OUT = prev.OUTPUTS / HERE.name
CELLS = list(product(prev.PERIODS, range(2), "DFW", range(2), range(2)))
LABELS = [f"{p}{'R' if s else 'S'}{action}-{week}{beta}" for p, s, action, week, beta in CELLS]
MATCH40 = [
    (i, CELLS40.index((p, s, "DFW".index(a), 0, 0, 0)))
    for i, (p, s, a, w, b) in enumerate(CELLS)
    if p != 20 and w == 0 and b == 0
]
MATCH_WW = [
    (CELLS.index((p, 1, "W", 1, b)), prev.RULES.index(f"{p}WR"), b)
    for p in prev.PERIODS
    for b in range(2)
]


def run(months):
    OUT.mkdir(exist_ok=True)
    cp, kernels = run42.simulator(module96=True)
    panel = prev.load()
    gaps = prev.overnight_prices(panel)
    for m in months:
        dest = OUT / f"{m}.npz"
        if dest.exists():
            continue
        start = time.perf_counter()
        z = prev.prepare(panel, m)
        data, wt, week, parts = prev.make_inputs(z, gaps)
        source = cp.asarray(np.ascontiguousarray(data.transpose(1, 2, 0)))
        cov = prev.covariance(z, wt, cp)
        week = cp.asarray(week)
        daily = prev.cash_parts(parts, z.option)
        rec = {"ids": np.array(LABELS), "dates": z.p.dates[z.ii[wt]].to_numpy()}
        with (
            np.load(OUT40 / f"{m}.npz") as old40,
            np.load(prev.OUT / f"{m}.npz") as old41,
            np.load(run42.OUT / f"{m}.npz") as old42,
        ):
            for g in prev.GROUPS:
                ids = z.books[g]
                raw, w, _ = run42.replay(cp, kernels, source, cov, week, z, ids, 0, module96=True)
                cash = prev.cash_parts(raw, z.option[ids].sum(axis=1, keepdims=True))
                assert np.isfinite(cash).all() and np.isfinite(w).all()
                base = daily[ids].sum(axis=1)
                archive = old40[g]
                np.testing.assert_allclose(base, archive[:, -1], atol=0.002, rtol=0)
                new, old = zip(*MATCH40)
                np.testing.assert_allclose(cash[:, new], archive[:, old], atol=0.002, rtol=0)
                for beta, prior in ((0, old41), (1, old42)):
                    new, old = zip(*[(j, k) for j, k, b in MATCH_WW if b == beta])
                    np.testing.assert_allclose(cash[:, new], prior[g][:, old], atol=0.002, rtol=0)
                    np.testing.assert_array_equal(w[:, new], prior[g + "_week"][:, old])
                rec[g] = np.concatenate((cash, base[:, None]), axis=1)
                rec[g + "_week"] = w
                if m == months[0]:
                    print(m, g, round(time.perf_counter() - start, 1), flush=True)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, **rec)
        tmp.replace(dest)
        print(m, "completed", round(time.perf_counter() - start, 1), flush=True)
        del cov, source


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run([int(v) for v in sys.argv[1:]] or prev.MONTHS)
