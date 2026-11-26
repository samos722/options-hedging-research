"""The cash and close-to-open basis match study 41, including the 2020 holiday vintage."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "20261125_cn_weekend_risk_half"
sys.path.insert(0, str(PREV))
import run41 as prev
from run40 import book_beta

OUT = prev.OUTPUTS / HERE.name


def frozen_rules():
    picks = pd.read_csv(PREV / "picks.csv")
    out = {}
    for r in picks.itertuples():
        label = r.id
        if label == "daily":
            label = max(
                ((r.random_years, r.random_gain_bp, r.random), (r.high_years, r.high_gain_bp, r.high)),
                key=lambda x: (x[0], x[1]),
            )[2]
        out[r.group] = prev.RULES.index(label)
    return out


def simulator(module96=False, *, market_only=False, size_grid=False):
    cp, _ = prev.gpu_setup()
    text = "#define DAILY_BETA\n" + (PREV / "greedy.cu").read_text(encoding="utf8")
    if module96:
        text = "#define MODULE96\n" + text
    if size_grid:
        if not module96 or market_only:
            raise ValueError("size grid requires the fixed-module replay")
        text = "#define SIZE_LIMIT_GRID\n" + text
    if market_only:
        if not module96:
            raise ValueError("market-only kernel requires the module grid")
        text = "#define MARKET_BETA_ONLY\n" + text
    text = text.replace('#include "overlay.cuh"', (HERE / "overlay.cuh").read_text(encoding="utf8"))
    module = cp.RawModule(code=text, options=("--fmad=false",))
    return cp, {k: module.get_function(k) for k in ("pack", "packcov", "sim50", "sim100")}


def replay(
    cp, ks, source, cov, week, z, ids, fixed, *, module96=False, market_beta=None, batch=40, size_grid=False
):
    days, _, names = source.shape
    nw = cov.shape[0]
    B, n = ids.shape
    if size_grid:
        policies, stat_fields = 36, 5
    else:
        policies = 48 if market_beta is not None else 96 if module96 else 29
        stat_fields = 0 if module96 else 3
    slots = np.ascontiguousarray(z.phase[ids], dtype=np.int32) if module96 else prev.phases(z, ids)
    weights = book_beta(z.hist, ids) if market_beta is None else market_beta[ids]
    pad = (n + 31) // 32 * 32
    raw = np.empty((B, policies, 4))
    we = np.empty((B, policies, nw), np.float32)
    stats = np.empty((B, policies, stat_fields)) if stat_fields else None
    for start in range(0, B, batch):
        span = slice(start, min(start + batch, B))
        k = span.stop - start
        idx = cp.asarray(ids[span], np.int32)
        t = cp.empty((k, days, 14, pad))
        cv = cp.empty((k, nw, n, pad))
        for key, src, dest, nt in [("pack", source, t, days), ("packcov", cov, cv, nw)]:
            ks[key](
                ((dest.size + 255) // 256,),
                (256,),
                (src, idx, dest, *map(np.int32, (names, nt, n, pad, k))),
            )
        cash = cp.empty((k, policies, 4))
        overnight = cp.empty((k, policies, nw), np.float32)
        metrics = cp.empty((k, policies, stat_fields) if stat_fields else 1)
        ks["sim" + str(n)](
            ((policies + 3) // 4, k),
            (128,),
            (
                t,
                cv,
                cp.asarray(slots[span]),
                week,
                cash,
                overnight,
                *map(np.int32, (days, n, nw)),
                cp.asarray(weights[span]),
                metrics,
                np.int32(fixed),
                np.int32(z.dt - z.start),
            ),
        )
        raw[span], we[span] = cash.get(), overnight.get()
        if stats is not None:
            stats[span] = metrics.get()
    return raw, we, stats


def run(months):
    OUT.mkdir(exist_ok=True)
    cp, ks = simulator()
    p = prev.load()
    gaps = prev.overnight_prices(p)
    fixed = frozen_rules()
    for m in months:
        path = OUT / f"{m}.npz"
        if path.exists():
            continue
        start = time.perf_counter()
        z = prev.prepare(p, m)
        data, wt, week, _ = prev.make_inputs(z, gaps)
        source = cp.asarray(np.ascontiguousarray(data.transpose(1, 2, 0)))
        cov = prev.covariance(z, wt, cp)
        week = cp.asarray(week)
        rows = {"live": z.dt - z.start}
        with np.load(prev.OUT / f"{m}.npz") as old:
            for g in prev.GROUPS:
                ids = z.books[g]
                j = fixed[g]
                parts, we, stats = replay(cp, ks, source, cov, week, z, ids, j)
                cash = prev.cash_parts(parts, z.option[ids].sum(axis=1, keepdims=True))
                np.testing.assert_allclose(cash[:, 28], old[g][:, j], atol=0.002, rtol=0)
                np.testing.assert_array_equal(we[:, 28], old[g + "_week"][:, j])
                assert np.isfinite(cash).all() and np.isfinite(we).all() and np.isfinite(stats).all()
                assert np.all(stats[:, 28, 0] == 0)
                rows[g] = cash[:, :28]
                rows[g + "_week"] = we[:, :28]
                rows[g + "_stats"] = stats
                if m == months[0]:
                    print(m, g, round(time.perf_counter() - start, 1), flush=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **rows)
        tmp.replace(path)
        print(m, "completed", round(time.perf_counter() - start, 1), flush=True)
        del cov, source


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run([int(m) for m in sys.argv[1:]] or prev.MONTHS)
