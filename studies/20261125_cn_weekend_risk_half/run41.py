"""Matched fixed-slot schedules and sequential weekend variance reduction, study 41."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_factorial288"))
from run40 import (
    GROUPS,
    MONTHS,
    NAMES,  # noqa: F401 - shared study inputs
    OUTPUTS,
    SIZE,  # noqa: F401 - shared study inputs
    N,
    board,
    cash_parts,
    gpu_setup,
    load,
    place,  # noqa: F401 - shared study inputs
    prepare,
    tape,
)

OUT = OUTPUTS / HERE.name
PERIODS = (5, 10, 15, 20)
RULES = [f"{p}{a}{arm}" for p in PERIODS for a in "DFW" for arm in "RH"]


def overnight_prices(p):
    """Open and close share the corrected panel's scale, including ex-dates."""
    cache = OUT / "gaps.npy"
    if cache.exists():
        return np.load(cache)
    cols = ["ts_code", "trade_date", "open", "close"]
    adjusted = np.full_like(p.close, np.nan)
    for path in sorted(
        (OUTPUTS / "20261124_cn_963_intraday").glob("daily_20*.parquet")
    ):
        quotes = pd.read_parquet(path, columns=cols)
        rows = p.dates.get_indexer(pd.to_datetime(quotes.trade_date, format="%Y%m%d"))
        stocks = pd.Index(p.codes).get_indexer(quotes.ts_code.str[:6])
        keep = (rows >= 0) & (stocks >= 0)
        rows, stocks = rows[keep], stocks[keep]
        q = quotes.loc[keep]
        op = q.open.to_numpy()
        good = (abs(q.close.to_numpy() - p.raw[rows, stocks]) < 0.0051) & (op > 0)
        adjusted[rows[good], stocks[good]] = (
            op[good] * p.factor[rows[good], stocks[good]]
        )
    close = pd.DataFrame(p.close).ffill().to_numpy()
    gap = adjusted[1:] - close[:-1]
    status = pd.read_parquet(
        OUTPUTS.parent / "data/cn_963_1430_close/prices_963_qfq.parquet",
        columns=["code", "date", "session_status"],
        filters=[("session_status", "=", "suspended")],
    )
    rows = p.dates.get_indexer(pd.to_datetime(status.date))
    names = pd.Index(p.codes).get_indexer(status.code)
    ok = (rows > 0) & (names >= 0)
    gap[rows[ok] - 1, names[ok]] = 0.0
    result = np.vstack([gap, np.full((1, len(p.codes)), np.nan)])
    np.save(cache, result)
    return result


@njit(cache=True)
def daily_path(data):
    count, days = data.shape[:2]
    holds = np.zeros((count, days))
    sums = np.zeros((count, 4))
    for i in range(count):
        h = 0.0
        for t in range(days):
            p = data[i, t]
            f = int(p[10])
            if f & 2:
                final = bool(f & 4)
                goal = 0.0 if final else p[1]
                order = board(goal - h, h, final, p[3])
                if order != 0 and order * p[6] <= 0:
                    value = abs(order) * p[0]
                    part = np.sqrt(value * N / p[5] + 1e-10)
                    sums[i, 0] += value * (0.0002 if order > 0 else 0.0007)
                    sums[i, 1] += value * (
                        0.2 * p[4] * part * min(1.0, part / np.sqrt(0.001))
                    )
                    h += order
            if f & 1:
                sums[i, 2] += h * p[9]
                sums[i, 3] += h * p[8]
            holds[i, t] = h
        assert abs(h) < 1e-9
    return holds, sums


def first_weekends(z, period):
    if z.m == 202001:
        # The January 31 reopening was cancelled January 27, after these books were issued.
        dates = (
            z.p.dates[z.start + 1 : z.start + period + 2]
            .union(pd.DatetimeIndex(["2020-01-31"]))
            .sort_values()[: period + 1]
        )
        weeks = dates.to_period("W-FRI")
        return np.flatnonzero(weeks[1:] != weeks[:-1]) + 1
    return np.flatnonzero(z.p.week[z.start + 1 : z.start + period + 1]) + 1


def phases(z, ids):
    B, n = ids.shape
    result = np.empty((B, 4, 2, n), dtype=np.int32)
    rank = np.argsort(np.argsort(-z.vols[ids], axis=1, kind="stable"), axis=1)
    for pi, period in enumerate(PERIODS):
        random = z.phase[ids] % period
        q = first_weekends(z, period)
        slots = np.isin(random, (-q) % period)
        high = rank < slots.sum(axis=1, keepdims=True)
        adjusted = random.copy()
        b1, i1 = np.nonzero(high & ~slots)
        b2, i2 = np.nonzero(slots & ~high)
        assert np.array_equal(b1, b2)
        adjusted[b1, i1], adjusted[b2, i2] = random[b2, i2], random[b1, i1]
        assert np.array_equal(np.isin(adjusted, (-q) % period), high)
        result[:, pi, 0], result[:, pi, 1] = random, adjusted
    return result


def make_inputs(z, gaps):
    t = tape(z)
    h, parts = daily_path(t)
    wt = np.flatnonzero(z.p.week[z.ii] & (z.ticks < z.dt - z.start))
    week = np.full(len(z.ticks), -1, np.int32)
    week[wt] = np.arange(len(wt))
    moves = gaps[z.ii[:, None], z.valid].T / z.strike
    counts = ((t[:, :, 10].astype(int) & 1) != 0).cumsum(axis=1) - 1
    data = np.concatenate(
        [t, counts[:, :, None], h[:, :, None], moves[:, :, None]], axis=2
    )
    return data, wt, week, parts


def covariance(z, wt, cp):
    end = z.p.ret_dates.get_indexer(z.p.dates[z.ii[wt]])
    assert np.all(end >= 60)
    hist = z.p.ret[(end[:, None] + np.arange(-60, 0))[:, :, None], z.valid].transpose(
        0, 2, 1
    )
    hist = np.ascontiguousarray(hist - hist.mean(axis=2, keepdims=True))
    return cp.asarray(np.ascontiguousarray((hist @ hist.transpose(0, 2, 1)) / 59.0))


def replay(cp, ks, data, cov, week, ids, slots):
    days, _, names = data.shape
    B, n = ids.shape
    nw = cov.shape[0]
    pad = (n + 31) // 32 * 32
    raw = np.empty((B, 24, 4))
    we = np.empty((B, 24, nw), np.float32)
    batch = 40
    for start in range(0, B, batch):
        span = slice(start, min(B, start + batch))
        count = span.stop - span.start
        idx = cp.asarray(ids[span], np.int32)
        t = cp.empty((count, days, 14, pad))
        cv = cp.empty((count, nw, n, pad))
        for key, src, dst, nt in [("pack", data, t, days), ("packcov", cov, cv, nw)]:
            ks[key](
                ((dst.size + 255) // 256,),
                (256,),
                (src, idx, dst, *map(np.int32, (names, nt, n, pad, count))),
            )
        cash = cp.empty((count, 24, 4))
        overnight = cp.empty((count, 24, nw), np.float32)
        ks["sim" + str(n)](
            (6, count),
            (128,),
            (
                t,
                cv,
                cp.asarray(slots[span]),
                week,
                cash,
                overnight,
                *map(np.int32, (days, n, nw)),
            ),
        )
        raw[span], we[span] = cash.get(), overnight.get()
    return raw, we


def run(months):
    OUT.mkdir(exist_ok=True)
    cp, _ = gpu_setup()
    mod = cp.RawModule(code=(HERE / "greedy.cu").read_text(), options=("--fmad=false",))
    ks = {k: mod.get_function(k) for k in ("pack", "packcov", "sim50", "sim100")}
    panel = load()
    gaps = overnight_prices(panel)
    for m in months:
        path = OUT / f"{m}.npz"
        if path.exists():
            continue
        start = time.perf_counter()
        z = prepare(panel, m)
        data, wt, week, parts = make_inputs(z, gaps)
        source = cp.asarray(np.ascontiguousarray(data.transpose(1, 2, 0)))
        cov = covariance(z, wt, cp)
        assert bool(cp.isfinite(cov).all())
        week = cp.asarray(week)
        rec = {"dates": z.p.dates[z.ii[wt]].to_numpy()}
        daily = cash_parts(parts, z.option)
        maxerr = 0.0
        with np.load(OUTPUTS / "20261125_cn_factorial288" / f"{m}.npz") as ref:
            for g in GROUPS:
                ids = z.books[g]
                base = daily[ids].sum(axis=1)
                err = np.max(np.abs(base - ref[g][:, -1, :]))
                assert err < 0.002, (m, g, err)
                maxerr = max(maxerr, err)
                raw, we = replay(cp, ks, source, cov, week, ids, phases(z, ids))
                option = z.option[ids].sum(axis=1, keepdims=True)
                rec[g] = np.concatenate(
                    [cash_parts(raw, option), base[:, None, :]], axis=1
                )
                assert np.isfinite(rec[g]).all(), (m, g)
                expected = np.isfinite(data[:, wt, 13])[ids].all(axis=1)
                assert np.array_equal(
                    np.isfinite(we), np.broadcast_to(expected[:, None, :], we.shape)
                )
                rec[g + "_week"] = we
                if m == months[0]:
                    print(m, g, round(time.perf_counter() - start, 1), flush=True)
        rec["daily_error_cny"] = maxerr
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **rec)
        tmp.replace(path)
        print(m, "complete", round(time.perf_counter() - start, 1), "s", flush=True)
        del cov, source


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("months", nargs="*", type=int)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.months or MONTHS)
