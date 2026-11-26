"""Replay both limits on identical original books. Monthly caches store book cash in CNY."""

import argparse
import os
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_stock_only_picks"))
from ledgers32 import MONTHS, OUTPUTS, SIZE, place
from replay32 import N, board, book_beta, charge, correlation, load, prepare

OUT = OUTPUTS / HERE.name
PERIODS = (5, 10, 15)
CELLS = list(product(PERIODS, range(2), range(3), range(2), range(4), range(2)))
SPECS = np.array(list(product(range(6), range(3), range(2), range(2))) + [(6, 0, 0, 0)])
NAMES = dict(
    r50="随机 50",
    r100="随机 100",
    large="高成交额 100",
    small="低成交额 100",
    highvol="高波动 100",
    lowvol="低波动 100",
    C03="工业 50",
    C08="信息技术 50",
    C02="原材料 50",
    C04="可选消费 50",
)
GROUPS = list(SIZE)


def menu():
    return pd.DataFrame(
        [
            dict(
                id=f"G{k:03}",
                period=p,
                schedule=["同步", "错峰"][s],
                action=["Delta", "固定0.05到边", "WW到边"][a],
                weekend=w,
                wed=["无", "低相关半数", "高相关半数", "随机半数"][l],
                beta=v,
                candidate=l != 3,
            )
            for k, (p, s, a, w, l, v) in enumerate(CELLS, 1)
        ]
    )


def tape(z):
    # Each closing position earns the move and financing up to its next valid close.
    px = z.close
    alive = np.isfinite(px) & (z.ticks[None, :] <= z.last[:, None])
    final = z.ticks[None, :] >= z.fix[:, None]
    valid = alive & (final | np.isfinite(z.delta))
    count = alive.cumsum(axis=1) - 1
    masks = alive.astype(int) + 2 * valid + 4 * (final & alive)
    masks += 8 * (z.p.dates[z.ii].dayofweek.to_numpy() == 2) + 16 * z.p.week[z.ii]
    for j, (p, s) in enumerate(product(PERIODS, range(2))):
        masks += (32 << j) * (((count + (z.phase[:, None] if s else 0)) % p) == 0)
    move = np.zeros_like(px)
    carry = move.copy()
    for i in range(len(px)):
        ok = np.flatnonzero(alive[i])
        move[i, ok[:-1]] = np.diff(px[i, ok])
        carry[i, ok[:-1]] = px[i, ok[:-1]] * 0.02 / 252
    fields = (px, z.delta, z.width, z.units, z.sd, z.adv, z.tape("limit"), z.mid, move, carry, masks)
    return np.ascontiguousarray(np.stack(fields, axis=-1))


def lists(z, g):
    ids = z.books[g]
    hi, lo = correlation(z.hist, ids)
    rng = np.random.default_rng([4001, z.m, GROUPS.index(g)])
    k = ids.shape[1] // 2
    rand = np.argsort(np.argsort(rng.random(ids.shape), axis=1), axis=1) < k
    masks = 2 * (lo < k) + 4 * (hi < k) + 8 * rand
    assert all(np.all(((masks & bit) != 0).sum(axis=1) == k) for bit in (2, 4, 8))
    return masks.astype(np.int32), book_beta(z.hist, ids)


@njit(cache=True, parallel=True)
def stock_paths(data, specs):
    cash = np.zeros((len(data), len(specs), 4))
    for i in prange(len(data)):
        for k in range(len(specs)):
            calendar, action, week, wed = specs[k]
            h = 0.0
            started = retry = False
            for t in range(data.shape[1]):
                px, goal, width, units, sd, adv, lim, mid, move, carry, flags = data[i, t]
                f = int(flags)
                if not f & 1:
                    continue
                if f & 2:
                    final = bool(f & 4)
                    due = started and not final and (calendar == 6 or bool(f & (32 << calendar)) or retry)
                    dest = h
                    if final or not started:
                        dest = 0.0 if final else goal
                    elif due or (wed and f & 8):
                        if action == 0:
                            dest = goal
                        else:
                            w = 0.05 if action == 1 else width
                            dest = min(max(h, goal - w), goal + w)
                    elif week and f & 16:
                        dest = min(max(h, goal - width), goal + width)
                    order = board(dest - h, h, final, units)
                    blocked = order * lim > 0.0
                    retry = due and blocked
                    if order != 0.0 and not blocked:
                        flat = abs(order) * px * (0.0002 if order > 0 else 0.0007)
                        cash[i, k, 0] += flat
                        cash[i, k, 1] += charge(order, px, sd, adv) - flat
                        h += order
                        started = True
                cash[i, k, 2] += h * carry
                cash[i, k, 3] += h * move
            if abs(h) > 1e-9:
                cash[i, k, 3] = np.nan
    return cash


@njit(cache=True, parallel=True)
def aggregate(stock, ids, masks):
    out = np.zeros((len(ids), 145, 4))
    for b in prange(len(ids)):
        for j, i in enumerate(ids[b]):
            for r in range(144):
                k = (r // 4) * 2 + int(bool(masks[b, j] & (1 << (r % 4))))
                for c in range(4):
                    out[b, r, c] += stock[i, k, c]
            for c in range(4):
                out[b, 144, c] += stock[i, 72, c]
    return out


def gpu_setup():
    # Allow project-local NVIDIA compiler/runtime wheels on Windows.
    if os.name == "nt":
        import sysconfig

        vendor = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
        if (vendor / "cuda_nvrtc/bin").is_dir():
            for part in ("cuda_nvrtc", "cuda_runtime"):
                folder = vendor / part / "bin"
                os.environ["PATH"] = str(folder) + os.pathsep + os.environ["PATH"]
                os.add_dll_directory(str(folder))
            os.environ.setdefault("CUDA_PATH", str(vendor / "cuda_runtime"))
    import cupy as cp

    module = cp.RawModule(code=(HERE / "risk.cu").read_text(), options=("--fmad=false",))
    return cp, {name: module.get_function(name) for name in ("pack", "risk50", "risk100")}


def overlay(cp, kernels, source, ids, masks, beta, reference_only=False):
    B, n = ids.shape
    days, fields, names = source.shape
    pad = ((n + 31) // 32) * 32
    out = np.empty((B, 1 if reference_only else 144, 4))
    batch = 16
    for start in range(0, B, batch):
        span = slice(start, min(start + batch, B))
        count = span.stop - span.start
        dest = cp.empty((count, days, fields, pad), dtype=np.float64)
        idx = cp.asarray(ids[span], dtype=np.int32)
        kernels["pack"](
            ((dest.size + 255) // 256,),
            (256,),
            (source, idx, dest, *map(np.int32, (names, days, n, pad, count))),
        )
        weights, mask = cp.asarray(beta[span]), cp.asarray(masks[span])
        result = cp.empty((count, 144, 4), dtype=np.float64)
        first = 4 if reference_only else 0
        kernels["risk" + str(n)](
            (1 if reference_only else 36, count),
            (128,),
            (dest, weights, mask, result, *map(np.int32, (days, n, first))),
        )
        out[span] = result[:, 4:5].get() if reference_only else result.get()
    return out


def cash_parts(parts, option):
    # All arrays end in [net, linear, impact, financing cost, stock P&L].
    net = option + parts[..., 3] - parts[..., 2] - parts[..., 0] - parts[..., 1]
    return np.concatenate((net[..., None], parts), axis=-1) * N


def history_checks(z, stock, groups):
    with np.load(place("20261124_cn_963_intraday/paths_final", z.m)) as old:
        np.testing.assert_array_equal(old["valid"], z.valid)
        names = old["names"].tolist()
        selected = [72] + [(j * 2 + 1) * 12 for j in range(3)]
        actual = cash_parts(stock[:, selected], z.option[:, None])
        expected = old["cash"][:, [names.index(s) for s in ("daily", "every5", "every10", "every15")]]
        err = max(
            np.abs(actual[..., 0] - expected[..., 0]).max(),
            np.abs(actual[..., 1] + actual[..., 2] - expected[..., 1]).max(),
        )
        assert err < 0.002, (z.m, err)
    ref = OUTPUTS / "20261125_cn_uniform_grid" / f"{z.m}.npz"
    if ref.exists():
        with np.load(ref) as f:
            names = f["ids"].tolist()
            cells = [CELLS.index((p, 1, 0, w, 0, 0)) for p in PERIODS for w in (0, 1)]
            keys = [f"{p:02d}-D-{tag}" for p in PERIODS for tag in ("0", "W")]
            for g, a in groups.items():
                expected = f[g][:, [names.index(s) for s in keys]]
                err = max(
                    err,
                    np.abs(a[:, cells, 0] - expected[..., 0]).max(),
                    np.abs(a[:, cells, 1:3].sum(axis=2) - expected[..., 1]).max(),
                )
                assert err < 0.002, (z.m, g, err)
    return err


def run(months):
    OUT.mkdir(exist_ok=True)
    menu().to_csv(HERE / "grid.csv", index=False, lineterminator="\n", encoding="utf-8-sig")
    cp, kernels = gpu_setup()
    panel = load()
    for m in months:
        path = OUT / f"{m}.npz"
        if path.exists():
            continue
        start = time.perf_counter()
        z = prepare(panel, m)
        data = tape(z)
        stock = stock_paths(data, SPECS)
        gpu = cp.asarray(np.ascontiguousarray(data.transpose(1, 2, 0)))
        groups = {}
        for g in GROUPS:
            ids = z.books[g]
            masks, weights = lists(z, g)
            raw = aggregate(stock, ids, masks)
            overlay_cash = overlay(cp, kernels, gpu, ids, masks, weights)
            option = z.option[ids].sum(axis=1, keepdims=True)
            # first 288 columns are the grid; last column daily
            group = np.empty((len(ids), 289, 5))
            group[:, :288:2] = cash_parts(raw[:, :144], option)
            group[:, 1:288:2] = cash_parts(overlay_cash, option)
            group[:, 288:] = cash_parts(raw[:, 144:], option)
            assert np.isfinite(group).all(), (m, g)
            groups[g] = group
            if m == months[0]:
                print(m, g, round(time.perf_counter() - start, 1), "s", flush=True)
        err = history_checks(z, stock, groups)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **groups, max_error_cny=err)
        tmp.replace(path)
        print(m, "complete", round(time.perf_counter() - start, 1), "s; matched CNY", err, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("months", type=int, nargs="*")
    args = parser.parse_args()
    set_num_threads(6)
    with threadpool_limits(limits=1, user_api="blas"):
        run(args.months or MONTHS)
