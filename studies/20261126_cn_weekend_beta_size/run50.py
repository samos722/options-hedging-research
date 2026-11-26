"""Replay 36 weekend capacity and net beta settings on fixed study-46 modules."""

import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "20261126_cn_time_split"
sys.path.insert(0, str(HERE.parent / "20261125_cn_module96"))
from market44 import (
    MARKET_LABELS,
    MARKET_OUT,
    index_prices,
    market_window,
    stock_loadings,
)
from run44 import LABELS, prev, run42
from run44 import OUT as ORIGINAL

OUT = prev.OUTPUTS / HERE.name
CAPS = [0, 10, 25, 50, 75, 100]
# Values in percent of total book notional, in kernel order.
LIMITS = [(None, None), (0.75, 0.375), (1.5, 0.75), (3, 1.5), (1.5, 0), (1.5, 1.5)]
CELLS = list(product(CAPS, range(len(LIMITS))))
POLICIES = [f"Q{cap}-B{b}" for cap, b in CELLS]


def run(months):
    OUT.mkdir(exist_ok=True)
    cp, kernels = run42.simulator(module96=True, size_grid=True)
    picks = pd.read_csv(TRAIN / "picks.csv").set_index("group").id.to_dict()
    panel, price = prev.load(), index_prices()
    gaps = prev.overnight_prices(panel)
    for m in months:
        path = OUT / f"{m}.npz"
        if path.exists():
            continue
        tick = time.perf_counter()
        z = prev.prepare(panel, m)
        data, wt, week, parts = prev.make_inputs(z, gaps)
        source = cp.asarray(np.ascontiguousarray(data.transpose(1, 2, 0)))
        covariance = prev.covariance(z, wt, cp)
        week = cp.asarray(week)
        daily = prev.cash_parts(parts, z.option)
        weights = stock_loadings(z.hist, market_window(z, price))
        rec = {"ids": np.array(POLICIES), "dates": z.p.dates[z.ii[wt]].to_numpy(), "live": z.dt - z.start}
        with np.load(ORIGINAL / f"{m}.npz") as historical, np.load(MARKET_OUT / f"{m}.npz") as other:
            np.testing.assert_array_equal(rec["dates"], historical["dates"])
            np.testing.assert_array_equal(rec["dates"], other["dates"])
            for key in [*prev.GROUPS, "large_csi"]:
                market = key == "large_csi"
                g = "large" if market else key
                ids = z.books[g]
                base = picks[g][:-2]
                parts, weekends, metrics = run42.replay(
                    cp,
                    kernels,
                    source,
                    covariance,
                    week,
                    z,
                    ids,
                    LABELS.index(base + "00"),
                    module96=True,
                    size_grid=True,
                    market_beta=weights if market else None,
                )
                cash = prev.cash_parts(parts, z.option[ids].sum(axis=1, keepdims=True))
                basecash = daily[ids].sum(axis=1)
                original = historical[g]
                origweeks = historical[g + "_week"]
                np.testing.assert_allclose(basecash, original[:, -1], rtol=0, atol=0.002)
                for oldweek, cap in ((0, 0), (1, 50)):
                    for oldbeta, band in ((0, 0), (1, 2)):
                        idx = CELLS.index((cap, band))
                        if oldbeta and market:
                            j = MARKET_LABELS.index(base + f"{oldweek}M")
                            ref, wref = other[g][:, j], other[g + "_week"][:, j]
                        else:
                            j = LABELS.index(base + f"{oldweek}{oldbeta}")
                            ref, wref = original[:, j], origweeks[:, j]
                        np.testing.assert_allclose(cash[:, idx], ref, rtol=0, atol=0.002)
                        np.testing.assert_array_equal(weekends[:, idx], wref)
                assert np.isfinite(cash).all() and np.isfinite(metrics).all() and np.isfinite(weekends).all()
                assert (metrics[:, :, 1] <= metrics[:, :, 0]).all()
                assert (metrics[:, :6, :3] == 0).all() and (metrics[:, ::6, 3] == 0).all()
                if market:
                    np.testing.assert_allclose(cash[:, ::6], rec[g][:, :-1:6], rtol=0, atol=0.002)
                rec[key] = np.concatenate((cash, basecash[:, None]), axis=1)
                rec[key + "_week"] = weekends
                rec[key + "_stats"] = metrics
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **rec)
        tmp.replace(path)
        print(m, "complete", round(time.perf_counter() - tick, 1), flush=True)
        del source, covariance


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run([int(v) for v in sys.argv[1:]] or prev.MONTHS)
