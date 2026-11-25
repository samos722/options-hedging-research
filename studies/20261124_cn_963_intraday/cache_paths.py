"""Persist stock cash flows and pre-execution ETF order inputs once per vintage."""

import numpy as np
from numba import set_num_threads
from cohorts import load, prepare, CACHE
from stock_ledger import replay


def main():
    set_num_threads(8)
    p = load()
    folder = CACHE / "paths_final"
    folder.mkdir(exist_ok=True)
    for m in p.starts:
        if m == 201601 or (folder / f"{m}.npz").exists():
            continue
        z = prepare(p, m)
        names, cash, plans = replay(z)
        assert np.isfinite(cash).all() and np.isfinite(plans).all(), m
        tmp = folder / f"{m}.part.npz"
        np.savez(tmp, names=names, valid=z.valid, cash=cash, plans=plans)
        tmp.replace(folder / f"{m}.npz")
        print("closed", m, len(z.valid), flush=True)


if __name__ == "__main__":
    main()
