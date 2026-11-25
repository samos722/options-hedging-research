"""Complete the same two registered expansion menus on the eight missing portfolios."""

import sys
from pathlib import Path

import numpy as np
from numba import set_num_threads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261124_cn_tail_frontier"))
import families22 as newer
from families22 import old
import run_hybrids
from cohorts import GROUPS
from score_intraday import months

OUT = old.OUT.parent / HERE.name
EXTRA = tuple(g for g in GROUPS if g not in old.GROUP)
CAT = {21: old.catalog(), 22: newer.NAMES}


def folder(round_no, group):
    if round_no == 20:
        raise ValueError("Round 20 uses four named stock and ETF ledger stores")
    if group in EXTRA:
        return OUT / str(round_no)
    return old.OUT if round_no == 21 else newer.OUT


def main():
    set_num_threads(12)
    panel = old.load()
    funds = {code: old.fund(code) for code in old.CODES}
    for stage in CAT:
        (OUT / str(stage)).mkdir(parents=True, exist_ok=True)
    for y in range(2013, 2026):
        for m in months(y):
            z = None
            for stage in CAT:
                path = OUT / str(stage) / f"{m}.npz"
                if path.exists():
                    continue
                if z is None:
                    z = old.prepare(panel, m)
                if stage == 21:
                    daily, arr = run_hybrids.month(z, funds, EXTRA)
                else:
                    daily, arr = newer.month(z, funds, EXTRA, OUT / "21")
                tmp = path.with_suffix(".partial.npz")
                np.savez(tmp, names=CAT[stage], daily=daily, **dict(zip(EXTRA, np.split(arr, len(EXTRA)))))
                tmp.replace(path)
                del arr, daily
            print(m, flush=True)


if __name__ == "__main__":
    main()
