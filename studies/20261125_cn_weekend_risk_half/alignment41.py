"""How often the initial high-vol names are still scheduled for a week-end later."""

from collections import defaultdict

import numpy as np
import pandas as pd
from run41 import GROUPS, HERE, MONTHS, PERIODS, first_weekends, load, phases, prepare


def alignment():
    panel = load()
    sums = defaultdict(lambda: np.zeros(2, np.int64))
    for month in MONTHS:
        z = prepare(panel, month)
        count = np.isfinite(z.close).cumsum(axis=1) - 1
        signal = (
            np.isfinite(z.delta)
            & np.isfinite(z.close)
            & (z.ticks > 0)
            & (z.ticks < z.dt - z.start)
        )
        week = z.p.week[z.ii]
        tables = {}
        for pi, p in enumerate(PERIODS):
            for early in (True, False):
                flags = signal & ((z.ticks <= p) if early else (z.ticks > p))
                row, col = np.nonzero(flags)
                key = row * p + ((-count[row, col]) % p)
                table = np.stack(
                    [
                        np.bincount(key, minlength=len(count) * p),
                        np.bincount(key[week[col]], minlength=len(count) * p),
                    ],
                    axis=-1,
                )
                tables[pi, early] = table.reshape(len(count), p, 2)
        for group in GROUPS:
            ids = z.books[group]
            alloc = phases(z, ids)
            for pi, p in enumerate(PERIODS):
                q = first_weekends(z, p)
                high = np.isin(alloc[:, pi, 1], (-q) % p)
                high_ids = ids[high]
                for arm, tag in enumerate("RH"):
                    offsets = alloc[:, pi, arm][high]
                    for early in (True, False):
                        counts = tables[pi, early][high_ids, offsets].sum(axis=0)
                        sums[
                            group, p, tag, "first_cycle" if early else "later_cycles"
                        ] += counts
    rows = [
        {
            "group": g,
            "period": p,
            "arm": a,
            "stage": stage,
            "regular_slots": n,
            "weekend_slots": k,
            "share": k / n,
        }
        for (g, p, a, stage), (n, k) in sums.items()
    ]
    pd.DataFrame(rows).to_csv(
        HERE / "weekday_alignment.csv", index=False, lineterminator="\n"
    )
    print("schedule audit", len(rows), "cells", flush=True)


if __name__ == "__main__":
    alignment()
