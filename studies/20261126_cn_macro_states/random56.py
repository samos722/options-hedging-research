# Added after the main results: eight more random draws of "one Wednesday in three", to see how much a single random control moves.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
import summary52  # noqa: E402
from states56 import GROUPS, MONTHS, OUT, PERIOD, inputs, replay, setup  # noqa: E402
from summary52 import SPANS, metrics  # noqa: E402
from summary56 import BASE, F  # noqa: E402

SEEDS = list(range(5602, 5610))
DRAWS = OUT / "random"


def run():
    DRAWS.mkdir(parents=True, exist_ok=True)
    p, market, models, drift = setup()
    flags = [np.random.default_rng(seed).random(len(p.dates)) < 1.0 / 3.0 for seed in SEEDS]
    for m in MONTHS:
        if not (DRAWS / f"{m}.npz").exists():
            z, calendars, common = inputs(p, market, models, drift, m)
            wednesday = z.p.dates[z.ii].dayofweek.to_numpy() == 2
            checks = [np.ascontiguousarray(calendars[1] | (wednesday & f[z.ii])) for f in flags]
            np.savez(DRAWS / f"{m}.npz", **{g: np.stack([replay(z.books[g], PERIOD[g], c, 1.0, *common)[:, :4] for c in checks], axis=1) for g in GROUPS})
        print(m, flush=True)


def tabulate():
    rows = []
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d, pr = [], [], []
        for m in MONTHS:
            with np.load(DRAWS / f"{m}.npz") as f, np.load(BASE / f"{m}.npz") as old:
                x.append(f[g])
                d.append(old[g + "_daily"])
                pr.append(old[g + "_premium"])
        x, d, pr = np.stack(x), np.stack(d), np.stack(pr)
        daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
        for j, seed in enumerate(SEEDS):
            a = x[:, :, j]
            net = (pr + a[..., 3] - a[..., 2] - a[..., 0] - a[..., 1]) / unit
            zero = np.zeros_like(net)
            p = dict(net=net, gain=net - daily, saved=zero, fin=zero, market=zero, factors=zero, limit=zero, resid=zero, orders=zero)
            for span, (lo, hi) in SPANS.items():
                k = metrics(daily, p, lo, hi)
                rows.append(dict(group=g, seed=seed, span=span, gain=k["gain"], paired_es=k["paired_es"], years_passed=k["years_passed"]))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "random_draws.csv", index=False, float_format="%.4f")
    print(t.groupby(["span", "seed"])[["gain", "paired_es", "years_passed"]].mean().round(1).to_string())


if __name__ == "__main__":
    run()
    tabulate()
