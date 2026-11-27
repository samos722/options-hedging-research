# Midweek band checks restricted to low-Gamma-speed stocks: a random control, two more thresholds, and Thursday instead of Wednesday.

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_gamma_checks"))
from gamma60 import GROUPS, MONTHS, OFF, PERIOD, ROOT, SETTINGS, inputs, load, prepare, run, setup, speed  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
NAMES = ["R50", "X25", "X75", "T2", "TX50"]


def quartiles():
    """25th, 50th and 75th percentile of the speed over every roster contract and quote day up to the anniversary. Inputs only."""
    path = OUT / "quartiles.npy"
    if path.exists():
        return np.load(path)
    p = load()
    values = []
    for m in MONTHS:
        z = prepare(p, m)
        q = speed(z)[:, : int(z.dt - z.start)]
        values.append(q[np.isfinite(q) & np.isfinite(z.close[:, : q.shape[1]])])
    cuts = np.quantile(np.concatenate(values), [0.25, 0.5, 0.75])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(path, cuts)
    return cuts


def settings(z, common, cuts, m):
    """name -> (check-day flags, widths) for the five new settings of one issue month."""
    weekday = z.p.dates[z.ii].dayofweek.to_numpy()
    width, weekend = common[2], common[11]
    q = speed(z)
    known = np.isfinite(q)
    out = {}

    def only(day, low):
        extra = (weekday == day) & ~weekend
        w = width.copy()
        w[:, extra] = np.where(low[:, extra], width[:, extra], OFF)
        return np.ascontiguousarray(weekend | extra), np.ascontiguousarray(w)

    below = known & (q <= cuts[1])
    shuffled = below.copy()
    rng = np.random.default_rng(6100 + m)
    for t in np.flatnonzero(weekday == 2):
        rows = np.flatnonzero(known[:, t])
        shuffled[rows, t] = below[rng.permutation(rows), t]
    out["R50"] = only(2, shuffled)
    out["X25"] = only(2, known & (q <= cuts[0]))
    out["X75"] = only(2, known & (q <= cuts[2]))
    out["T2"] = only(3, np.ones_like(known))
    out["TX50"] = only(3, below)
    return out


def month(p, market, models, state, cuts, m):
    z, premium, flags, common = inputs(p, market, models, state, m)
    variants = settings(z, common, cuts, m)
    out = {}
    for g in GROUPS:
        ids = z.books[g]
        out[g] = np.stack([run(z, ids, PERIOD[g], SETTINGS["W"], flags, common[:2] + (w,) + common[3:11] + (days,) + common[12:]) for days, w in variants.values()], axis=1)
    return out


def main():
    cuts = quartiles()
    print("quartiles", cuts, flush=True)
    p, market, models, state = setup()
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, state, cuts, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
