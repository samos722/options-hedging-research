# The weekly WW-band check of study 52 moved to each weekday, everything else unchanged.

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
from guard52 import GROUPS, MONTHS, PERIOD, ROOT, SETTINGS, N, inputs, run, setup  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
# "last" is the last trading day of the week as in study 52; 0-4 are Monday to Friday
DAYS = ["last", 0, 1, 2, 3, 4]


def month(p, market, models, state, m):
    """group -> (500, check days, fields) in CNY, group_daily -> (500, 4), group_premium -> (500,)."""
    z, premium, flags, common = inputs(p, market, models, state, m)
    weekday = z.p.dates[z.ii].dayofweek.to_numpy()
    out = {}
    for g in GROUPS:
        ids = z.books[g]
        rows = []
        for day in DAYS:
            checks = common[11] if day == "last" else np.ascontiguousarray(weekday == day)
            rows.append(run(z, ids, PERIOD[g], SETTINGS["W"], flags, common[:11] + (checks,) + common[12:]))
        out[g] = np.stack(rows, axis=1)
        out[g + "_daily"] = run(z, ids, 1, SETTINGS["N"], flags, common, stagger=False)[:, :4]
        out[g + "_premium"] = premium[ids].sum(axis=1) * N
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, state = setup()
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, state, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
