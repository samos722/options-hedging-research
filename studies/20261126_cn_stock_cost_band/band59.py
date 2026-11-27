# Twice-weekly band checks with the band set by one cost for all stocks, by each stock's own cost, or by the book's average cost.

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
from guard52 import GROUPS, MONTHS, PERIOD, ROOT, SETTINGS, N, inputs, run, setup  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
NAMES = ["U", "C", "A"]
BASE, REFERENCE = 0.00045, 0.05


def cost_ratio(z, common):
    """(stocks, days): proportional cost of a 0.05-Delta order at the 14:30 price over the fee-only cost; 1 where inputs are missing."""
    mid, sd, adv = common[7], common[4], common[5]
    with np.errstate(invalid="ignore", divide="ignore"):
        part = np.sqrt(REFERENCE * mid * 3_000_000.0 / adv + 1e-10)
        ratio = (BASE + 0.2 * sd * part * np.minimum(1.0, part / np.sqrt(0.001))) / BASE
    return np.where(np.isfinite(ratio), ratio, 1.0)


def month(p, market, models, state, m):
    """group -> (500, settings, fields) in CNY, group_daily, group_premium, and group_ratio -> (2,) mean cost and width multiples at issuance."""
    z, premium, flags, common = inputs(p, market, models, state, m)
    weekday = z.p.dates[z.ii].dayofweek.to_numpy()
    checks = np.ascontiguousarray(common[11] | (weekday == 2))
    ratio = cost_ratio(z, common)
    scale = np.cbrt(ratio)
    out = {}
    for g in GROUPS:
        ids = z.books[g]
        rows = [run(z, ids, PERIOD[g], SETTINGS["W"], flags, common[:11] + (checks,) + common[12:]),
                run(z, ids, PERIOD[g], SETTINGS["W"], flags, common[:2] + (np.ascontiguousarray(common[2] * scale),) + common[3:11] + (checks,) + common[12:])]
        # the control needs one multiple per book, so each book is replayed with its own uniformly scaled widths
        per_book = scale[ids, 0].mean(axis=1)
        control = np.zeros_like(rows[0])
        for value in np.unique(np.round(per_book, 3)):
            pick = np.flatnonzero(np.round(per_book, 3) == value)
            control[pick] = run(z, ids[pick], PERIOD[g], SETTINGS["W"], flags, common[:2] + (np.ascontiguousarray(common[2] * value),) + common[3:11] + (checks,) + common[12:])
        rows.append(control)
        out[g] = np.stack(rows, axis=1)
        out[g + "_daily"] = run(z, ids, 1, SETTINGS["N"], flags, common, stagger=False)[:, :4]
        out[g + "_premium"] = premium[ids].sum(axis=1) * N
        out[g + "_ratio"] = np.array([ratio[ids, 0].mean(), scale[ids, 0].mean(), np.quantile(scale[ids, 0], 0.1), np.quantile(scale[ids, 0], 0.9)])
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
