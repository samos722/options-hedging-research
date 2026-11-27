# Weekend band checks for all stocks, with the Wednesday check for none, all, the high-Gamma-speed stocks, or the others.

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
from guard52 import GROUPS, MONTHS, PERIOD, ROOT, SETTINGS, N, inputs, load, prepare, run, setup  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
NAMES = ["W1", "W2", "G", "X"]
OFF = 1e9  # a band this wide never triggers


def speed(z):
    """(stocks, days): Gamma x price^2 x daily variance from the 14:30 price; nan where there is no quote."""
    return z.gamma * z.mid**2 * z.sd**2


def threshold():
    """Median speed over every roster contract and quote day from issuance to the anniversary, all issue months pooled. Inputs only."""
    path = OUT / "threshold.npy"
    if path.exists():
        return float(np.load(path))
    p = load()
    values = []
    for m in MONTHS:
        z = prepare(p, m)
        q = speed(z)[:, : int(z.dt - z.start)]
        values.append(q[np.isfinite(q) & np.isfinite(z.close[:, : q.shape[1]])])
    cut = float(np.median(np.concatenate(values)))
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(path, cut)
    return cut


def month(p, market, models, state, cut, m):
    """group -> (500, settings, fields), group_daily, group_premium, group_share -> share of Wednesday stock-days above the threshold."""
    z, premium, flags, common = inputs(p, market, models, state, m)
    weekday = z.p.dates[z.ii].dayofweek.to_numpy()
    extra = (weekday == 2) & ~common[11]
    both = np.ascontiguousarray(common[11] | extra)
    q = speed(z)
    high = np.isfinite(q) & (q > cut)
    width = common[2]
    only_high, only_low = width.copy(), width.copy()
    only_high[:, extra] = np.where(high[:, extra], width[:, extra], OFF)
    only_low[:, extra] = np.where(high[:, extra], OFF, width[:, extra])
    live = np.isfinite(q[:, extra]) & np.isfinite(z.close[:, extra]) & (np.flatnonzero(extra)[None, :] < common[12])
    out = {}
    for g in GROUPS:
        ids = z.books[g]
        rows = [run(z, ids, PERIOD[g], SETTINGS["W"], flags, common)]
        for w in (width, only_high, only_low):
            rows.append(run(z, ids, PERIOD[g], SETTINGS["W"], flags, common[:2] + (np.ascontiguousarray(w),) + common[3:11] + (both,) + common[12:]))
        out[g] = np.stack(rows, axis=1)
        out[g + "_daily"] = run(z, ids, 1, SETTINGS["N"], flags, common, stagger=False)[:, :4]
        out[g + "_premium"] = premium[ids].sum(axis=1) * N
        out[g + "_share"] = np.array([(high[:, extra] & live)[ids].sum(), live[ids].sum()], dtype=float)
    return out


def main():
    cut = threshold()
    print("threshold", cut, flush=True)
    p, market, models, state = setup()
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, state, cut, m))
        print(m, flush=True)


if __name__ == "__main__":
    main()
