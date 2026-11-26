"""Reassign the original per-stock cash paths inside each original book."""

import sys
from pathlib import Path

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_stock_only_picks"))
from ledgers32 import MONTHS, OUTPUTS, place
from replay32 import correlation, load, prepare

OUT = OUTPUTS / HERE.name
UNIT = 15000.0
SEEDS = 200


@njit(cache=True)
def random_net(offsets, keep_complement, default_net, marginal):
    """Fisher-Yates without replacement; both IT specifications share each drawn list."""
    books, draws = offsets.shape
    total = default_net.copy()
    for b in range(books):
        slots = np.arange(50)
        if keep_complement:
            total[b] += marginal[b].sum(axis=0)
        sign = -1 if keep_complement else 1
        for j in range(draws):
            i = offsets[b, j]
            picked = slots[i]
            slots[i] = slots[49 - j]
            total[b] += sign * marginal[b, picked]
    return total


def rebuild(z):
    with np.load(place("20261124_cn_963_intraday/paths_final", z.m)) as source:
        np.testing.assert_array_equal(source["valid"], z.valid)
        names = source["names"].tolist()
        cash = source["cash"]
    result = {}
    with np.load(place("20261124_cn_963_intraday/books_final", z.m)) as archive:
        labels = archive["names"].tolist()
        for group, count, share in (("C08", 37, 75), ("C02", 12, 25)):
            ids = z.books[group]
            assert ids.shape == (500, 50) and (np.diff(np.sort(ids, axis=1),axis=1)>0).all()
            high, _ = correlation(z.hist, ids)
            ranked = high < count
            assert (ranked.sum(axis=1) == count).all()
            order = np.argsort(np.argsort(ids, axis=1), axis=1)
            spread = (order + 1) * count // 50 > order * count // 50
            selected = cash[ids, names.index("buy03sell08")]
            if group == "C08":
                broad = cash[ids, names.index("_s2_0")]
                original = cash[ids, np.where(high < 25, names.index("_s2_1"), names.index("_s2_0"))]
                others = [original, broad]
            else:
                others = [cash[ids, names.index("wedfri05")]]
            daily = cash[ids, names.index("daily")].sum(axis=1)
            check = archive[group]
            error = 0.0
            for tag, rebuilt in (("daily", daily), (f"replace_{share}_high", np.where(ranked[...,None], selected, others[0]).sum(axis=1)),
                                 (f"replace_{share}_spread", np.where(spread[...,None], selected, others[0]).sum(axis=1))):
                actual = check[:, labels.index(tag)]
                error = max(error, np.max(np.abs(rebuilt-actual)))
                np.testing.assert_allclose(rebuilt, actual, atol=0.002, rtol=0)

            defaults = np.stack(others, axis=-1)
            marginal = selected[..., None] - defaults
            start = defaults.sum(axis=1)
            rank_cash = start + (ranked[:,:,None,None] * marginal).sum(axis=1)
            expected = start + (count / 50) * marginal.sum(axis=1)
            np.testing.assert_allclose(rank_cash[:,:,0], check[:,labels.index(f"replace_{share}_high")], atol=0.002, rtol=0)
            if group == "C08":
                np.testing.assert_allclose(rank_cash[:,:,0], rank_cash[:,:,1], atol=0.002, rtol=0)

            # Net, total costs and linear costs are in the archive, in CNY. Simulate net only.
            names_to_draw = min(count, 50-count)
            limits = np.arange(50, 50-names_to_draw, -1, dtype=np.int32)
            default_net = np.ascontiguousarray(start[:,0,:] / UNIT)
            changes = np.ascontiguousarray(marginal[:,:,0,:] / UNIT)
            random = np.empty((SEEDS, len(ids), len(others)))
            for seed in range(SEEDS):
                rng = np.random.default_rng([3601, seed, z.m, int(group[1:])])
                offsets = rng.integers(0, limits, size=(len(ids), names_to_draw), dtype=np.int32)
                random[seed] = random_net(offsets, count > 25, default_net, changes)
            result.update({f"{group}_daily": daily[:,0]/UNIT, f"{group}_rank": rank_cash/UNIT,
                           f"{group}_expected": expected/UNIT, f"{group}_random": random,
                           f"{group}_error": error})
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel = load()
    for i, month in enumerate(MONTHS):
        path = OUT / f"{month}.npz"
        if path.exists():
            continue
        tmp = OUT / f"{month}.tmp.npz"
        np.savez(tmp, **rebuild(prepare(panel, month)))
        tmp.replace(path)
        if (i + 1) % 25 == 0 or i == 0:
            print(f"Rebuilt and reconciled {i+1} / {len(MONTHS)} vintages", flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
