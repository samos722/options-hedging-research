"""Assign the registered stock paths to each sampled book, including correlation/rotation rules."""

import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import csr_matrix
from cohorts import CACHE, GROUPS, load, prepare
from rules import ALLOCATIONS, PAIRS, legacy, correlation_ranks
from market_sources import HERE

MENU = (
    pd.read_csv(HERE.parent / "20261124_cn_monthly_gates/all_rules.csv").query("group=='r50'").rule.tolist()
)
HARD = [
    "risk_rank",
    "net_edge",
    "sector_edge",
    "liquid_edge",
    "drawdown_ww",
    "branch_final",
    "branch_g025",
    "E20",
]
SIMPLE = [r for r in MENU if not r.startswith("ETF") and r not in HARD]
INCUMBENT = {
    "r50": "policy_band",
    "r100": "policy_band",
    "large": "policy_band",
    "small": "ww300",
    "highvol": "week05_edge",
    "lowvol": "week00",
    "C03": "gamma_band",
    "C08": "split_A50",
    "C02": "wedfri05",
    "C04": "week05",
}


@njit(cache=True)
def selected(ids, choice, paths):
    res = np.zeros((len(ids), 3))
    for b in range(len(ids)):
        for j in range(ids.shape[1]):
            for k in range(3):
                res[b, k] += paths[ids[b, j], choice[b, j], k]
    return res


def assemble(z, g, names, out):
    idx = {k: j for j, k in enumerate(names)}
    ids = z.books[g]
    n = ids.shape[1]
    W = csr_matrix((np.ones(ids.size), (np.repeat(np.arange(500), n), ids.ravel())), shape=(500, len(out)))
    totals = (W @ out.reshape(len(out), -1)).reshape(500, len(names), 3)
    upper, lower = correlation_ranks(z.hist, ids)
    high = upper < n // 2
    rank = np.argsort(np.argsort(ids, axis=1), axis=1)
    group_index = list(GROUPS).index(g)

    def mix(key, choice):
        values[key] = selected(ids, np.ascontiguousarray(np.broadcast_to(choice, ids.shape)), out)

    def allocation(share, priority):
        k = n * share // 100
        return (
            (rank + 1) * k // n > rank * k // n
            if priority == "spread"
            else (upper if priority == "high" else lower) < k
        )

    values = {r: totals[:, idx[r]] for r in SIMPLE if r in idx}
    for key, (band, period, guard) in legacy.previous.SETTINGS.items():
        if key not in SIMPLE:
            continue
        protect = int(guard in ("gamma", "either"))
        choices = np.array([idx[f"_rot{band}_{period}_{j}_{protect}"] for j in range(period)])[rank % period]
        if guard in ("corr", "either"):
            choices = np.where(high, idx[f"_rot{band}_1_0_2"], choices)
        mix(key, choices)
    mix("mid_band", np.where(high, idx["_b0.01625"], idx["_b0.0225"]))
    a = idx["_s4_0"]
    b = np.where(high, idx["_s0_1"], idx["_s0_0"])
    for name, mask in (("even_A", rank % 2 == 0), ("even_B", rank % 2 == 1)):
        mix(name, np.where(mask, a, b))
    for j, key in enumerate(("split_A33", "split_A50", "split_A67"), 1):
        mix(key, np.where(high, idx[f"_s{j}_1"], idx[f"_s{j}_0"]))
    mix("bi_rotate", np.where(rank % 2 == 0, idx["bi0"], idx["bi1"]))
    for key, (pair, share, priority) in ALLOCATIONS.items():
        fast, slow = PAIRS[pair]
        mix(key, np.where(allocation(share, priority), idx[fast], idx[slow]))
    incumbent = INCUMBENT[g]
    incumbent = np.where(high, idx["_s2_1"], idx["_s2_0"]) if incumbent == "split_A50" else idx[incumbent]
    for share in (25, 50, 75):
        for priority in ("high", "low", "spread"):
            mix(
                f"replace_{share}_{priority}",
                np.where(allocation(share, priority), idx["buy03sell08"], incumbent),
            )
    for key, (f, slow) in legacy.MIX.items():
        mix(key, np.where(allocation(f, "spread"), idx["daily"], idx[slow]))
    arr = np.arange(n) % 3
    rot = lambda first: np.array([idx[f"_reg{first + i}"] for i in range(3)])[arr]
    for key, choice in [
        ("rotate3", rot(3)),
        ("corr_rotate", np.where(high, idx["daily"], rot(3))),
        ("gamma_rotate", rot(6)),
        ("stacked", np.where(high, rot(14), rot(11))),
        ("corr_band", np.where(high, idx["ww300"], idx["week05"])),
        ("stack_band", np.where(high, idx["_stack_high"], idx["_stack_low"])),
    ]:
        mix(key, choice)
    five = None
    for period, key in ((5, "five"), (7, "seven")):
        phase = np.random.default_rng([9000, period, z.m, group_index]).integers(period, size=ids.shape)
        choice = np.array([idx[f"_slot{period}_{j}"] for j in range(period)])[phase]
        if period == 5:
            five = choice
        mix(key, choice)
    h = z.hist[ids]
    proxy = h.mean(axis=1)
    beta = np.einsum("bnt,bt->bn", h, proxy) / np.maximum(np.einsum("bt,bt->b", proxy, proxy)[:, None], 1e-15)
    br = np.argsort(
        np.argsort(np.where(np.any(h != 0, axis=2), abs(beta), 1.0), axis=1, kind="stable"),
        axis=1,
        kind="stable",
    )
    mix("beta5", np.where(br < n // 2, five, idx["daily"]))
    mix("half5", np.where(np.arange(n) < n // 2, five, idx["daily"]))
    assert set(values) == set(SIMPLE), set(SIMPLE) - set(values)
    return np.stack([values[r] for r in SIMPLE], axis=1)


def main():
    p = load()
    folder = CACHE / "books_final"
    folder.mkdir(exist_ok=True)
    for m in p.starts:
        if m == 201601 or (folder / f"{m}.npz").exists():
            continue
        z = prepare(p, m)
        with np.load(CACHE / "paths_final" / f"{m}.npz") as f:
            names, cash = list(f["names"]), f["cash"]
        tables = {g: assemble(z, g, names, cash) for g in GROUPS}
        tmp = folder / f"{m}.part.npz"
        np.savez(tmp, names=SIMPLE, **tables)
        tmp.replace(folder / f"{m}.npz")
        print(m, flush=True)


if __name__ == "__main__":
    main()
