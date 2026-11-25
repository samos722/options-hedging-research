# Recompute the report 23 annual table for all 1,841 settings from the book-level caches with separate code.

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs"
SRC = HERE.parent / "20261124_cn_full_library"
GROUPS = {"r50": 50, "r100": 100, "large": 100, "small": 100, "highvol": 100, "lowvol": 100, "C03": 50, "C08": 50, "C02": 50, "C04": 50}
STORES20 = ("books_final", "risk", "etf_verified", "retry")


def months(year):
    return [100 * year + k for k in range(1, 12 if year == 2025 else 13) if 100 * year + k != 201601]


def folder(stage, group):
    if group in ("r100", "C03"):
        return OUT / ("20261124_cn_tail_repair" if stage == 21 else "20261124_cn_tail_frontier")
    return OUT / "20261124_cn_full_library" / str(stage)


def stats(cash):
    net = cash[:, :, 0]
    k = len(net) // 20
    return net.mean(axis=0), np.sort(net, axis=0)[:k].mean(axis=0), cash[:, :, 1].mean(axis=0)


def main():
    cat = pd.read_csv(SRC / "catalog.csv")
    sid = {(s, r): i for i, s, r in cat[["sid", "stage", "rule"]].itertuples(index=False)}
    rows, daily_gap = [], 0.0
    for year in range(2013, 2026):
        for g, n in GROUPS.items():
            unit = n * 300.0
            base = None
            for store in STORES20:
                parts, names = [], None
                for m in months(year):
                    with np.load(OUT / "20261124_cn_963_intraday" / store / f"{m}.npz") as f:
                        names = f["names"].tolist()
                        parts.append(f[g])
                cash = np.concatenate(parts)
                mean, tail, cost = stats(cash)
                if store == "books_final":
                    j = names.index("daily")
                    base = (mean[j], tail[j], cost[j], cash[:, j, :2].copy())
                for j, name in enumerate(names):
                    if (20, name) in sid:
                        rows.append((g, year, sid[(20, name)], (mean[j] - base[0]) / unit, (tail[j] - base[1]) / unit, (base[2] - cost[j]) / unit))
            for stage in (21, 22):
                parts, names, own = [], None, []
                for m in months(year):
                    with np.load(folder(stage, g) / f"{m}.npz") as f:
                        names = f["names"].tolist()
                        parts.append(f[g])
                        keys = [k for k in f.files if k not in ("names", "daily")]
                        own.append(f["daily"][500 * keys.index(g): 500 * (keys.index(g) + 1), :2])
                daily_gap = max(daily_gap, np.abs(np.concatenate(own) - base[3]).max())
                mean, tail, cost = stats(np.concatenate(parts))
                for j, name in enumerate(names):
                    rows.append((g, year, sid[(stage, name)], (mean[j] - base[0]) / unit, (tail[j] - base[1]) / unit, (base[2] - cost[j]) / unit))
        print(year, flush=True)
    mine = pd.DataFrame(rows, columns=["group", "year", "sid", "gain", "tail", "saved"])
    assert not mine.duplicated(["group", "year", "sid"]).any()
    ref = pd.read_csv(SRC / "annual.csv.gz")
    j = ref.merge(mine, on=["group", "year", "sid"], how="outer", indicator=True)
    both = j[j._merge == "both"]
    report = dict(cells_published=len(ref), cells_recomputed=len(mine), cells_matched=len(both),
                  max_gain_gap_bp=(both.gain - both.gain_bp).abs().max(), max_tail_gap_bp=(both["tail"] - both.tail_gain_bp).abs().max(),
                  max_saved_gap_bp=(both.saved - both.saved_bp).abs().max(), max_daily_gap_cny=daily_gap,
                  pass_flags_differ=int((((both.gain >= 0) & (both["tail"] > 0)) != ((both.gain_bp >= 0) & (both.tail_gain_bp > 0))).sum()))
    pd.Series(report).to_csv(HERE / "rescore.csv", header=["value"])
    print(pd.Series(report).to_string())


if __name__ == "__main__":
    main()
