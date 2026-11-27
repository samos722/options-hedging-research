# Added after the registered results: the weekday comparison by issue year, and the market's day-to-day correlation by calendar year.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from day57 import GROUPS, MONTHS, OUT  # noqa: E402
from report57 import LABEL  # noqa: E402

YEARS = np.array(MONTHS) // 100


def gains():
    rows = []
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d = [], []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as a:
                x.append(a[g][:, :, :4])
                d.append(a[g + "_daily"])
        x, d = np.stack(x), np.stack(d)
        gain = ((x[..., 3] - x[..., 2] - x[..., 0] - x[..., 1]) - (d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1])[:, :, None]) / unit
        for y in range(2013, 2026):
            for j, name in enumerate(LABEL):
                rows.append(dict(group=g, year=y, day=name, gain=gain[YEARS == y, :, j].mean()))
    return pd.DataFrame(rows)


def market():
    from guard52 import load, roster_market

    p = load()
    m = pd.Series(roster_market(p), index=p.dates)
    m = m[m.index >= "2013-01-01"]
    after = m.shift(-1)
    rows = []
    for y in sorted(set(m.index.year)):
        for k, name in enumerate(LABEL[1:]):
            keep = (m.index.year == y) & (m.index.dayofweek == k) & after.notna().to_numpy()
            rows.append(dict(year=y, day=name, days=int(keep.sum()), next_day_corr=np.corrcoef(m[keep], after[keep])[0, 1], product_bp=(m[keep] * after[keep]).sum() * 1e4,
                             sd_pct=m[keep].std() * 100))
    return pd.DataFrame(rows)


def main():
    g, k = gains(), market()
    g.to_csv(HERE / "years.csv", index=False, float_format="%.4f")
    k.to_csv(HERE / "market_years.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    mean = g.groupby(["year", "day"]).gain.mean().unstack()[LABEL]
    print(mean.round(1).to_string())
    best = g.pivot_table(index=["group", "year"], columns="day", values="gain")[LABEL[1:]]
    print("Friday best of five, cells of 130:", int((best.idxmax(axis=1) == "五").sum()), " Friday minus Monday > 0:", int((best["五"] > best["一"]).sum()),
          " Friday minus Wednesday > 0:", int((best["五"] > best["三"]).sum()))
    print((best["五"] - best["一"]).groupby("year").agg(["mean", "min", "max"]).round(1).to_string())
    print(k.pivot(index="year", columns="day", values="next_day_corr")[LABEL[1:]].round(2).to_string())
    print(k.pivot(index="year", columns="day", values="product_bp")[LABEL[1:]].round(0).to_string())


if __name__ == "__main__":
    main()
