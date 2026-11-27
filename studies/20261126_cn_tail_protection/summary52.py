# Metrics of every portfolio and setting on the training years, the holdout years and the whole sample, and the registered choice.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from guard52 import FIELDS, GROUPS, MONTHS, NAMES, OUT, PERIOD, SETTINGS  # noqa: E402

F = {k: j for j, k in enumerate(FIELDS)}
YEARS = np.array(MONTHS) // 100
SPANS = {"train": (2013, 2020), "holdout": (2021, 2025), "all": (2013, 2025)}


def books(g):
    """Per book in bp: net of daily (months, 500) and, per setting, a dict of (months, 500) arrays."""
    unit = GROUPS[g] * 300.0
    x, d, pr = [], [], []
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f:
            x.append(f[g])
            d.append(f[g + "_daily"])
            pr.append(f[g + "_premium"])
    x, d, pr = np.stack(x), np.stack(d), np.stack(pr)
    assert x[..., F["open"]].max() < 1e-3
    daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
    out = {}
    for j, name in enumerate(SETTINGS):
        a = x[:, :, j]
        net = (pr + a[..., 3] - a[..., 2] - a[..., 0] - a[..., 1]) / unit
        factors = a[..., [F[f"no_limit_{k}"] for k in NAMES]].sum(axis=-1) / unit
        parts = dict(net=net, gain=net - daily, saved=((d[..., 0] + d[..., 1]) - (a[..., 0] + a[..., 1])) / unit, fin=(d[..., 2] - a[..., 2]) / unit, stock=a[..., F["gap"]] / unit,
                     market=a[..., F["market"]] / unit, factors=factors, limit=a[..., F["limit"]] / unit, orders=a[..., F["orders"]] / GROUPS[g])
        parts["resid"] = parts["stock"] - parts["market"] - parts["factors"] - parts["limit"]
        assert np.abs(parts["gain"] - parts["saved"] - parts["fin"] - parts["stock"]).max() < 1e-6
        out[name] = parts
    return daily, out


def tail(x):
    x = np.sort(x.ravel())
    return x[: len(x) // 20].mean()


def metrics(daily, p, lo, hi):
    keep = (YEARS >= lo) & (YEARS <= hi)
    gain = p["gain"][keep]
    order = np.argsort(gain.ravel(), kind="stable")[: gain.size // 20]
    passed = 0
    margins = []
    for y in range(lo, hi + 1):
        k = YEARS == y
        mean_ok = p["net"][k].mean() >= daily[k].mean()
        margin = tail(p["net"][k]) - tail(daily[k])
        margins.append(margin)
        passed += int(mean_ok and margin > 0)
    row = dict(gain=gain.mean(), saved=p["saved"][keep].mean(), paired_es=gain.ravel()[order].mean(), years=hi - lo + 1, years_passed=passed, min_tail_margin=min(margins),
               orders_per_stock=p["orders"][keep].mean())
    row["ratio"] = row["gain"] / abs(row["paired_es"])
    for part in ("saved", "fin", "market", "factors", "limit", "resid"):
        row["tail_" + part] = p[part][keep].ravel()[order].mean()
    for part in ("market", "factors", "limit", "resid"):
        row["mean_" + part] = p[part][keep].mean()
    return row


def choose(t):
    """The registered choice on the training rows of one portfolio."""
    best = t[t.years_passed == t.years_passed.max()]
    return best.sort_values("ratio", ascending=False).iloc[0]


def main():
    rows = []
    for g in GROUPS:
        daily, parts = books(g)
        for name, p in parts.items():
            for span, (lo, hi) in SPANS.items():
                rows.append(dict(group=g, period=PERIOD[g], setting=name, span=span, **metrics(daily, p, lo, hi)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    picks = []
    for g in GROUPS:
        train = t[(t.group == g) & (t.span == "train")]
        c = choose(train)
        base = t[(t.group == g) & (t.setting == "N")].set_index("span")
        mine = t[(t.group == g) & (t.setting == c.setting)].set_index("span")
        worst = base.loc["train", ["tail_market", "tail_factors", "tail_limit", "tail_resid"]].astype(float).idxmin().replace("tail_", "")
        picks.append(dict(group=g, period=PERIOD[g], setting=c.setting, qualified=bool(c.years_passed == 8), train_years_passed=int(c.years_passed), train_gain=c.gain, train_paired_es=c.paired_es,
                          train_ratio=c.ratio, holdout_gain=mine.gain["holdout"], holdout_paired_es=mine.paired_es["holdout"], holdout_ratio=mine.ratio["holdout"],
                          holdout_years_passed=int(mine.years_passed["holdout"]), all_gain=mine.gain["all"], all_paired_es=mine.paired_es["all"], all_years_passed=int(mine.years_passed["all"]),
                          none_holdout_gain=base.gain["holdout"], none_holdout_paired_es=base.paired_es["holdout"], none_worst_part=worst,
                          none_tail_market=base.tail_market["train"], none_tail_limit=base.tail_limit["train"], none_tail_resid=base.tail_resid["train"], none_tail_factors=base.tail_factors["train"]))
    pd.DataFrame(picks).to_csv(HERE / "picks.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 260)
    for span in SPANS:
        v = t[t.span == span]
        for col in ("gain", "paired_es", "ratio", "years_passed"):
            print(span, col)
            print(v.pivot(index="group", columns="setting", values=col).reindex(index=list(GROUPS), columns=list(SETTINGS)).round(2).to_string())
    print(pd.DataFrame(picks).round(2).to_string())


if __name__ == "__main__":
    main()
