# Metrics of the nine strengths, the per-portfolio choice under the tail budget, the best single strength, and their holdout comparison.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
import summary52  # noqa: E402
from dial54 import FIELDS, GROUPS, MONTHS, OUT, PERIOD, ROOT, SETTINGS  # noqa: E402
from summary52 import SPANS, metrics  # noqa: E402

BASE = ROOT / "outputs" / "20261126_cn_tail_protection"
THEORY = ROOT / "outputs" / "20261126_cn_protection_theory"
F = {k: j for j, k in enumerate(FIELDS)}
NAMES = summary52.NAMES
BUDGET = 15.0
OTHER = (10.0, 20.0, 30.0)


def books(g):
    unit = GROUPS[g] * 300.0
    x, d, pr, gaps = [], [], [], np.zeros(2)
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f, np.load(BASE / f"{m}.npz") as old, np.load(THEORY / f"{m}.npz") as more:
            x.append(f[g])
            d.append(old[g + "_daily"])
            pr.append(old[g + "_premium"])
            gaps = np.maximum(gaps, [np.abs(f[g][:, 1, :4] - more[g][:, 0, :4]).max(), np.abs(f[g][:, 4, :4] - more[g][:, 7, :4]).max()])
    x, d, pr = np.stack(x), np.stack(d), np.stack(pr)
    assert x[..., F["open"]].max() < 1e-3
    daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
    out = {}
    for j, name in enumerate(SETTINGS):
        a = x[:, :, j]
        net = (pr + a[..., 3] - a[..., 2] - a[..., 0] - a[..., 1]) / unit
        parts = dict(net=net, gain=net - daily, saved=((d[..., 0] + d[..., 1]) - (a[..., 0] + a[..., 1])) / unit, fin=(d[..., 2] - a[..., 2]) / unit, stock=a[..., F["gap"]] / unit,
                     market=a[..., F["market"]] / unit, factors=a[..., [F[f"no_limit_{k}"] for k in NAMES]].sum(axis=-1) / unit, limit=a[..., F["limit"]] / unit,
                     orders=a[..., F["orders"]] / GROUPS[g])
        parts["resid"] = parts["stock"] - parts["market"] - parts["factors"] - parts["limit"]
        out[name] = parts
    return daily, out, gaps


def choose(train, budget):
    """Highest gain among strengths passing every training year and the tail budget; else the best tail among those passing the most years."""
    ok = train[(train.years_passed == train.years) & (train.paired_es >= -budget)]
    if len(ok):
        return ok.sort_values("gain", ascending=False).iloc[0].setting, True
    most = train[train.years_passed == train.years_passed.max()]
    return most.sort_values("paired_es", ascending=False).iloc[0].setting, False


def main():
    assert list(SETTINGS)[1] == "1x1" and list(SETTINGS)[4] == "2x1"
    rows, gaps = [], []
    for g in GROUPS:
        daily, parts, gap = books(g)
        gaps.append(dict(group=g, books=daily.size, weekend_gap_cny=gap[0], twice_gap_cny=gap[1]))
        for name, p in parts.items():
            for span, (lo, hi) in SPANS.items():
                rows.append(dict(group=g, period=PERIOD[g], setting=name, days=SETTINGS[name][0], band=SETTINGS[name][1], span=span, **metrics(daily, p, lo, hi)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(gaps).to_csv(HERE / "earlier_check.csv", index=False, float_format="%.3e")
    train = t[t.span == "train"]
    # one strength for all ten: most portfolios meeting both conditions in training, then the highest average gain
    meets = train.assign(ok=(train.years_passed == train.years) & (train.paired_es >= -BUDGET)).groupby("setting").agg(ok=("ok", "sum"), gain=("gain", "mean"))
    common = meets.sort_values(["ok", "gain"], ascending=False).index[0]
    meets.to_csv(HERE / "single.csv", float_format="%.4f")
    picks, budgets = [], []
    for g in GROUPS:
        v = t[t.group == g].set_index(["span", "setting"])
        mine, met = choose(train[train.group == g], BUDGET)
        row = dict(group=g, period=PERIOD[g], setting=mine, met_budget=met, common=common)
        for span in SPANS:
            for who, s in (("own", mine), ("common", common)):
                for col in ("gain", "paired_es", "years_passed"):
                    row[f"{span}_{who}_{col}"] = v[col][(span, s)]
        picks.append(row)
        budgets.append(dict(group=g, **{f"budget_{int(b)}": choose(train[train.group == g], b)[0] for b in (10.0, BUDGET, 20.0, 30.0)}))
    pd.DataFrame(picks).to_csv(HERE / "picks.csv", index=False, float_format="%.4f")
    pd.DataFrame(budgets).to_csv(HERE / "budgets.csv", index=False)
    pd.set_option("display.width", 260)
    print(pd.DataFrame(gaps).to_string())
    for span in ("train", "holdout", "all"):
        for col in ("gain", "paired_es", "years_passed"):
            print(span, col)
            print(t[t.span == span].pivot(index="group", columns="setting", values=col).reindex(index=list(GROUPS), columns=list(SETTINGS)).round(1).to_string())
    print(meets.round(1).to_string(), "common:", common)
    print(pd.DataFrame(picks).round(1).to_string())
    print(pd.DataFrame(budgets).to_string())
    a = t[t.span == "all"].groupby("setting")[["gain", "paired_es", "saved", "mean_factors", "mean_market", "orders_per_stock"]].mean().reindex(list(SETTINGS))
    print(a.round(1).to_string())


if __name__ == "__main__":
    main()
