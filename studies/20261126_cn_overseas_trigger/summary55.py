# The link between overnight US moves and the ten stock pools, and the event check days against the twice-weekly check.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
import summary52  # noqa: E402
from overseas55 import GROUPS, MONTHS, OUT, PERIOD, ROOT, SETTINGS  # noqa: E402
from summary52 import SPANS, metrics  # noqa: E402

BASE = ROOT / "outputs" / "20261126_cn_tail_protection"
DIAL = ROOT / "outputs" / "20261126_cn_protection_dial"
FIELDS = summary52.FIELDS
F = {k: j for j, k in enumerate(FIELDS)}
NAMES = summary52.NAMES


def link():
    """Slope and R2 of each pool's daily return on the overnight US move, and what follows a large overnight move."""
    t = pd.read_csv(HERE / "triggers.csv", index_col=0, parse_dates=True)
    r = pd.read_csv(HERE / "pool_returns.csv", index_col=0, parse_dates=True)
    rows = []
    for source, flag in (("nasdaq", "XN"), ("semis", "XS")):
        for span, (lo, hi) in {"all": (2013, 2025), "2013-2020": (2013, 2020), "2021-2025": (2021, 2025)}.items():
            for g in GROUPS:
                v = pd.DataFrame(dict(x=t[source], y=r[g], after=r[g].shift(-1), big=t[flag])).dropna()
                v = v[(v.index.year >= lo) & (v.index.year <= hi)]
                if source == "semis":
                    v = v[v.index >= "2014-02-01"]
                slope = np.polyfit(v.x, v.y, 1)[0]
                b = v[v.big]
                rows.append(dict(source=source, span=span, group=g, days=len(v), slope=slope, r2=np.corrcoef(v.x, v.y)[0, 1] ** 2, big_days=len(b),
                                 same_day_bp=(np.sign(b.x) * b.y).mean() * 1e4, next_day_bp=(np.sign(b.x) * b.after).mean() * 1e4,
                                 next_day_slope=np.polyfit(b.x, b.after, 1)[0]))
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "link.csv", index=False, float_format="%.5f")
    return out


def books(g):
    unit = GROUPS[g] * 300.0
    x, d, pr, gap = [], [], [], 0.0
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f, np.load(BASE / f"{m}.npz") as old, np.load(DIAL / f"{m}.npz") as dial:
            x.append(f[g])
            d.append(old[g + "_daily"])
            pr.append(old[g + "_premium"])
            gap = max(gap, np.abs(f[g][:, 0, :4] - dial[g][:, 4, :4]).max())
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
    return daily, out, gap


def main():
    k = link()
    rows, gaps = [], []
    for g in GROUPS:
        daily, parts, gap = books(g)
        gaps.append(dict(group=g, books=daily.size, base_gap_cny=gap))
        for name, p in parts.items():
            for span, (lo, hi) in SPANS.items():
                rows.append(dict(group=g, period=PERIOD[g], setting=name, span=span, **metrics(daily, p, lo, hi)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(gaps).to_csv(HERE / "base_check.csv", index=False, float_format="%.3e")
    e = []
    for g in GROUPS:
        v = t[t.group == g].set_index(["span", "setting"])
        for name in SETTINGS[1:]:
            for span in SPANS:
                a, b = v.loc[(span, name)], v.loc[(span, "W2")]
                e.append(dict(group=g, setting=name, span=span, d_gain=a.gain - b.gain, d_paired_es=a.paired_es - b.paired_es, d_years=a.years_passed - b.years_passed,
                              d_factors=a.mean_factors - b.mean_factors, d_market=a.mean_market - b.mean_market, d_orders=a.orders_per_stock - b.orders_per_stock))
    e = pd.DataFrame(e)
    e.to_csv(HERE / "effect.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(gaps).to_string())
    print(k[(k.source == "nasdaq")].pivot(index="group", columns="span", values="slope").reindex(list(GROUPS)).round(3).to_string())
    print(k[(k.source == "semis")].pivot(index="group", columns="span", values="slope").reindex(list(GROUPS)).round(3).to_string())
    print(k[(k.source == "nasdaq") & (k.span == "all")][["group", "r2", "big_days", "same_day_bp", "next_day_bp", "next_day_slope"]].round(3).to_string())
    for span in ("train", "holdout", "all"):
        for col in ("d_gain", "d_paired_es"):
            print(span, col)
            print(e[e.span == span].pivot(index="group", columns="setting", values=col).reindex(index=list(GROUPS), columns=SETTINGS[1:]).round(1).to_string())
    print(e.groupby(["span", "setting"])[["d_gain", "d_paired_es", "d_factors", "d_market", "d_orders"]].mean().round(1).to_string())


if __name__ == "__main__":
    main()
