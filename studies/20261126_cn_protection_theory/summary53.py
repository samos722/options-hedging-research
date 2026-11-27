# Metrics of the second batch on training, holdout and whole sample, the registered choice, and the comparison with the theory map.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
import summary52  # noqa: E402
from shield53 import FIELDS, GROUPS, MONTHS, OUT, PERIOD, ROOT, SETTINGS  # noqa: E402
from summary52 import SPANS, choose, metrics  # noqa: E402

EARLIER = ROOT / "outputs" / "20261126_cn_tail_protection"
F = {k: j for j, k in enumerate(FIELDS)}
NAMES = summary52.NAMES
# protection -> portfolios it was expected to suit, as registered
EXPECTED = {"SM": ["highvol", "C04", "C03", "C08", "small"], "SB": ["C03", "C08", "C02", "C04"], "E": ["C02", "large", "r50", "small"], "J": ["C04", "r50", "C08"]}


def books(g):
    """Daily net per book and, per setting, the parts in bp; also the largest gap between this replay's W and study 52's."""
    unit = GROUPS[g] * 300.0
    x, d, pr, gap = [], [], [], 0.0
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f, np.load(EARLIER / f"{m}.npz") as old:
            x.append(f[g])
            d.append(old[g + "_daily"])
            pr.append(old[g + "_premium"])
            gap = max(gap, np.abs(f[g][:, 0, :4] - old[g][:, 1, :4]).max())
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
    rows, gaps = [], []
    for g in GROUPS:
        daily, parts, gap = books(g)
        gaps.append(dict(group=g, books=daily.size, weekend_vs_52_cny=gap))
        for name, p in parts.items():
            for span, (lo, hi) in SPANS.items():
                rows.append(dict(group=g, period=PERIOD[g], setting=name, span=span, **metrics(daily, p, lo, hi)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    pd.DataFrame(gaps).to_csv(HERE / "weekend_check.csv", index=False, float_format="%.3e")
    picks, effect = [], []
    for g in GROUPS:
        v = t[t.group == g].set_index(["span", "setting"])
        c = choose(t[(t.group == g) & (t.span == "train")])
        picks.append(dict(group=g, period=PERIOD[g], setting=c.setting, qualified=bool(c.years_passed == 8), train_years_passed=int(c.years_passed), train_gain=c.gain,
                          train_paired_es=c.paired_es, train_ratio=c.ratio, holdout_gain=v.gain[("holdout", c.setting)], holdout_paired_es=v.paired_es[("holdout", c.setting)],
                          holdout_ratio=v.ratio[("holdout", c.setting)], holdout_years_passed=int(v.years_passed[("holdout", c.setting)]), all_years_passed=int(v.years_passed[("all", c.setting)]),
                          weekend_train_gain=v.gain[("train", "W")], weekend_train_paired_es=v.paired_es[("train", "W")], weekend_train_years=int(v.years_passed[("train", "W")]),
                          weekend_holdout_gain=v.gain[("holdout", "W")], weekend_holdout_paired_es=v.paired_es[("holdout", "W")], weekend_holdout_years=int(v.years_passed[("holdout", "W")])))
        for name in SETTINGS:
            if name == "W":
                continue
            for span in SPANS:
                a, b = v.loc[(span, name)], v.loc[(span, "W")]
                effect.append(dict(group=g, setting=name, span=span, expected=g in EXPECTED.get(name, []), d_gain=a.gain - b.gain, d_paired_es=a.paired_es - b.paired_es,
                                   d_tail_market=a.tail_market - b.tail_market, d_tail_limit=a.tail_limit - b.tail_limit, d_tail_resid=a.tail_resid - b.tail_resid,
                                   d_mean_factors=a.mean_factors - b.mean_factors, d_mean_market=a.mean_market - b.mean_market, d_saved=a.saved - b.saved,
                                   d_years=a.years_passed - b.years_passed, d_min_tail_margin=a.min_tail_margin - b.min_tail_margin, orders=a.orders_per_stock))
    pd.DataFrame(picks).to_csv(HERE / "picks.csv", index=False, float_format="%.4f")
    e = pd.DataFrame(effect)
    e.to_csv(HERE / "effect.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 260)
    print(pd.DataFrame(gaps).to_string())
    for span in ("train", "holdout"):
        for col in ("gain", "paired_es", "years_passed"):
            print(span, col)
            print(t[t.span == span].pivot(index="group", columns="setting", values=col).reindex(index=list(GROUPS), columns=list(SETTINGS)).round(1).to_string())
    print(e[e.span == "all"].groupby("setting")[["d_gain", "d_paired_es", "d_tail_market", "d_tail_limit", "d_tail_resid", "d_mean_factors", "d_mean_market", "d_saved", "orders"]].mean()
          .reindex([s for s in SETTINGS if s != "W"]).round(1).to_string())
    print(e[e.setting.isin(EXPECTED)].groupby(["setting", "span", "expected"])[["d_gain", "d_paired_es"]].mean().round(1).to_string())
    print(pd.DataFrame(picks).round(1).to_string())


if __name__ == "__main__":
    main()
