# How much of the twice-weekly tail improvement each state variable captures, and at what share of its cost.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
import summary52  # noqa: E402
from states56 import GROUPS, MONTHS, OUT, PERIOD, ROOT, SETTINGS  # noqa: E402
from summary52 import SPANS, metrics  # noqa: E402

BASE = ROOT / "outputs" / "20261126_cn_tail_protection"
DIAL = ROOT / "outputs" / "20261126_cn_protection_dial"
F = {k: j for j, k in enumerate(summary52.FIELDS)}
NAMES = summary52.NAMES
ENDS = {"W": 1, "W2": 4}


def books(g):
    """Daily net and the parts of the two end points and the nine settings, per book in bp."""
    unit = GROUPS[g] * 300.0
    x, ends, d, pr = [], [], [], []
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f, np.load(BASE / f"{m}.npz") as old, np.load(DIAL / f"{m}.npz") as dial:
            x.append(f[g])
            ends.append(dial[g][:, list(ENDS.values())])
            d.append(old[g + "_daily"])
            pr.append(old[g + "_premium"])
    x, d, pr = np.concatenate([np.stack(ends), np.stack(x)], axis=2), np.stack(d), np.stack(pr)
    assert x[..., F["open"]].max() < 1e-3
    daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
    out = {}
    for j, name in enumerate(list(ENDS) + SETTINGS):
        a = x[:, :, j]
        net = (pr + a[..., 3] - a[..., 2] - a[..., 0] - a[..., 1]) / unit
        parts = dict(net=net, gain=net - daily, saved=((d[..., 0] + d[..., 1]) - (a[..., 0] + a[..., 1])) / unit, fin=(d[..., 2] - a[..., 2]) / unit, stock=a[..., F["gap"]] / unit,
                     market=a[..., F["market"]] / unit, factors=a[..., [F[f"no_limit_{k}"] for k in NAMES]].sum(axis=-1) / unit, limit=a[..., F["limit"]] / unit,
                     orders=a[..., F["orders"]] / GROUPS[g])
        parts["resid"] = parts["stock"] - parts["market"] - parts["factors"] - parts["limit"]
        out[name] = parts
    return daily, out


def main():
    rows = []
    for g in GROUPS:
        daily, parts = books(g)
        for name, p in parts.items():
            for span, (lo, hi) in SPANS.items():
                rows.append(dict(group=g, period=PERIOD[g], setting=name, span=span, **metrics(daily, p, lo, hi)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    e = []
    for (g, span), v in t.groupby(["group", "span"]):
        v = v.set_index("setting")
        tail_room, gain_room = v.paired_es["W2"] - v.paired_es["W"], v.gain["W"] - v.gain["W2"]
        for name in SETTINGS:
            e.append(dict(group=g, span=span, setting=name, gain=v.gain[name], paired_es=v.paired_es[name], years_passed=v.years_passed[name],
                          captured=(v.paired_es[name] - v.paired_es["W"]) / tail_room, cost=(v.gain["W"] - v.gain[name]) / gain_room, tail_room=tail_room, gain_room=gain_room))
    e = pd.DataFrame(e)
    e["edge"] = e.captured - e.cost
    e.to_csv(HERE / "effect.csv", index=False, float_format="%.4f")
    # ten-group view: ratios of the summed differences, so that a portfolio with a tiny denominator cannot dominate
    pooled = []
    for (span, name), v in e.groupby(["span", "setting"]):
        w, w2 = t[(t.span == span) & (t.setting == "W")].set_index("group"), t[(t.span == span) & (t.setting == "W2")].set_index("group")
        x = v.set_index("group")
        captured = (x.paired_es - w.paired_es).sum() / (w2.paired_es - w.paired_es).sum()
        cost = (w.gain - x.gain).sum() / (w.gain - w2.gain).sum()
        pooled.append(dict(span=span, setting=name, gain=x.gain.mean(), paired_es=x.paired_es.mean(), captured=captured, cost=cost, edge=captured - cost, years_passed=x.years_passed.mean()))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(HERE / "pooled.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(t[t.setting.isin(["W", "W2"])].groupby(["span", "setting"])[["gain", "paired_es", "years_passed"]].mean().round(1).to_string())
    print(pooled.pivot(index="setting", columns="span", values=["captured", "cost", "edge"]).reindex(SETTINGS).round(2).to_string())
    print(pooled.pivot(index="setting", columns="span", values=["gain", "paired_es", "years_passed"]).reindex(SETTINGS).round(1).to_string())
    for span in ("train", "holdout"):
        print(span, "edge by group")
        print(e[e.span == span].pivot(index="group", columns="setting", values="edge").reindex(index=list(GROUPS), columns=SETTINGS).round(2).to_string())


if __name__ == "__main__":
    main()
