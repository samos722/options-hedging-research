# Every portfolio at seven hedge intervals under the Wednesday and week-end reset to Delta, to compare its own interval with others.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_protection_dial"))
import dial54  # noqa: E402,F401  sets the corrected panel
import summary52  # noqa: E402
from dial54 import GROUPS, MONTHS, PERIOD, ROOT, inputs, replay, setup  # noqa: E402
from summary52 import SPANS, metrics  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
BASE = ROOT / "outputs" / "20261126_cn_tail_protection"
DELTA = ROOT / "outputs" / "20261126_cn_check_to_delta"
F = {k: j for j, k in enumerate(summary52.FIELDS)}
NAMES = summary52.NAMES
INTERVALS = (5, 7, 8, 9, 10, 11, 15)
OWN, NONE = 1, 3  # study 61 cache: own interval and no schedule, both with the Wednesday and week-end reset


def month(p, market, models, drift, m):
    """group -> (500, intervals, fields) in CNY."""
    z, calendars, common = inputs(p, market, models, drift, m)
    return {g: np.stack([replay(z.books[g], n, calendars[2], 0.0, *common) for n in INTERVALS], axis=1) for g in GROUPS}


def tabulate():
    rows, gaps = [], []
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d, pr = [], [], []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as f, np.load(BASE / f"{m}.npz") as old, np.load(DELTA / f"{m}.npz") as delta:
                x.append(np.concatenate([f[g], delta[g][:, [NONE]]], axis=1))
                d.append(old[g + "_daily"])
                pr.append(old[g + "_premium"])
                gaps.append(dict(month=m, group=g, interval=PERIOD[g], books=len(f[g]), gap_cny=np.abs(f[g][:, INTERVALS.index(PERIOD[g]), :4] - delta[g][:, OWN, :4]).max()))
        x, d, pr = np.stack(x), np.stack(d), np.stack(pr)
        assert x[..., F["open"]].max() < 1e-3
        daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
        for j, name in enumerate([*INTERVALS, "none"]):
            a = x[:, :, j]
            net = (pr + a[..., 3] - a[..., 2] - a[..., 0] - a[..., 1]) / unit
            parts = dict(net=net, gain=net - daily, saved=((d[..., 0] + d[..., 1]) - (a[..., 0] + a[..., 1])) / unit, fin=(d[..., 2] - a[..., 2]) / unit, stock=a[..., F["gap"]] / unit,
                         market=a[..., F["market"]] / unit, factors=a[..., [F[f"no_limit_{k}"] for k in NAMES]].sum(axis=-1) / unit, limit=a[..., F["limit"]] / unit,
                         orders=a[..., F["orders"]] / GROUPS[g])
            parts["resid"] = parts["stock"] - parts["market"] - parts["factors"] - parts["limit"]
            for span, (lo, hi) in SPANS.items():
                rows.append(dict(group=g, interval=name, own=PERIOD[g], span=span, **metrics(daily, parts, lo, hi)))
    gaps = pd.DataFrame(gaps)
    gaps.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    print("largest gap against the study 61 cache at the own interval:", gaps.gap_cny.max())
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    order = [str(n) for n in INTERVALS] + ["none"]
    t["interval"] = t.interval.astype(str)
    for span in ("train", "holdout", "all"):
        for col in ("gain", "paired_es", "years_passed"):
            print(span, col)
            w = t[t.span == span].pivot(index="group", columns="interval", values=col).reindex(index=list(GROUPS), columns=order)
            w.loc["mean"] = w.mean()
            print(w.round(1).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, drift = setup()
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, drift, m))
        print(m, flush=True)
    tabulate()


if __name__ == "__main__":
    main()
