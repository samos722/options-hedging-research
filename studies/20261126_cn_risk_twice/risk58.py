# Variance-ranked Delta orders on Wednesday and the last trading day of the week, on each portfolio's own interval.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
import guard52  # noqa: E402  sets the corrected panel
import summary52  # noqa: E402
from guard52 import GROUPS, MENU, MONTHS, PERIOD, ROOT, arrays, holds, prepare, replay, setup  # noqa: E402
from summary52 import SPANS, metrics  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
BASE = ROOT / "outputs" / "20261126_cn_tail_protection"
DIAL = ROOT / "outputs" / "20261126_cn_protection_dial"
F = {k: j for j, k in enumerate(summary52.FIELDS)}
NAMES = summary52.NAMES
SAMPLE = [201509, 201908, 202307]


def month(p, market, models, m, twice=True):
    """group -> (500, fields): the variance-ranked selection on the check days of the month's cohort."""
    z = prepare(p, m)
    a = arrays(z)
    close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend = a
    window = int(z.dt - z.start)
    check = weekend.astype(np.bool_) | (dow == 2) if twice else weekend.astype(np.bool_)
    days = np.flatnonzero(check[:window])
    order = np.full(len(check), -1)
    order[days] = np.arange(len(days))
    end = z.p.ret_dates.get_indexer(z.p.dates[z.ii[days]])
    hist = z.p.ret[(end[:, None] + np.arange(-60, 0))[:, :, None], z.valid].transpose(0, 2, 1)
    hist = hist - hist.mean(axis=2, keepdims=True)
    fac = np.ascontiguousarray(np.stack([(zz * lam[:, None, :])[z.ii][:, z.valid] for zz, lam, _ in models], axis=2).transpose(1, 0, 2, 3))
    common = (close, target, width, shares, sd, adv, lim, np.ascontiguousarray(z.mid), fix, last, phase, np.ascontiguousarray(check), window, order,
              np.ascontiguousarray(hist @ hist.transpose(0, 2, 1)), holds(*a, np.array(MENU["daily"], dtype=float)), np.ascontiguousarray(market[z.ii]), fac,
              np.ascontiguousarray(models[1][2][z.ii][:, z.valid].T))
    off = np.zeros(len(check), dtype=np.bool_)
    return {g: replay(z.books[g], PERIOD[g], True, 0, 2, False, np.zeros(z.books[g].shape), False, 0.0, off, *common) for g in GROUPS}


def reconcile(p, market, models):
    """With the weekend as the only check day the result must equal study 52's R."""
    rows = []
    for m in SAMPLE:
        mine = month(p, market, models, m, twice=False)
        with np.load(BASE / f"{m}.npz") as old:
            for g in GROUPS:
                rows.append(dict(month=m, group=g, books=len(mine[g]), gap_cny=np.abs(mine[g][:, :4] - old[g][:, 2, :4]).max()))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    print("largest gap against study 52 with weekend-only checks:", t.gap_cny.max())


def tabulate():
    rows = []
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d, pr = [], [], []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as f, np.load(BASE / f"{m}.npz") as old, np.load(DIAL / f"{m}.npz") as dial:
                x.append(np.stack([old[g][:, 1], old[g][:, 2], dial[g][:, 4], f[g]], axis=1))
                d.append(old[g + "_daily"])
                pr.append(old[g + "_premium"])
        x, d, pr = np.stack(x), np.stack(d), np.stack(pr)
        assert x[..., F["open"]].max() < 1e-3
        daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
        for j, name in enumerate(("W", "R", "W2", "R2")):
            a = x[:, :, j]
            net = (pr + a[..., 3] - a[..., 2] - a[..., 0] - a[..., 1]) / unit
            parts = dict(net=net, gain=net - daily, saved=((d[..., 0] + d[..., 1]) - (a[..., 0] + a[..., 1])) / unit, fin=(d[..., 2] - a[..., 2]) / unit, stock=a[..., F["gap"]] / unit,
                         market=a[..., F["market"]] / unit, factors=a[..., [F[f"no_limit_{k}"] for k in NAMES]].sum(axis=-1) / unit, limit=a[..., F["limit"]] / unit,
                         orders=a[..., F["orders"]] / GROUPS[g])
            parts["resid"] = parts["stock"] - parts["market"] - parts["factors"] - parts["limit"]
            for span, (lo, hi) in SPANS.items():
                rows.append(dict(group=g, period=PERIOD[g], setting=name, span=span, **metrics(daily, parts, lo, hi)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print(t.groupby(["span", "setting"])[["gain", "paired_es", "years_passed", "saved", "mean_factors", "mean_market", "orders_per_stock"]].mean().round(1).to_string())
    for span in ("train", "holdout", "all"):
        for col in ("gain", "paired_es", "years_passed"):
            print(span, col)
            print(t[t.span == span].pivot(index="group", columns="setting", values=col).reindex(index=list(GROUPS), columns=["W", "R", "W2", "R2"]).round(1).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, _ = setup()
    reconcile(p, market, models)
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, m))
        print(m, flush=True)
    tabulate()


if __name__ == "__main__":
    main()
