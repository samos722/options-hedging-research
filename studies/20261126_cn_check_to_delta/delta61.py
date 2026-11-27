# Check days that send every unscheduled stock straight back to Delta, with each portfolio's interval schedule and with no schedule.

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261126_cn_protection_dial"))
import dial54  # noqa: E402  sets the corrected panel
import summary52  # noqa: E402
from dial54 import GROUPS, MONTHS, PERIOD, ROOT, N, inputs, replay, setup  # noqa: E402
from replay30 import CAL, END, WED, arrays, rule  # noqa: E402
from replay32 import one  # noqa: E402
from summary52 import SPANS, metrics  # noqa: E402

OUT = ROOT / "outputs" / HERE.name
BASE = ROOT / "outputs" / "20261126_cn_tail_protection"
DIAL = ROOT / "outputs" / "20261126_cn_protection_dial"
F = {k: j for j, k in enumerate(summary52.FIELDS)}
NAMES = summary52.NAMES
NEVER = 10**6
# setting -> (check days a week, own interval schedule)
SETTINGS = {"D1": (1, True), "D2": (2, True), "C1": (1, False), "C2": (2, False)}
SAMPLE = [201509, 201908, 202307]


@njit(cache=True, parallel=True)
def engine(close, target, width, shares, sd, adv, lim, fix, last, premium, phase, dow, weekend, r):
    """linear, impact, funding and stock P&L of one per-stock rule on every contract, from the study-32 engine."""
    out = np.zeros((close.shape[0], 4))
    for i in prange(close.shape[0]):
        hold = np.zeros(close.shape[1])
        a = one(close[i], target[i], width[i], shares[i], sd[i], adv[i], lim[i], fix[i], last[i], premium[i], phase[i], dow, weekend, r, hold)
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = a[1], a[2], a[3], a[4]
    return out


def month(p, market, models, drift, m):
    """group -> (500, settings, fields) in CNY."""
    z, calendars, common = inputs(p, market, models, drift, m)
    return z, calendars, {g: np.stack([replay(z.books[g], PERIOD[g] if scheduled else NEVER, calendars[days], 0.0, *common) for days, scheduled in SETTINGS.values()], axis=1)
                          for g in GROUPS}


def reconcile(p, market, models, drift):
    """The two unscheduled settings against the library engine's calendar rules with a zero band."""
    rows = []
    for m in SAMPLE:
        z, calendars, mine = month(p, market, models, drift, m)
        a = arrays(z)
        for name, r in (("C1", rule(CAL, END, 0.0)), ("C2", rule(CAL, WED | END, 0.0))):
            per_stock = engine(*a, np.array(r, dtype=float)) * N
            for g in GROUPS:
                rows.append(dict(month=m, group=g, setting=name, books=len(z.books[g]),
                                 gap_cny=np.abs(mine[g][:, list(SETTINGS).index(name), :4] - per_stock[z.books[g]].sum(axis=1)).max()))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    print("largest gap against the library engine:", t.gap_cny.max())


def tabulate():
    rows = []
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d, pr = [], [], []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as f, np.load(BASE / f"{m}.npz") as old, np.load(DIAL / f"{m}.npz") as dial:
                x.append(np.concatenate([dial[g][:, [1, 4]], f[g]], axis=1))
                d.append(old[g + "_daily"])
                pr.append(old[g + "_premium"])
        x, d, pr = np.stack(x), np.stack(d), np.stack(pr)
        assert x[..., F["open"]].max() < 1e-3
        daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
        for j, name in enumerate(["W", "W2"] + list(SETTINGS)):
            a = x[:, :, j]
            net = (pr + a[..., 3] - a[..., 2] - a[..., 0] - a[..., 1]) / unit
            parts = dict(net=net, gain=net - daily, saved=((d[..., 0] + d[..., 1]) - (a[..., 0] + a[..., 1])) / unit, fin=(d[..., 2] - a[..., 2]) / unit, stock=a[..., F["gap"]] / unit,
                         market=a[..., F["market"]] / unit, factors=a[..., [F[f"no_limit_{k}"] for k in NAMES]].sum(axis=-1) / unit, limit=a[..., F["limit"]] / unit,
                         orders=a[..., F["orders"]] / GROUPS[g])
            parts["resid"] = parts["stock"] - parts["market"] - parts["factors"] - parts["limit"]
            for span, (lo, hi) in SPANS.items():
                rows.append(dict(group=g, setting=name, span=span, **metrics(daily, parts, lo, hi)))
    t = pd.DataFrame(rows)
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    order = ["W", "D1", "C1", "W2", "D2", "C2"]
    print(t.groupby(["span", "setting"])[["gain", "paired_es", "years_passed", "saved", "mean_factors", "mean_market", "orders_per_stock"]].mean().round(1).to_string())
    for span in ("train", "holdout", "all"):
        for col in ("gain", "paired_es", "years_passed"):
            print(span, col)
            print(t[t.span == span].pivot(index="group", columns="setting", values=col).reindex(index=list(GROUPS), columns=order).round(1).to_string())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, market, models, drift = setup()
    reconcile(p, market, models, drift)
    for m in MONTHS:
        if not (OUT / f"{m}.npz").exists():
            np.savez(OUT / f"{m}.npz", **month(p, market, models, drift, m)[2])
        print(m, flush=True)
    tabulate()


if __name__ == "__main__":
    main()
