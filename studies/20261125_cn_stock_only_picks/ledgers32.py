# Per-book cash of any library setting from the corrected caches, and the tail and resampling statistics.

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUTPUTS = ROOT / "outputs"
FIXED = OUTPUTS / "20261125_cn_factor_fix"
CATALOG = pd.read_csv(HERE.parent / "20261124_cn_full_library" / "catalog.csv").set_index("sid")
AFFECTED = set(json.loads((HERE.parent / "20261125_cn_factor_fix" / "affected_months.json").read_text()))
SIZE = dict(r50=50, r100=100, large=100, small=100, highvol=100, lowvol=100, C03=50, C08=50, C02=50, C04=50)
MONTHS = [100 * y + k for y in range(2013, 2026) for k in range(1, 12 if y == 2025 else 13) if 100 * y + k != 201601]
YEARS = np.array(MONTHS) // 100
STORES20 = ("books_final", "risk", "etf_verified", "retry")


def place(relative, m):
    return (FIXED if m in AFFECTED else OUTPUTS) / relative / f"{m}.npz"


def stores(g, stage):
    if stage == 20:
        return [f"20261124_cn_963_intraday/{s}" for s in STORES20]
    if g in ("r100", "C03"):
        return ["20261124_cn_tail_repair" if stage == 21 else "20261124_cn_tail_frontier"]
    return [f"20261124_cn_full_library/{stage}"]


def ledger(g, sids):
    """(154, 500, 1 + len(sids), 2): net and cost in CNY of daily followed by the listed settings."""
    wanted = [("daily", 20)] + [(CATALOG.rule[s], int(CATALOG.stage[s])) for s in sids]
    out = np.full((len(MONTHS), 500, len(wanted), 2), np.nan)
    for k, m in enumerate(MONTHS):
        opened = {}
        for j, (name, stage) in enumerate(wanted):
            for store in stores(g, stage):
                if store not in opened:
                    with np.load(place(store, m)) as f:
                        opened[store] = (f["names"].tolist(), f[g][:, :, :2])
                names, cash = opened[store]
                if name in names:
                    out[k, :, j] = cash[:, names.index(name)]
                    break
    assert np.isfinite(out).all()
    return out


def es(x):
    x = np.sort(np.asarray(x).reshape(-1))
    assert len(x) % 20 == 0
    return x[: len(x) // 20].mean()


@njit(cache=True)
def weighted_es(values, labels, weights, count):
    """Mean of the lowest `count` books when every book of month q is repeated weights[q] times; values sorted ascending."""
    left, total = count, 0.0
    for i in range(len(values)):
        w = weights[labels[i]]
        if w >= left:
            return (total + left * values[i]) / count
        total += w * values[i]
        left -= w
    return np.nan


def resample(net, draws=1000, seed=3201):
    """Share of whole-month resamples in which the rule passes both yearly gates in all 13 years. net: (154, 500, 2) daily, rule."""
    rng = np.random.default_rng(seed)
    ok = np.ones(draws, dtype=bool)
    for year in range(2013, 2026):
        a = net[YEARS == year]
        n = len(a)
        flat = a.reshape(-1, 2)
        labels = np.repeat(np.arange(n), 500)
        order = [np.argsort(flat[:, j], kind="stable") for j in (0, 1)]
        means = a.mean(axis=1)
        w = rng.multinomial(n, np.ones(n) / n, size=draws)
        for d in range(draws):
            tails = [weighted_es(flat[order[j], j], labels[order[j]], w[d], n * 25) for j in (0, 1)]
            ok[d] &= (w[d] @ (means[:, 1] - means[:, 0]) >= 0) and (tails[1] > tails[0])
    return ok.mean()


def metrics(g, net, cost):
    """Summary of one rule against daily. net, cost: (154, 500, 2) in CNY."""
    unit = SIZE[g] * 300.0
    net, cost = net / unit, cost / unit
    gain = net[..., 1] - net[..., 0]
    years = []
    for y in range(2013, 2026):
        a = net[YEARS == y]
        years.append((y, a[..., 1].mean() - a[..., 0].mean(), es(a[..., 1]) - es(a[..., 0]), es(a[..., 1]), es(a[..., 0])))
    a = pd.DataFrame(years, columns=["year", "gain", "margin", "rule_es", "daily_es"])
    worst, weak = a.loc[a.rule_es.idxmin()], a.loc[a.margin.idxmin()]
    return dict(gain_bp=gain.mean(), saved_bp=(cost[..., 0] - cost[..., 1]).mean(), years_passed=int(((a.gain >= 0) & (a.margin > 0)).sum()),
                min_mean_gain_bp=a.gain.min(), min_tail_margin_bp=weak.margin, weak_year=int(weak.year), abs_worst_year=int(worst.year), abs_rule_es_bp=worst.rule_es,
                abs_daily_es_bp=worst.daily_es, paired_es_bp=es(gain), months_gain_positive=int((gain.mean(axis=1) > 0).sum()), boot_pass=resample(net))
