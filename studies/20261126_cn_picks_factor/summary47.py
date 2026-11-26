# Reconcile the replay with study 44's caches and tabulate the attribution, in bp of book notional.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from books47 import FIELDS, GROUPS, MONTHS, NAMES, OUT, PICKS, ROOT  # noqa: E402

THEIRS = ROOT / "outputs" / "20261125_cn_module96"
PARTS = ["saved", "fin", "market", "factors", "limit", "resid"]
F = {k: j for j, k in enumerate(FIELDS)}


def load(g):
    """mine (154, 500, 2, fields), daily (154, 500, 4), premium (154, 500) in CNY, and the largest gaps against study 44."""
    mine, daily, premium = [], [], []
    worst = np.zeros(3)
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f:
            x, d, pr = f[g], f[g + "_daily"], f[g + "_premium"]
        with np.load(THEIRS / f"{m}.npz") as old, np.load(THEIRS / "csi300" / f"{m}.npz") as index:
            ids, idm = old["ids"].tolist(), index["ids"].tolist()
            worst[0] = max(worst[0], np.abs(np.column_stack([pr + d[:, 3] - d[:, 2] - d[:, 0] - d[:, 1], d]) - old[g][:, 96]).max())
            for k, label in enumerate(PICKS[g]):
                ref = index[g][:, idm.index(label)] if label.endswith("M") else old[g][:, ids.index(label)]
                net = pr + x[:, k, 3] - x[:, k, 2] - x[:, k, 0] - x[:, k, 1]
                worst[1] = max(worst[1], np.abs(np.column_stack([net, x[:, k, :4]]) - ref).max())
                worst[2] = max(worst[2], np.abs(x[:, k, F["gap"]] - (x[:, k, 3] - d[:, 3])).max())
        assert x[:, :, F["open"]].max() < 1e-3
        mine.append(x)
        daily.append(d)
        premium.append(pr)
    return np.stack(mine), np.stack(daily), np.stack(premium), worst


def table(g, x, d, variant):
    """Per book and rule in bp: gain and its parts under one variant."""
    unit = GROUPS[g] * 300.0
    out = []
    for k in range(2):
        a = x[:, :, k].reshape(-1, len(FIELDS)) / unit
        b = d.reshape(-1, 4) / unit
        v = pd.DataFrame(dict(saved=(b[:, 0] + b[:, 1]) - (a[:, 0] + a[:, 1]), fin=b[:, 2] - a[:, 2], stock=a[:, F["gap"]], market=a[:, F["market"]]))
        for n in NAMES:
            v[n] = a[:, F[f"{variant}_{n}"]]
            v["x_" + n] = a[:, F["x_" + n]]
        v["limit"] = a[:, F["limit"]] if variant == "no_limit" else 0.0
        v["factors"] = v[NAMES].sum(axis=1)
        v["resid"] = v.stock - v.market - v.factors - v.limit
        v["gain"] = v.saved + v.fin + v.stock
        v["month"] = np.repeat(MONTHS, x.shape[1])
        out.append(v)
    return out


def main():
    days = pd.read_csv(HERE.parent / "20261125_cn_reversal_factor" / "windows.csv", index_col=0).days.reindex(MONTHS).to_numpy()
    rec, means, twins, tails = [], [], [], []
    for g in PICKS:
        x, d, premium, worst = load(g)
        rec.append(dict(group=g, books=x.shape[0] * x.shape[1], daily_gap_cny=worst[0], rule_gap_cny=worst[1], identity_gap_cny=worst[2]))
        for variant in ("registered", "no_limit"):
            pick, twin = table(g, x, d, variant)
            for role, label, v in (("pick", PICKS[g][0], pick), ("twin", PICKS[g][1], twin)):
                bym = v.groupby("month").mean()
                rest = v.stock - v.market
                row = dict(group=g, rule=label, role=role, variant=variant, **v[["gain", "saved", "fin", "stock", "market"] + NAMES + ["factors", "limit", "resid"]].mean().to_dict(),
                           share=v.factors.mean() / rest.mean(), month_r2=1.0 - bym.resid.var(ddof=0) / (bym.stock - bym.market).var(ddof=0),
                           months_factors_positive=int((bym.factors > 0).sum()), **{"x_" + n: (bym["x_" + n].to_numpy() / days).mean() for n in NAMES})
                means.append(row)
                low = v.nsmallest(len(v) // 20, "gain", keep="first")
                tails.append(dict(group=g, rule=label, role=role, variant=variant, books=len(low), **low[["gain"] + PARTS].mean().to_dict()))
            on, off = (pick, twin) if PICKS[g][0][-1] != "0" else (twin, pick)
            diff = (on[["gain", "stock"] + PARTS + NAMES] - off[["gain", "stock"] + PARTS + NAMES]).mean()
            twins.append(dict(group=g, on=PICKS[g][0] if on is pick else PICKS[g][1], off=PICKS[g][1] if on is pick else PICKS[g][0], variant=variant, **diff.to_dict(),
                              factor_share_of_stock=diff.factors / diff.stock))
    pd.DataFrame(rec).to_csv(HERE / "reconciliation.csv", index=False, float_format="%.3e")
    pd.DataFrame(means).to_csv(HERE / "attribution.csv", index=False, float_format="%.4f")
    pd.DataFrame(twins).to_csv(HERE / "limit_effect.csv", index=False, float_format="%.4f")
    pd.DataFrame(tails).to_csv(HERE / "tail.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rec).to_string())
    m = pd.DataFrame(means)
    print(m[(m.variant == "no_limit")].drop(columns=["variant"]).round(2).to_string())
    print(m[(m.variant == "registered") & (m.role == "pick")][["group", "rule", "gain", "market", "factors", "resid", "share"]].round(2).to_string())
    print(pd.DataFrame(twins).query("variant == 'no_limit'").round(2).to_string())
    print(pd.DataFrame(tails).query("variant == 'no_limit' and role == 'pick'").round(1).to_string())


if __name__ == "__main__":
    main()
