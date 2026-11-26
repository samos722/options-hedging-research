# Tables of the factor attribution, in bp of book notional.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from factor45 import FIELDS, GROUPS, MONTHS, NAMES, OUT, ROOT, SIDS, VARIANTS  # noqa: E402

SPLIT = ROOT / "outputs" / "20261125_cn_reversal_split"
PARTS = ["market"] + NAMES + ["limit", "resid"]


def books(g):
    """(154, 500, rules, variants, fields) factor rows and (154, 500, rules, 3) gain, saved, fin, all in bp."""
    unit = GROUPS[g] * 300.0
    a, b = [], []
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f:
            a.append(f[g] / unit)
        with np.load(SPLIT / f"{m}.npz") as f:
            x, d = f[g] / unit, f[g + "_daily"] / unit
        b.append(np.stack([x[:, :, 0] - d[:, None, 0], d[:, None, 1] - x[:, :, 1], x[:, :, 2]], axis=2))
    return np.stack(a), np.stack(b)


def factor_years():
    rows = []
    for name in VARIANTS:
        t = pd.read_csv(HERE / f"factor_returns_{name}.csv", index_col=0, parse_dates=True)
        for k in NAMES:
            y = t[k].groupby(t.index.year).mean() * 1e4
            full = y[y.index <= 2025]
            rows.append(dict(variant=name, factor=k, mean_daily_bp=t[k][t.index.year <= 2025].mean() * 1e4, positive_days=(t[k][t.index.year <= 2025] > 0).mean(),
                             years_positive=int((full > 0).sum()), worst_year=int(full.idxmin()), worst_year_bp=full.min(), **{str(i): v for i, v in y.items()}))
        if name == "no_limit":
            rows[-1]["left_out_per_day"] = t.left_out.mean()
    pd.DataFrame(rows).to_csv(HERE / "factor_years.csv", index=False, float_format="%.4f")


def next_day():
    """Mean next-day excess return over the roster average, by the size of the previous day's excess return. No factor model involved."""
    from factor45 import load

    p = load()
    c = p.close[p.dates.year <= 2025]
    with np.errstate(invalid="ignore"):
        r = c[1:] / c[:-1] - 1.0
    before, after = r[:-1], r[1:]
    ok = np.isfinite(before) & np.isfinite(after)
    wide = np.where(ok, 1.0, np.nan)
    x = before - np.nanmean(before * wide, axis=1, keepdims=True)
    y = after - np.nanmean(after * wide, axis=1, keepdims=True)
    edges = [-np.inf, -0.09, -0.05, -0.02, 0.0, 0.02, 0.05, 0.09, np.inf]
    names = ["below -9%", "-9% to -5%", "-5% to -2%", "-2% to 0", "0 to 2%", "2% to 5%", "5% to 9%", "above 9%"]
    t = pd.DataFrame(dict(bucket=np.digitize(x[ok], edges[1:-1]), next=y[ok]))
    out = t.groupby("bucket").next.agg(["size", "mean"])
    out["mean"] *= 1e4
    out.index = names
    out.rename_axis("previous_excess").rename(columns=dict(size="stock_days", mean="next_excess_bp")).to_csv(HERE / "next_day.csv", float_format="%.2f")


def main():
    factor_years()
    next_day()
    days = pd.read_csv(HERE / "windows.csv", index_col=0).days.reindex(MONTHS).to_numpy()
    means, stable, tails = [], [], []
    for g in GROUPS:
        a, base = books(g)
        for j, sid in enumerate(SIDS):
            gain = base[:, :, j, 0].reshape(-1)
            low = np.argsort(gain, kind="stable")[: len(gain) // 20]
            for k, name in enumerate(VARIANTS):
                v = pd.DataFrame(a[:, :, j, k].reshape(-1, len(FIELDS)), columns=FIELDS)
                v["resid"] = v.stock - v.market - v[NAMES].sum(axis=1) - v.limit
                v["factors"] = v[NAMES].sum(axis=1)
                v["rest"] = v.stock - v.market
                v["gain"], v["saved"], v["fin"] = gain, base[:, :, j, 1].reshape(-1), base[:, :, j, 2].reshape(-1)
                assert np.abs(v.gain - v.saved - v.fin - v.stock).max() < 1e-6
                v["month"] = np.repeat(MONTHS, a.shape[1])
                key = dict(group=g, sid=sid, variant=name)
                bym = v.groupby("month").mean()
                expo = {"x_" + n: (bym["x_" + n].to_numpy() / days).mean() for n in NAMES}
                means.append({**key, **v[["gain", "saved", "fin", "stock"] + PARTS + ["factors", "rest"]].mean().to_dict(), **expo,
                              "share": v.factors.mean() / v.rest.mean(), "month_r2": 1.0 - bym.resid.var(ddof=0) / bym.rest.var(ddof=0)})
                for part in NAMES + ["factors", "limit", "resid"]:
                    stable.append({**key, "part": part, "mean": v[part].mean(), "months_positive": int((bym[part] > 0).sum()), "month_std": bym[part].std(ddof=0),
                                   "worst_month": int(bym[part].idxmin()), "worst_month_bp": bym[part].min()})
                t = v.iloc[low]
                tails.append({**key, "books": len(t), **t[["gain", "saved", "fin"] + PARTS + ["factors"]].mean().to_dict()})
    pd.DataFrame(means).to_csv(HERE / "attribution.csv", index=False, float_format="%.4f")
    pd.DataFrame(stable).to_csv(HERE / "stability.csv", index=False, float_format="%.4f")
    pd.DataFrame(tails).to_csv(HERE / "tail.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 260)
    m = pd.DataFrame(means)
    print(m[m.variant == "no_limit"].drop(columns=["variant", "gain", "saved", "fin"]).round(2).to_string())
    print(m.groupby("variant")[["share", "month_r2", "resid", "factors"]].agg(["min", "max"]).round(2).to_string())
    t = pd.DataFrame(tails)
    print(t[t.variant != "half_past_two"].round(1).to_string())
    print(pd.read_csv(HERE / "factor_years.csv").round(2).to_string())


if __name__ == "__main__":
    main()
