# Tables of the three-way split, in bp of book notional.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from split43 import FIELDS, GROUPS, MONTHS, OUT, SIDS  # noqa: E402

PARTS = ["stock", "market", "common", "specific"]
YEARS = np.array(MONTHS) // 100


def books(g):
    """(154, 500, rules, columns) in bp: gain, saved, then every field after cost."""
    unit = GROUPS[g] * 300.0
    out = []
    for m in MONTHS:
        with np.load(OUT / f"{m}.npz") as f:
            a, d = f[g] / unit, f[g + "_daily"] / unit
        out.append(np.concatenate([a[:, :, :1] - d[:, None, :1], d[:, None, 1:] - a[:, :, 1:2], a[:, :, 2:]], axis=2))
    return np.stack(out)


def market_days():
    """Days since 2013 on which the roster equal-weight return moved 4% or more, by calendar year."""
    from split43 import load, roster_market

    p = load()
    m = pd.Series(roster_market(p), index=p.dates)
    m = m[m.index >= "2013-01-01"]
    big = m[m.abs() >= 0.04]
    t = pd.DataFrame(dict(days=m.groupby(m.index.year).size(), big=big.groupby(big.index.year).size(), big_up=(big > 0).groupby(big.index.year).sum())).fillna(0).astype(int)
    t.rename_axis("year").to_csv(HERE / "market_days.csv")
    after = m.shift(-1)
    pd.Series(dict(autocorrelation=m.autocorr(), next_after_rise_4=after[m >= 0.04].mean(), next_after_fall_4=after[m <= -0.04].mean(), days_rise_4=int((m >= 0.04).sum()),
                   days_fall_4=int((m <= -0.04).sum()))).to_csv(HERE / "market_stats.csv", header=False, float_format="%.6f")


def main():
    market_days()
    cols = ["gain", "saved"] + FIELDS[2:]
    means, stable, tails, monthly, yearly, hedged = [], [], [], [], [], []
    for g in GROUPS:
        x = books(g)
        for j, sid in enumerate(SIDS):
            v = pd.DataFrame(x[:, :, j].reshape(-1, len(cols)), columns=cols)
            v["month"] = np.repeat(MONTHS, x.shape[1])
            v["year"] = v.month // 100
            assert np.abs(v.gain - v.saved - v.fin - v.stock).max() < 1e-6 and np.abs(v.stock - v.market - v.common - v.specific).max() < 1e-6
            key = dict(group=g, sid=sid)
            means.append({**key, **v[cols].mean().to_dict()})
            bym, byy = v.groupby("month")[cols].mean(), v.groupby("year")[cols].mean()
            monthly.append(bym.reset_index().assign(**key))
            yearly.append(byy.reset_index().assign(**key))
            for part in PARTS:
                stable.append({**key, "part": part, "mean": v[part].mean(), "months_positive": int((bym[part] > 0).sum()), "month_std": bym[part].std(ddof=0),
                               "worst_month": int(bym[part].idxmin()), "worst_month_bp": bym[part].min(), "years_positive": int((byy[part] > 0).sum()),
                               "worst_year": int(byy[part].idxmin()), "worst_year_bp": byy[part].min(), "book_std": v[part].std(ddof=0)})
            # added after the results were seen, not in the protocol: the gain with the market part, then also the common part, taken out
            k = len(v) // 20
            hedged.append({**key, "gain": v.gain.mean(), "paired_es": np.sort(v.gain)[:k].mean(), "no_market_gain": (v.gain - v.market).mean(),
                           "no_market_es": np.sort(v.gain - v.market)[:k].mean(), "no_basket_gain": (v.gain - v.market - v.common).mean(),
                           "no_basket_es": np.sort(v.gain - v.market - v.common)[:k].mean()})
            low = v.nsmallest(len(v) // 20, "gain", keep="first")
            tails.append({**key, "books": len(low), **low[["gain", "saved", "fin"] + PARTS].mean().to_dict(), "months": low.month.nunique(),
                          "top_year": int(low.year.mode()[0]), "top_year_share": (low.year == low.year.mode()[0]).mean()})
    order = ["group", "sid"]
    pd.DataFrame(means)[order + cols].to_csv(HERE / "parts.csv", index=False, float_format="%.4f")
    pd.DataFrame(stable).to_csv(HERE / "stability.csv", index=False, float_format="%.4f")
    pd.DataFrame(tails).to_csv(HERE / "tail.csv", index=False, float_format="%.4f")
    pd.DataFrame(hedged).to_csv(HERE / "without_market.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(hedged).round(2).to_string())
    pd.concat(monthly)[order + ["month", "gain", "saved", "fin"] + PARTS + ["mean_gap", "drift"]].to_csv(HERE / "monthly.csv", index=False, float_format="%.4f")
    pd.concat(yearly)[order + ["year", "gain", "saved", "fin"] + PARTS].to_csv(HERE / "yearly.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(means)[order + cols].round(2).to_string())
    print(pd.DataFrame(stable).round(2).to_string())
    print(pd.DataFrame(tails).round(2).to_string())


if __name__ == "__main__":
    main()
