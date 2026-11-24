"""收盘价相对当日 VWAP（成交额 / 成交量，不复权）的偏离——收盘价格压力的另一种量法。与对冲规则无关的面板统计：
  偏离（顺当天涨跌方向）= sign(当天涨跌) × ln(收盘 / VWAP) / 日波动；> 0 表示收在当天平均成交价之上（顺方向）。
看次日（去市场）延续度按偏离分档、逐年，以及与收盘位置（CLV）交叉——偏离在 CLV 之外是否还有信息。
股票池 711 只；涨跌停日不计。

python -m src.vwap_pressure
"""
import numpy as np
import pandas as pd

from . import grid711 as G
from .fetch_raw_daily import RAW_DIR

OUT = G.OUT


def load():
    p = pd.read_parquet(OUT / "continuation_panel.parquet").reset_index().rename(columns={"index": "date"})
    parts = []
    for c in p.code.unique():
        f = RAW_DIR / f"{c}.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, parse_dates=["date"])
        d = d[(d.volume > 0) & (d.amount > 0)]
        parts.append(pd.DataFrame(dict(code=c, date=d.date, dev_raw=np.log(d.close / (d.amount / d.volume)))))
    v = pd.concat(parts)
    p = p.merge(v, on=["code", "date"], how="inner")
    p["dev"] = np.sign(p.r) * p.dev_raw / p.sd
    p["c1r"] = np.sign(p.r) * (p.f1 - p.groupby("date").f1.transform("mean")) / p.sd
    p["c1"] = np.sign(p.r) * p.f1 / p.sd
    return p


def yt(h, col):
    y = h.groupby("year")[col].mean()
    return pd.Series(dict(share=len(h), mean=h[col].mean(), pos=int((y > 0).sum()), t=y.mean() / (y.std(ddof=1) / np.sqrt(len(y)))))


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    p = load()
    n = len(p)
    p["dev_b"] = pd.qcut(p.dev, 5, labels=["偏离 Q1（收在 VWAP 下，逆方向）", "Q2", "Q3", "Q4", "偏离 Q5（收在 VWAP 上，顺方向）"])
    edges = p.groupby("dev_b", observed=True).dev.agg(["min", "max"])
    print(f"{p.code.nunique()} 只，{n} 个股票-日；偏离五分位边界（σ）："); print(edges.round(3).to_string())
    for col in ("c1", "c1r"):
        t = p.groupby("dev_b", observed=True).apply(lambda h: yt(h, col))
        t["share"] /= n
        print(f"\n次日延续度 {col}（σ），按收盘相对 VWAP 的偏离："); print(t.round(3).to_string())
    p["clv_b"] = pd.cut(p.clv_aligned, [-0.01, 0.4, 0.8, 1.01], labels=["弱收", "中", "强收"])
    x = p.groupby(["clv_b", "dev_b"], observed=True).apply(lambda h: yt(h, "c1r")).unstack("dev_b")
    print("\n去市场次日延续度：收盘位置 × 偏离五分位"); print(x["mean"].round(3).to_string()); print("为正年数"); print(x["pos"].to_string())
    rows = []
    for (a, b), h in p.groupby(["clv_b", "dev_b"], observed=True):
        rows.append(dict(clv=a, dev=b, **yt(h, "c1r").to_dict()))
    pd.DataFrame(rows).to_csv(OUT / "vwap_pressure.csv", index=False)
    # 回归：c1r ~ CLV（顺方向） + 偏离，逐日截面（Fama–MacBeth）
    coefs = []
    p = p[np.isfinite(p.dev) & np.isfinite(p.c1r) & p.clv_aligned.notna()]
    for _, g in p.groupby("date"):
        if len(g) < 200:
            continue
        X = np.column_stack([np.ones(len(g)), g.clv_aligned - 0.5, g.dev.clip(-5, 5)])
        b, *_ = np.linalg.lstsq(X, g.c1r.values, rcond=None)
        coefs.append(b)
    c = np.array(coefs)
    pd.DataFrame(c, columns=["const", "clv", "dev"]).to_csv(OUT / "vwap_fm_coefs.csv", index=False)
    print("\n逐日截面回归 c1r ~ 收盘位置 + VWAP 偏离：",
          {nm: f"{c[:, k].mean():+.4f} (t {c[:, k].mean() / (c[:, k].std(ddof=1) / np.sqrt(len(c))):+.1f})" for k, nm in enumerate(["常数", "收盘位置", "偏离"])})
