"""收盘位置（CLV）延续 / 反转的稳健性（与对冲规则无关，面板统计）：
  1. 市场 vs 个股：次日涨跌减去当日 711 只的截面平均（去掉市场共同部分）后是否还在；
  2. 流动性：按 20 日均成交额分档；
  3. 价格离散：当日振幅 / σ 很小时 CLV 只由几个价位决定，按振幅分档；
  4. 持续性：用昨天的 CLV 预测（不用当天收盘信息）。
延续度单位 σ，> 0 延续、< 0 反转；涨跌停日不计入。

python -m src.clv_robust
"""
import numpy as np
import pandas as pd

from . import config as C
from . import grid711 as G

OUT = G.OUT


def load():
    p = pd.read_parquet(OUT / "continuation_panel.parquet")
    codes = p.code.unique()
    rng = []
    for c in codes:
        o = pd.read_csv(C.DATA_DIR / "stocks_ohlc" / f"{c}.csv", parse_dates=["date"]).set_index("date")
        x = pd.DataFrame(dict(range=np.log(o.high / o.low), clv_raw=((o.close - o.low) / (o.high - o.low)).where(o.high > o.low)))
        x["clv_raw_lag"] = x.clv_raw.shift(1)
        x["code"] = c
        rng.append(x)
    rng = pd.concat(rng).reset_index().rename(columns={"index": "date"})
    p = p.reset_index().rename(columns={"index": "date"})
    p = p.merge(rng, on=["date", "code"], how="left")
    # 截面平均（同一天 711 只）：市场共同部分
    allr = pd.read_parquet(OUT / "continuation_panel.parquet").reset_index().rename(columns={"index": "date"})
    mkt_f1 = allr.groupby("date").f1.mean()
    p["f1_mkt"] = p.date.map(mkt_f1)
    s = np.sign(p.r)
    p["c1_resid"] = s * (p.f1 - p.f1_mkt) / p.sd
    p["range_sd"] = p.range / p.sd
    # 昨天的 CLV，按昨天的涨跌方向对齐，预测今天收盘之后（f1）的方向：用 sign(昨天涨跌)
    return p


def yearly(h, col):
    y = h.groupby("year")[col].mean()
    return pd.Series(dict(mean=h[col].mean(), years_pos=int((y > 0).sum()), t=y.mean() / (y.std(ddof=1) / np.sqrt(len(y))),
                          share=len(h)))


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    p = load()
    p["clv_b"] = pd.cut(p.clv_aligned, [-0.01, 0.2, 0.4, 0.6, 0.8, 1.01])
    n = len(p)
    print("1. 原始 c1 与去掉市场后的 c1_resid，按 CLV 分档")
    a = p.groupby("clv_b", observed=True).apply(lambda h: pd.concat([yearly(h, "c1").add_prefix("raw_"), yearly(h, "c1_resid").add_prefix("resid_")]))
    a["raw_share"] /= n
    print(a.drop(columns=["resid_share"]).round(3).to_string())
    print("\n2. 按 20 日均成交额分档：强收（>0.8）与弱收（≤0.4）的 c1_resid")
    p["adv_b"] = pd.cut(p.adv, [0, 1e8, 3e8, 1e9, 1e13], labels=["<1亿", "1–3亿", "3–10亿", ">10亿"])
    p["clv2"] = np.select([p.clv_aligned <= 0.4, p.clv_aligned > 0.8], ["弱收", "强收"], "中")
    b = p[p.clv2 != "中"].groupby(["adv_b", "clv2"], observed=True).apply(lambda h: yearly(h, "c1_resid"))
    print(b.round(3).unstack("clv2").to_string())
    print("\n3. 按当日振幅 / σ 分档")
    p["rg_b"] = pd.cut(p.range_sd, [0, 1, 2, 3, 99])
    c = p[p.clv2 != "中"].groupby(["rg_b", "clv2"], observed=True).apply(lambda h: yearly(h, "c1_resid"))
    print(c.round(3).unstack("clv2").to_string())
    print("\n4. 只用昨天的 CLV（今天的涨跌方向与昨天相同时才对齐）：今天收盘后（f1）的延续度")
    q = p.copy()
    q["clv_lag_al"] = np.where(q.r > 0, q.clv_raw_lag, 1 - q.clv_raw_lag)
    q["lag_b"] = pd.cut(q.clv_lag_al, [-0.01, 0.2, 0.4, 0.6, 0.8, 1.01])
    print(q.groupby("lag_b", observed=True).apply(lambda h: yearly(h, "c1_resid")).round(3).to_string())
