"""第三阶段推荐规则的拆解统计（2026-11-02）：单份合约"推荐 − 现任"的中位数 / 平均 / 去掉最高 1% 后的平均，
三种成本口径下的配对增益，以及一年的交易成本。写到 outputs/stocks/grid711/p3/rec_stats.csv 给报告读。

python -m src.p3_recstats
"""
import pandas as pd

from .p3 import OUTD, INCUMBENT

REC = {"call": ("step12", "Zakamouline γ1000 + 强收 + VWAP 并集 + 炸板（仅两融标的）"), "snowball": ("step11", "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板")}


def main():
    rows = []
    for st, (tag, rule) in REC.items():
        d = pd.read_parquet(OUTD / f"{tag}_contracts.parquet")
        d = d[(d.structure == st) & ~((d["sample"] == "711") & (d.kind == "1 月起息") & d.window.isin(["2016", "2017"]))]
        for (sc, smp, kd), h in d.groupby(["scenario", "sample", "kind"]):
            pv = h.pivot_table(index=["code", "window"], columns="rule", values="pnl")
            df = pv[rule] - pv[INCUMBENT[st]]
            cost = h.groupby("rule").cost.mean()
            rows.append(dict(structure=st, rule=rule, scenario=sc, sample=smp, kind=kd, median=df.median(), mean=df.mean(),
                             trim_mean=df[df < df.quantile(0.99)].mean(), p1=df.quantile(0.01), p99=df.quantile(0.99),
                             cost_rule=cost[rule], cost_inc=cost[INCUMBENT[st]], cost_daily=cost["每日对冲"]))
    r = pd.DataFrame(rows)
    r.to_csv(OUTD / "rec_stats.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(r.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
