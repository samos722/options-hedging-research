"""第 37 步补充：各条规则相对每日对冲的因子归因（2026-11-03，诊断）。python -m src.p3_step37b → p3/factor_attr_vs_daily.csv"""
import sys

import numpy as np, pandas as pd, statsmodels.api as sm
from src.p3 import OUTD
from src.p3_step37 import FAC
f = pd.read_parquet(OUTD / "factors_daily.parquet")
jobs = [("call", "spa_daily_call_all", "最终规则", "call 现任（每日 + 强收不追）"),
        ("call", "spa_daily_call_all", "Zakamouline γ1000 + 强收 + VWAP 并集 + 炸板（仅两融标的）", "call 第三阶段推荐"),
        ("call", "spa_daily_call_dl2", "deep hedging M1（目标偏移）", "call deep hedging M1（2021 起样本外）"),
        ("snowball", "spa_daily_snowball_all", "WW γ30 + 上限 5%（不加条件）", "雪球 WW 带（不加条件）"),
        ("snowball", "spa_daily_snowball_all", "部分调整 50%（不加条件）", "雪球 调一半（不加条件）"),
        ("snowball", "spa_daily_snowball_all", "最终规则 + 涨跌停推迟", "雪球 现任（WW + 强收 + 涨跌停推迟）"),
        ("snowball", "spa_daily_snowball_all", "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板", "雪球 推荐"),
        ("snowball", "spa_daily_snowball_all", "部分调整 50% + 上限 10% + 强收 + 涨跌停推迟 + 炸板", "雪球 备选（调一半）")]
rows = []
for st, fn, col, lab in jobs:
    d = pd.read_parquet(OUTD / f"{fn}.parquet")
    a = "2021-01-01" if "dl2" in fn else "2018-01-01"
    z = pd.concat([d[col].rename("y"), f[FAC] * 100], axis=1, join="inner").loc[a:]
    r = sm.OLS(z.y, sm.add_constant(z[FAC])).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
    r0 = sm.OLS(z.y, np.ones(len(z))).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
    row = dict(rule=lab, raw=r0.params.iloc[0] * 245, raw_t=r0.tvalues.iloc[0], alpha=r.params["const"] * 245, alpha_t=r.tvalues["const"], r2=r.rsquared,
               beta_mkt=r.params["大盘"], t_mkt=r.tvalues["大盘"])
    for k in FAC:
        row["c_" + k] = r.params[k] * z[k].mean() * 245
    rows.append(row)
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.round(2).to_string(index=False))
t.to_csv(OUTD / "factor_attr_vs_daily.csv", index=False, encoding="utf-8-sig")
