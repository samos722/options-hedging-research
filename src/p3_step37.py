"""call 专项第 37 步：deep hedging 收益的因子归因（诊断，2026-11-03，见 docs/第三阶段_研究日志.md）。

逐日（规则 − 现任）的截面平均（bp / 天，711 只 1 月起息）对同一天的因子收益回归，因子分组只用前一天收盘已知的信息：
  大盘 = 711 + 249 只等权日收益；小盘 = 20 日成交额最低三分位 − 最高三分位；
  周度反转 = 过去 5 天跌得最多的三分位 − 涨得最多的三分位；涨停延续 = 前一天收盘涨停的股票当天平均收益 − 等权。

python -m src.p3_step37 factors          # → p3/factors_daily.parquet
python -m src.p3_step37 attr             # → p3/factor_attr.csv
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import grid711 as G
from . import stock_pipeline as P
from .band_econ import _init
from .clv_holdout import holdout_codes
from .p3 import OUTD

FAC = ["大盘", "小盘", "周度反转", "涨停延续"]


def _one(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    lr = np.log(close).diff()
    lim = pd.Series(np.asarray(P._limit_dir(code, lr.fillna(0.0)), dtype=float), index=close.index)
    return pd.DataFrame(dict(code=code, r=np.expm1(lr), adv=np.log(amount.rolling(20, min_periods=5).mean().shift(1)),
                             r5=np.log(close).diff(5).shift(1), lim1=lim.shift(1)), index=close.index).dropna(subset=["r"])


def factors():
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    codes = main + [c for c in holdout_codes() if c not in set(main)]
    with Pool(12, initializer=_init) as pool:
        d = pd.concat([x for x in pool.map(_one, codes, chunksize=8) if x is not None])
    d.index.name = "date"
    d = d.reset_index()
    d = d[d.date >= "2016-01-01"]
    rows = []
    for t, h in d.groupby("date"):
        mk = h.r.mean()
        a, b = h.adv.quantile([1 / 3, 2 / 3]), h.r5.quantile([1 / 3, 2 / 3])
        up = h[h.lim1 > 0]
        rows.append(dict(date=t, 大盘=mk, 小盘=h.r[h.adv <= a.iloc[0]].mean() - h.r[h.adv >= a.iloc[1]].mean(),
                         周度反转=h.r[h.r5 <= b.iloc[0]].mean() - h.r[h.r5 >= b.iloc[1]].mean(),
                         涨停延续=(up.r.mean() - mk) if len(up) >= 3 else 0.0, n_up=len(up)))
    f = pd.DataFrame(rows).set_index("date")
    f.to_parquet(OUTD / "factors_daily.parquet")
    print((f[FAC].mean() * 245 * 1e4).round(0).to_string(), "\n年化 bp；t：")
    print((f[FAC].mean() / f[FAC].std() * np.sqrt(len(f))).round(2).to_string())


SERIES = [("spa_daily_call_dl2", "deep hedging M1（目标偏移）", "第二版 M1"), ("spa_daily_call_lin", "deep hedging 蒸馏的线性规则", "蒸馏的线性规则"),
          ("spa_daily_call_step35", "deep hedging 逐年滚动 M1", "逐年滚动 M1"), ("spa_daily_call_dl2", "现任 + 涨跌停潮不追", "24a 涨跌停潮不追")]


def attr():
    f = pd.read_parquet(OUTD / "factors_daily.parquet")
    rows = []
    for fn, col, lab in SERIES:
        try:
            d = pd.read_parquet(OUTD / f"{fn}.parquet")
        except FileNotFoundError:
            continue
        y = (d[col] - d["最终规则"]).rename("y")
        for per, a in (("2018 以后", "2018-01-01"), ("2021 以后", "2021-01-01")):
            z = pd.concat([y, f[FAC] * 100], axis=1, join="inner").loc[a:]
            X = sm.add_constant(z[FAC])
            r = sm.OLS(z.y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
            r0 = sm.OLS(z.y, np.ones(len(z))).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
            row = dict(rule=lab, period=per, n=len(z), raw_ann=r0.params.iloc[0] * 245, raw_t=r0.tvalues.iloc[0],
                       alpha_ann=r.params["const"] * 245, alpha_t=r.tvalues["const"], r2=r.rsquared)
            for k in FAC:
                row[f"b_{k}"], row[f"t_{k}"] = r.params[k], r.tvalues[k]
                row[f"贡献_{k}"] = r.params[k] * z[k].mean() * 245
            rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(OUTD / "factor_attr.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    {"factors": factors, "attr": attr}[sys.argv[1]]()
