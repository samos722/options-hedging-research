"""涨跌停被阻断时用中证 500 临时替代对冲的事件检验（README 第四部分）。运行：PYTHONPATH=. python src/proxy_hedge.py"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from src import config as C
from src import skip_ml as M
pd.set_option("display.width", 250)
idx = pd.read_csv("data/prices/sh000905.csv", parse_dates=["date"]).set_index("date").close
m = idx.pct_change()
f = pd.read_parquet(M.F_STOCK, columns=["code", "date", "vol", "z0", "lim0", "gem"])
f["r"] = np.expm1(f.z0 * f.vol / np.sqrt(C.DAYS))
f = f.sort_values(["code", "date"])
f["m"] = f.date.map(m)
# 滚动 120 日 beta（滞后一天，事前可得）
def beta(g):
    cov = (g.r * g.m).rolling(120, min_periods=60).mean() - g.r.rolling(120, min_periods=60).mean() * g.m.rolling(120, min_periods=60).mean()
    var = g.m.rolling(120, min_periods=60).var(ddof=0)
    return (cov / var).shift(1)
f["beta"] = f.groupby("code", group_keys=False).apply(beta)
f["r_next"] = f.groupby("code").r.shift(-1)
f["m_next"] = f.date.map(m.shift(-1))
b = pd.read_csv("outputs/stocks/limit_breadth.csv", parse_dates=["date"]).set_index("date")
o = pd.read_parquet(M.F_OPT)
o = o[o.u > 0].merge(f[["code", "date", "lim0", "r", "vol", "beta", "r_next", "m_next"]], on=["code", "date"])
o = o[o.lim0 != 0]
o["breadth"] = np.where(o.lim0 > 0, o.date.map(b.up), o.date.map(b.dn))
o["sig"] = o.vol / np.sqrt(C.DAYS)
rows = []
for side, blk in ((1, "blk_p"), (-1, "blk_m")):
    e = o[o[blk]].copy()                                   # 该侧当天被阻断（涨停要买 / 跌停要卖）
    pos = side * e.sdir * np.sign(e.r) * e.u / e.sig       # 没能调掉的持仓偏差（占名义）
    e["dev"] = pos * e.r_next * 1e4
    e["hedged"] = pos * (e.r_next - e.beta.clip(0, 2) * e.m_next) * 1e4 - np.abs(pos * e.beta.clip(0, 2)) * 0.5   # 期货往返约 0.5bp
    e["side"] = side
    rows.append(e)
e = pd.concat(rows).dropna(subset=["dev", "hedged"])
e["sys"] = np.where(e.breadth > 0.10, "系统性(>10%)", "个股")
def agg(d):
    return pd.Series(dict(n=len(d), dev_mean=d.dev.mean(), dev_sd=d.dev.std(), dev_p5=d.dev.quantile(.05), dev_p1=d.dev.quantile(.01),
                          h_mean=d.hedged.mean(), h_sd=d.hedged.std(), h_p5=d.hedged.quantile(.05), h_p1=d.hedged.quantile(.01)))
print(e.groupby(["structure", "sys", "lim0"]).apply(agg).round(1).to_string())
