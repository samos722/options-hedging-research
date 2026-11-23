"""全市场大涨大跌次日个股是否反转（README 第 6 点）。运行：PYTHONPATH=. python src/market_reversal.py"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from src import config as C
from src import skip_ml as M
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
f = pd.read_parquet(M.F_STOCK, columns=["code", "date", "vol", "z0", "lim0", "mz0", "c1", "gem"])
f["r"] = np.expm1(f.z0 * f.vol / np.sqrt(C.DAYS))
# 等权全市场（标的清单）当日收益，以及其 20 日波动标准化
ew = f.groupby("date").r.mean()
ew_z = ew / ew.rolling(60, min_periods=20).std().shift(1)
f = f.merge(ew_z.rename("ewz"), left_on="date", right_index=True)
f = f[f.lim0 == 0]
f["mb"] = pd.cut(f.ewz, [-99, -3, -2, -1, 1, 2, 3, 99], labels=["<-3σ", "-3~-2σ", "-2~-1σ", "±1σ", "1~2σ", "2~3σ", ">3σ"])
# 明日个股收益（标准化，沿市场今日方向为正 = 市场延续）
f["mc"] = np.sign(f.ewz) * f.c1 * np.sign(f.z0)   # c1 = sign(r)·r_{t+1}/σ  → 还原 r_{t+1}/σ 后乘市场方向
f["next_std"] = f.c1 * np.sign(f.z0)             # r_{t+1}/σ_t
f["mkt_dir_next"] = np.sign(f.ewz) * f.next_std
print("个股明日收益（σ 单位），沿今日市场方向为正：")
g = f.groupby("mb")
print(pd.DataFrame({"n_days": g.date.nunique(), "mean": g.mkt_dir_next.mean(), "share_rev": g.mkt_dir_next.apply(lambda s: (s < 0).mean())}).round(3))
f["year"] = f.date.dt.year
x = f[f.ewz.abs() > 2].groupby(["year", np.sign(f.ewz)]).agg(days=("date", "nunique"), mean=("mkt_dir_next", "mean"))
print(x.round(3).unstack())
# 日期层面：等权市场明日收益 vs 今日
m = pd.DataFrame({"ewz": ew_z, "next": ew.shift(-1) / ew.rolling(60, min_periods=20).std().shift(1)}).dropna()
m["b"] = pd.cut(m.ewz, [-99, -3, -2, 2, 3, 99])
print(m.groupby("b").agg(n=("next", "size"), next_mean=("next", "mean"), rev=("next", lambda s: (np.sign(s) != np.sign(m.loc[s.index, "ewz"])).mean())).round(3))
