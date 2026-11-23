"""宏观资金面条件：北向资金当日净买入（2024 年 8 月起港交所不再披露每日成交，数据到 2024-08）。
问题：北向大幅净流出 / 流入的日子，个股次日是否延续或反转（决定该推迟哪一方向的调仓）？
用个股-日数据（skip_ml），对未涨跌停的个股，按北向净买入的历史分位分档，看次日沿今日方向的延续（σ）与市场方向的延续。"""
import numpy as np
import pandas as pd

from .config import DATA_DIR
from . import skip_ml as M
from .stock_pipeline import OUT


def run():
    nb = pd.read_csv(DATA_DIR / "northbound_flow.csv")
    nb = nb.rename(columns={"日期": "date", "当日成交净买额": "net"})[["date", "net"]]
    nb["date"] = pd.to_datetime(nb.date)
    nb = nb.dropna()
    # 用过去 250 天的标准差标准化（事前可得）
    nb["nz"] = nb.net / nb.net.rolling(250, min_periods=60).std().shift(1)
    f = pd.read_parquet(M.F_STOCK, columns=["code", "date", "z0", "lim0", "c1", "mz0"])
    f = f.merge(nb[["date", "nz"]], on="date").dropna(subset=["nz", "c1"])
    f = f[f.lim0 == 0]
    f["next"] = f.c1 * np.sign(f.z0)                 # 个股明日收益（σ）
    f["nb_b"] = pd.cut(f.nz, [-99, -2, -1, 1, 2, 99], labels=["大幅流出<−2σ", "流出", "常态", "流入", "大幅流入>2σ"])
    f["year"] = f.date.dt.year
    t = f.groupby("nb_b").agg(days=("date", "nunique"), next_mean=("next", "mean"),
                              cont=("c1", "mean")).reset_index()
    y = f[f.nz.abs() > 2].assign(sgn=np.sign(f.nz)).groupby(["sgn", "year"]).next.mean().unstack("year")
    t.to_csv(OUT / "northbound.csv", index=False)
    y.to_csv(OUT / "northbound_yearly.csv")
    return t, y


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    t, y = run()
    print(t.round(3).to_string(index=False))
    print(y.round(3).to_string())
