"""行情数据第二轮修正（2026-11-05，用户："好，修数据重算"；检查见 src/data_audit.py、outputs/data_audit/结论.md）。

只改 data/stocks/（回测用的收盘价、成交额、换手率），旧版本在 git 里。三处：
  1. 东财兜底的 12 只股票，收盘价换成新浪后复权（data/stocks_ohlc/）。东财的"后复权"是送转按比例、现金分红按加减，
     平常日子的涨跌幅被压缩或放大 1%–4%；第一轮（src/price_fix.py）按单日收益差 > 50bp 找，这 12 只最大差 26–47bp 没被找出来。
     成交额、换手率是原始值，保留。名单追加到 data/price_fix_list.csv（round = 2）。
  2. 删掉 2026-10-30 那一行：只有东财来源的 143 只有，是盘中拉的数（其余 820 只、指数都到 10-29）。
  3. 删掉新浪不复权里成交量为 0、开高低收照抄前一天的行（停牌日；002015 2019-03-19、002500 2020-06-17）。

python -m src.data_fix          # 可重复运行：已修过的不会再变
"""
import numpy as np
import pandas as pd

from .config import DATA_DIR
from .fetch_stocks import STOCK_DIR, OHLC_DIR

RAW_DIR = DATA_DIR / "stocks_raw"
FIX_LIST = DATA_DIR / "price_fix_list.csv"
DATA_END = pd.Timestamp("2026-10-29")


def find_mismatch(tol_bp=1.0):
    """回测收盘价与新浪后复权逐日收益差（扣掉两边四舍五入到分的误差后）还超过 tol_bp 的股票。"""
    rows = []
    for f in sorted(STOCK_DIR.glob("*.csv")):
        a = pd.read_csv(f, parse_dates=["date"]).set_index("date").close
        b = pd.read_csv(OHLC_DIR / f.name, parse_dates=["date"]).set_index("date").close
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
        j = j[(j.a > 0) & (j.b > 0) & (j.index <= DATA_END)]
        ra, rb = j.a.pct_change(), j.b.pct_change()
        rnd = 2 * (0.0051 / j.a + 0.0051 / j.a.shift(1) + 0.0051 / j.b + 0.0051 / j.b.shift(1))
        bad = ((ra - rb).abs() - rnd) > tol_bp * 1e-4
        if bad.any():
            m = rb.abs() > 0.02
            rows.append(dict(code=f.stem, n_days_diff=int(bad.sum()), ratio_med=float((ra[m] / rb[m]).median()),
                             vol_old=float(np.log(j.a).diff().std() * np.sqrt(252)),
                             vol_new=float(np.log(j.b).diff().std() * np.sqrt(252))))
    return pd.DataFrame(rows, columns=["code", "n_days_diff", "ratio_med", "vol_old", "vol_new"])


def main():
    # 1. 收盘价换成新浪后复权
    bad = find_mismatch()
    for code in bad.code:
        old = pd.read_csv(STOCK_DIR / f"{code}.csv", parse_dates=["date"], float_precision="round_trip")
        new = pd.read_csv(OHLC_DIR / f"{code}.csv", parse_dates=["date"])[["date", "close"]]
        m = old.drop(columns="close").merge(new, on="date", how="inner")
        assert len(m) == len(old), f"{code}: 新浪后复权缺日期"
        m[["date", "close", "amount", "turnover"]].assign(date=m.date.dt.strftime("%Y-%m-%d")).to_csv(
            STOCK_DIR / f"{code}.csv", index=False)
    if len(bad):
        fl = pd.read_csv(FIX_LIST, dtype={"code": str})
        if "round" not in fl:
            fl["round"] = 1
        fl = pd.concat([fl[~fl.code.isin(bad.code)], bad.assign(round=2)], ignore_index=True)
        fl.to_csv(FIX_LIST, index=False)
    print("收盘价换成新浪后复权:", len(bad), bad.code.tolist())

    # 2、3. 删 10-30 和停牌的照抄行
    n_end = n_zero = 0
    for f in sorted(STOCK_DIR.glob("*.csv")):
        d = pd.read_csv(f, dtype={"date": str}, float_precision="round_trip")      # 原样写回，不改小数位
        dt = pd.to_datetime(d.date)
        raw = pd.read_csv(RAW_DIR / f.name, parse_dates=["date"]).set_index("date")
        same = (raw[["open", "high", "low", "close"]] == raw[["open", "high", "low", "close"]].shift(1)).all(axis=1)
        fake = raw.index[(raw.volume == 0) & same]
        drop = (dt > DATA_END) | dt.isin(fake)
        if drop.any():
            n_end += int((dt > DATA_END).sum())
            n_zero += int(dt.isin(fake).sum())
            d[~drop.values].to_csv(f, index=False)
    print(f"删掉 {DATA_END:%Y-%m-%d} 以后的行: {n_end}；删掉停牌照抄行: {n_zero}")


if __name__ == "__main__":
    main()
