"""历史 ST 期（5% 涨跌停）的推断：名称变更历史没有日期，只能从价格行为推断。

主板股票某日处于"5% 涨跌停制度"，当且仅当前后各 40 个交易日内没有超过 5.3% 的单日变动，
且至少两次停在 5% 附近（4.85% ~ 5.15%）。结果用于给"未识别 ST 涨跌停"的影响定量（README 局限）。
"""
import numpy as np
import pandas as pd

from .fetch_stocks import STOCK_DIR
from .stock_pipeline import OUT


def infer():
    rows, total = [], 0
    for f in sorted(STOCK_DIR.glob("*.csv")):
        code = f.stem
        if code.startswith(("300", "301", "302")):
            continue
        c = pd.read_csv(f, parse_dates=["date"]).set_index("date").close
        r = c.pct_change().dropna()
        r = r[r.index >= "2017-10-01"]
        big = (r.abs() > 0.053).astype(int)
        near = ((r.abs() >= 0.0485) & (r.abs() <= 0.0515)).astype(int)
        nb = big.rolling(81, center=True, min_periods=40).sum()
        nn = near.rolling(81, center=True, min_periods=40).sum()
        st = (nb == 0) & (nn >= 2)
        total += len(r)
        if st.any():
            rows.append(dict(code=code, st_days=int(st.sum()), lim5_days=int((st & (r.abs() >= 0.0485)).sum()),
                             first=st[st].index[0].date(), last=st[st].index[-1].date()))
    x = pd.DataFrame(rows)
    x.to_csv(OUT / "st_regime_inferred.csv", index=False)
    return x, total


if __name__ == "__main__":
    x, total = infer()
    print("stocks", len(x), "ST days", x.st_days.sum(), "share", round(x.st_days.sum() / total, 4),
          "5% limit days", x.lim5_days.sum())
