"""雪球专项第 43 步：整本账看"少调"的代价（诊断，2026-11-03，见 docs/第三阶段_研究日志.md）。

python -m src.p3_spa build_w _s42w src.p3_step42 && python -m src.p3_step43
"""
import numpy as np
import pandas as pd

from .p3 import OUTD
from .p3_step41 import BASE


def main(tag="_s42w", out="step43"):
    d = pd.read_parquet(OUTD / f"spa_daily_snowball{tag}.parquet")      # 每列 = 规则 − 每日对冲（bp / 天，711 只截面平均）
    cols = [c for c in d.columns if c != "每日对冲"]
    rows, yr = [], {}
    for c in cols:
        x = d[c]                                    # 相对每日对冲
        y = d[c] - d[BASE]                          # 相对 R
        cum = y.cumsum()
        ys = y.groupby(y.index.year).sum()
        yr[c] = ys
        rows.append(dict(rule=c, ann_vs_R=y.mean() * 245, worst_year=ys.min(), worst_year_at=int(ys.idxmin()), neg_years=int((ys < 0).sum()),
                         worst20=y.rolling(20).sum().min(), worst60=y.rolling(60).sum().min(), maxdd=(cum - cum.cummax()).min(),
                         vol_vs_R=y.std() * np.sqrt(245), vol_vs_daily=x.std() * np.sqrt(245), ann_vs_daily=x.mean() * 245))
    t = pd.DataFrame(rows).set_index("rule")
    y = pd.DataFrame(yr).T.round(1)
    t.to_csv(OUTD / f"{out}_book.csv", encoding="utf-8-sig")
    y.to_csv(OUTD / f"{out}_book_years.csv", encoding="utf-8-sig")
    short = lambda s: s.replace(" + 强收 + 涨跌停推迟 + 炸板", "").replace("（+ 当天信息，均值 + 尾部）", "")
    pd.set_option("display.width", 250)
    print("整本账（711 只 1 月起息，主口径，2016-01 起；bp）")
    print(t.rename(index=short).round(1).to_string())
    print("逐年相对 R"); print(y.rename(index=short).to_string())


if __name__ == "__main__":
    main()
