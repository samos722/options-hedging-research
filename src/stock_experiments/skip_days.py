"""思路 1："最多能容忍几天不对冲"——按条件分档的容忍天数表。

用规则流水线累加的充分统计量（skip_suffstats.csv）：从每日对冲的状态出发连续 h 天不调（h ∈ 1,2,3,5,7），
  节省 S_h、暴露损益 X_h（long γ 定号）的均值与标准差。
单次"跳过 h 天"在较差一侧的 5% 尾部（正态近似）：tail_h = S_h − |E X_h| − 1.645·sd(X_h)。
容忍天数 = 使 tail_h ≥ −B 的最大 h（B 为单次事件的风险预算，占名义本金）。
逐年各算一遍，报告最差年份（保守）。涨跌停日单列，不进入这张表（另有专门规则）。
"""
import numpy as np
import pandas as pd

from .stock_pipeline import OUT, HS

BUDGETS = (5, 10, 25, 50)
COMBOS = ("gamma_size×vol_level", "zone×vol_level", "move", "limit")


def _moments(g):
    out = {}
    for h in HS:
        n = g[f"n{h}"].sum()
        mS, mX = g[f"sumS{h}"].sum() / n, g[f"sumX{h}"].sum() / n
        sd = np.sqrt(max(g[f"sumX2_{h}"].sum() / n - mX ** 2, 0))
        out[h] = (n, mS * 1e4, mX * 1e4, sd * 1e4)
    return out


def table():
    s = pd.read_csv(OUT / "skip_suffstats.csv")
    s = s[s.combo.isin(COMBOS) & s["sample"].isin(["in", "out"])]
    rows = []
    for (st, combo, b), g in s.groupby(["structure", "combo", "bucket"]):
        pooled = _moments(g)
        yearly = {w: _moments(gw) for w, gw in g.groupby("window")}
        rec = dict(structure=st, combo=combo, bucket=b, n1=int(pooled[1][0]))
        for h in HS:
            n, mS, mX, sd = pooled[h]
            rec[f"S{h}"], rec[f"X{h}"], rec[f"sd{h}"] = mS, mX, sd
            rec[f"tail{h}"] = mS - abs(mX) - 1.645 * sd
        for B in BUDGETS:
            for lab, mom in (("pooled", [pooled]), ("worst_year", list(yearly.values()))):
                days = 0
                for h in HS:
                    ok = all((m[h][1] - abs(m[h][2]) - 1.645 * m[h][3]) >= -B for m in mom if m[h][0] > 200)
                    if not ok:
                        break
                    days = h
                rec[f"days_B{B}_{lab}"] = days
        rows.append(rec)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "skip_days.csv", index=False)
    return t


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    t = table()
    cols = ["structure", "combo", "bucket", "n1", "S1", "sd1", "tail1", "tail3", "tail7"] + \
           [f"days_B{B}_worst_year" for B in BUDGETS]
    print(t[cols].round(1).to_string(index=False))
