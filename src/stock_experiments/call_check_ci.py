"""检验 5：卖出 call 各规则"比每日对冲多赚"的置信区间（711 只，1 月起息）。

同一年里的合约高度相关（同一段行情），不能把 6399 份合约当成独立样本。两种做法：
  a. 窗口层面：每个窗口（一年）的平均多赚当作一个观测，2018 以后 9 个窗口，t 分布 95% 区间；
     近 1 年与 2025 年重叠两个月，另给去掉近 1 年的 8 个窗口版本。
  b. 整本账逐日层面：每天所有合约"规则 − 每日对冲"的平均（book_daily），2018–2025 年（不含近 1 年），
     分块 bootstrap（块长 20 / 60 个交易日，抽 1 万次），换算成每年。
只用 call_compare 已经算好的结果，不重跑回测。

python -m src.call_check_ci
"""
import numpy as np
import pandas as pd
from scipy import stats

from .call_compare import OUT

OUTD = OUT / "checks"
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
W8 = [str(y) for y in range(2018, 2026)]
SHOW = ["最终规则", "第一版：WW γ30 + 上限 5%", "固定带宽 2%", "WW γ1000", "WW γ30", "固定带宽 20%", "每 2 天", "安慰剂：强收日随机挪动"]


def t_ci(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    q = stats.t.ppf(0.975, len(x) - 1)
    return m, se, m - q * se, m + q * se, m / se


def block_boot(x, block, n_rep=10000, seed=7):
    rng = np.random.default_rng(seed)
    n = len(x)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_rep, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_rep, -1)[:, :n]
    return x[idx].mean(axis=1)


if __name__ == "__main__":
    wm = pd.read_csv(OUT / "figs" / "window_metrics.csv", dtype={"window": str, "sample": str})
    wm = wm[(wm["sample"] == "711") & (wm.kind == "1 月起息")]
    rows = []
    for rule in wm.rule.unique():
        h = wm[wm.rule == rule].set_index("window").dpnl
        for lab, ws in (("9 个窗口", W18), ("8 个窗口（去掉近 1 年）", W8)):
            m, se, lo, hi, t = t_ci(h.reindex(ws).values)
            rows.append(dict(rule=rule, scope=lab, mean=m, se=se, lo=lo, hi=hi, t=t))
    a = pd.DataFrame(rows)
    a.to_csv(OUTD / "ci_windows.csv", index=False)
    bk = pd.read_csv(OUT / "book_daily.csv", dtype={"window": str, "sample": str})
    bk = bk[(bk["sample"] == "711") & (bk.kind == "1 月起息") & bk.window.isin(W8)].sort_values("date")
    days_per_year = bk.groupby("window").size().mean()
    rows = []
    for rule in SHOW:
        x = (bk[rule] - bk["每日对冲"]).values
        for block in (20, 60):
            bs = block_boot(x, block) * days_per_year
            rows.append(dict(rule=rule, block=block, mean=x.mean() * days_per_year, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             p_le0=float((bs <= 0).mean())))
    b = pd.DataFrame(rows)
    b.to_csv(OUTD / "ci_book_bootstrap.csv", index=False)
    pd.set_option("display.width", 220)
    print(a[a.rule.isin(SHOW)].round(2).to_string())
    print("每年交易日", round(days_per_year, 1))
    print(b.round(2).to_string())
