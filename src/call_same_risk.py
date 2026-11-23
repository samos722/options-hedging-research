"""卖出 call：同风险下比收益（2026-11-01，读文献后补：Zakamouline 2005、Clewlow–Hodges 1997 都在相同风险下比）。

"不增加风险"事先定为两条同时满足：对冲误差比每日对冲多不超过 2%；最差 5% 合约不变差（d_cvar5 ≥ 0）。
少调仓多赚、风险也变大，只是沿着前沿走；不增加风险还多赚，才算前沿往上移。
只读 call_compare 的结果（summary.csv、window_metrics.csv），不重跑回测。三种设定：711 只 1 月起息（2018 以后 9 个窗口）、7 月起息、另外 249 只。

python -m src.call_same_risk
"""
import numpy as np
import pandas as pd
from scipy import stats

from .call_compare import OUT

ERR_CAP = 0.02
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
CASES = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")]


def main():
    s = pd.read_csv(OUT / "figs" / "summary.csv")
    w = pd.read_csv(OUT / "figs" / "window_metrics.csv", dtype={"window": str})
    rows = []
    for smp, kd in CASES:
        x = s[(s["sample"] == smp) & (s.kind == kd)].set_index("rule")
        h = w[(w["sample"] == smp) & (w.kind == kd)]
        if (smp, kd) == ("711", "1 月起息"):
            h = h[h.window.isin(W18)]
        d = x.loc["每日对冲"]
        for rule, r in x.iterrows():
            if rule == "每日对冲":
                continue
            v = h[h.rule == rule].dpnl.values
            n = len(v)
            q = stats.t.ppf(0.975, n - 1)
            se = v.std(ddof=1) / np.sqrt(n)
            err_pct = r.err_ann / d.err_ann - 1
            rows.append(dict(sample=smp, kind=kd, family=r.family, rule=rule, dpnl=r.dpnl, lo=v.mean() - q * se, hi=v.mean() + q * se,
                             win_pos=int((v > 0).sum()), n_win=n, saved=r.saved, market=r.market, idio=r.idio,
                             err_ann=r.err_ann, err_pct=err_pct, d_cvar5=r.d_cvar5, d_cvar1=r.d_cvar1,
                             no_extra_risk=bool(err_pct <= ERR_CAP and r.d_cvar5 >= 0)))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "checks" / "same_risk.csv", index=False, encoding="utf-8-sig")
    # 每一类里"不增加风险"的成员中多赚最多的那条
    best = (t[t.no_extra_risk & ~t.family.isin(["安慰剂"])].sort_values("dpnl", ascending=False)
            .groupby(["sample", "kind", "family"], sort=False).head(1))
    best.to_csv(OUT / "checks" / "same_risk_best.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(t[["sample", "kind", "rule", "dpnl", "lo", "hi", "win_pos", "n_win", "err_pct", "d_cvar5", "no_extra_risk"]].round(3).to_string(index=False))
    print(best[["sample", "kind", "family", "rule", "dpnl", "lo", "hi", "win_pos", "n_win", "saved", "market", "idio", "err_pct", "d_cvar5"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
