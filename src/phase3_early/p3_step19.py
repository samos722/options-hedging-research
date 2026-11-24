"""第三阶段第 19 步：在回测引擎里评价学出来的对冲条带（NTB，5 个种子平均），跟 call 推荐规则在检验窗口上比（2026-11-02，事先定）。
检验窗口：起息在 2021 年以后——711 只 1 月起息 2021–2025 + 近 1 年、711 只 7 月起息 2021-07 至 2024-07、另外 249 只 1 月起息 2021 以后。
另报训练期（2016–2019）和验证期（2020），看样本内外的差距。

python -m src.p3 run src.p3_step19 step19 && python -m src.p3_step19 sum
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import Rule
from .p3 import OUTD, REC, cvar
from .p3_base import zak
from .p3_dl import features, dl_features, band_np  # noqa: F401  （features 供框架调用）
from .p3_step14 import call_vw_zb_elig, specs as s14

_W = None
TEST = {("711", "1 月起息"): ["2021", "2022", "2023", "2024", "2025", "last1y"], ("711", "7 月起息"): ["2021-07", "2022-07", "2023-07", "2024-07"],
        ("另外249", "1 月起息"): ["2021", "2022", "2023", "2024", "2025", "last1y"]}
NTB_NAME = "深度学习条带（NTB，5 个种子平均）"
ZAK0 = "Zakamouline γ1000 + 上限 5%（网络的起点，不加信号）"


def prep_ntb(p, F):
    global _W
    if _W is None:
        _W = dict(np.load(OUTD / "dl_ntb.npz"))
    call_vw_zb_elig(p, F)
    X = dl_features(p, F)
    c, h = band_np(X, p["zc1000"].values, p["zh1000"].values, p.q_target.values, _W)
    p["ntb_c"], p["ntb_h"] = c, h


def specs():
    rec = [x for x in s14() if x[0] == REC["call"]]
    return rec + [(ZAK0, "call", zak(1000, risk_limit=0.05), None),
                  (NTB_NAME, "call", Rule("ntb", kind="ww", gamma_ra=1000, tilt_col="ntb_c", hw_col="ntb_h", risk_limit=0.05), prep_ntb)]


def summ():
    d = pd.read_parquet(OUTD / "step19_contracts.parquet")
    d = d[d.structure == "call"]
    base = d[d.rule == REC["call"]][["sample", "kind", "code", "window", "scenario", "pnl", "err"]].rename(columns={"pnl": "pnl_rec", "err": "err_rec"})
    d = d.merge(base, on=["sample", "kind", "code", "window", "scenario"])
    rows = []
    periods = {"检验（2021 以后）": TEST, "训练（2016–2019）": {("711", "1 月起息"): ["2016", "2017", "2018", "2019"]},
               "验证（2020）": {("711", "1 月起息"): ["2020"]}}
    for per, cases in periods.items():
        for (smp, kd), wins in cases.items():
            for (sc, rule), h in d[(d["sample"] == smp) & (d.kind == kd) & d.window.isin(wins)].groupby(["scenario", "rule"]):
                wm = h.groupby("window").apply(lambda g: pd.Series(dict(vs=(g.pnl - g.pnl_rec).mean(), dc=cvar(g.pnl) - cvar(g.pnl_rec),
                                                                         err=g.err.mean() / g.err_rec.mean() - 1, cost=g.cost.mean())))
                n = len(wm)
                q = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
                se = wm.vs.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                rows.append(dict(period=per, sample=smp, kind=kd, scenario=sc, rule=rule, n_win=n, vs_rec=wm.vs.mean(), lo=wm.vs.mean() - q * se,
                                 win_pos=int((wm.vs > 1e-9).sum()), d_cvar5=wm.dc.mean(), err=wm.err.mean(), cost=wm.cost.mean(), pnl=h.pnl.mean()))
    s = pd.DataFrame(rows)
    t = s[s.period == "检验（2021 以后）"]
    ok = []
    for (sc, rule), h in t.groupby(["scenario", "rule"]):
        m = h[(h["sample"] == "711") & (h.kind == "1 月起息")].iloc[0]
        ok.append(dict(scenario=sc, rule=rule, c1=bool((h.vs_rec > 0).all()), c2=bool(m.lo > 0 and m.win_pos >= 5),
                       c3=bool((h.d_cvar5 >= -5).all() and (h.err <= 0.02).all())))
    ok = pd.DataFrame(ok)
    ok["better"] = ok.c1 & ok.c2 & ok.c3
    s = s.merge(ok, on=["scenario", "rule"], how="left")
    s.to_csv(OUTD / "step19_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    x = s[s.rule != REC["call"]]
    print(x[["period", "sample", "kind", "scenario", "rule", "n_win", "vs_rec", "lo", "win_pos", "d_cvar5", "err", "cost", "pnl", "better"]].round(3).to_string(index=False))


if __name__ == "__main__":
    {"sum": summ}[sys.argv[1]]()
