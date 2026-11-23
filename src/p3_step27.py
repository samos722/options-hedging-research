"""call 专项第 27 步：deep hedging 第二版在引擎里评价（2026-11-02，事先定）。
窗口起息在 2023 年以前用 A 折的模型，2023 年以后用 B 折（各自的样本外）；检验窗口 = 起息在 2021 年以后。跟现任配对比；24a、26 作参照。

python -m src.p3 run src.p3_step27 step27 && python -m src.p3_step27 sum
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import Rule
from .final_rules import RULES
from .p3 import OUTD, INCUMBENT, cvar
from .p3_dl2 import features, dl2_features, heads_np  # noqa: F401
from .p3_step24 import wave, trend
from .p3_step26 import both

_W = None
TEST = {("711", "1 月起息"): ["2021", "2022", "2023", "2024", "2025", "last1y"], ("711", "7 月起息"): ["2021-07", "2022-07", "2023-07", "2024-07"],
        ("另外249", "1 月起息"): ["2021", "2022", "2023", "2024", "2025", "last1y"]}


def _fold(p):
    y = p.index[0].year
    return "A" if y < 2023 else "B"


def mk(model):
    def prep(p, F):
        global _W
        if _W is None:
            _W = dict(np.load(OUTD / "dl2_weights.npz"))
        X = dl2_features(p, F)
        tilt, l, u = heads_np(X, p.S.values, _fold(p), model, _W)
        if model == "M1":
            p["dl_tilt"] = tilt
        else:
            p["dl_c"] = tilt + 0.5 * (u - l)
            p["dl_h"] = 0.5 * (u + l)
    return prep


def specs():
    inc = RULES["call"][2]
    tilted = replace(inc, name="inc_tilt", tilt_col="tilt_x")
    return [("现任 + 涨跌停潮不追", "call", inc, wave("wave_all")),
            ("现任 + 涨跌停潮不追 + 上涨趋势提前对冲", "call", tilted, both),
            ("deep hedging M1（目标偏移）", "call", replace(inc, name="dl_m1", tilt_col="dl_tilt"), mk("M1")),
            ("deep hedging M2（偏移 + 不对称带）", "call", Rule("dl_m2", kind="ww", gamma_ra=1.0, tilt_col="dl_c", hw_col="dl_h", state_col="dir",
                                                          state_mode="freeze", risk_limit=0.05), mk("M2"))]


def summ(tag="step27"):
    d = pd.read_parquet(OUTD / f"{tag}_contracts.parquet")
    d = d[d.structure == "call"]
    base = d[d.rule == INCUMBENT["call"]][["sample", "kind", "code", "window", "scenario", "pnl", "err"]].rename(columns={"pnl": "pnl_b", "err": "err_b"})
    d = d.merge(base, on=["sample", "kind", "code", "window", "scenario"])
    rows = []
    for (smp, kd), wins in TEST.items():
        for (sc, rule), h in d[(d["sample"] == smp) & (d.kind == kd) & d.window.isin(wins)].groupby(["scenario", "rule"]):
            if rule in (INCUMBENT["call"], "每日对冲"):
                continue
            wm = h.groupby("window").apply(lambda g: pd.Series(dict(vs=(g.pnl - g.pnl_b).mean(), dc=cvar(g.pnl) - cvar(g.pnl_b),
                                                                     err=g.err.mean() / g.err_b.mean() - 1, cost=g.cost.mean())))
            n = len(wm)
            q = stats.t.ppf(0.975, n - 1)
            rows.append(dict(sample=smp, kind=kd, scenario=sc, rule=rule, n_win=n, vs_inc=wm.vs.mean(), lo=wm.vs.mean() - q * wm.vs.std(ddof=1) / np.sqrt(n),
                             win_pos=int((wm.vs > 1e-9).sum()), d_cvar5=wm.dc.mean(), err=wm.err.mean(), cost=wm.cost.mean()))
    s = pd.DataFrame(rows)
    ok = []
    for (sc, rule), h in s.groupby(["scenario", "rule"]):
        m = h[(h["sample"] == "711") & (h.kind == "1 月起息")].iloc[0]
        ok.append(dict(scenario=sc, rule=rule, better=bool((h.vs_inc > 0).all() and m.lo > 0 and m.win_pos >= 5 and (h.d_cvar5 >= -5).all() and (h.err <= 0.02).all())))
    s = s.merge(pd.DataFrame(ok), on=["scenario", "rule"])
    s.to_csv(OUTD / f"{tag}_summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    s["c"] = s.vs_inc.map("{:+.1f}".format) + "(" + s.d_cvar5.map("{:+.0f}".format) + ";" + s.win_pos.astype(str) + "/" + s.n_win.astype(str) + ";err" + (s.err * 100).map("{:+.1f}%".format) + ")"
    s["case"] = s["sample"] + "·" + s.kind
    for sc, y in s.groupby("scenario"):
        t = y.pivot(index="rule", columns="case", values="c")
        t["lo_711"] = y[(y["sample"] == "711") & (y.kind == "1 月起息")].set_index("rule").lo.round(1)
        t["better"] = y.drop_duplicates("rule").set_index("rule").better
        print("==", sc, "（检验窗口：起息 2021 以后）")
        print(t.to_string())


if __name__ == "__main__":
    summ(sys.argv[2] if len(sys.argv) > 2 else "step27")
