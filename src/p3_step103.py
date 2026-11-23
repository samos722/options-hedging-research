"""第 103 步：call 报告的数据按"7 天上限 + 昨日收盘版信号"重跑，BS delta / 局部波动 delta 两版（见 docs/第三阶段_研究日志.md）。

输出到 outputs/report_call_v2/{bs,lv}/，不覆盖 outputs/report_call/。
python -m src.p3_step103 part bs 0 711 [进程数]   # 再跑 711 1674；lv 同样
python -m src.p3_step103 merge bs
python -m src.p3_step103 sum
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from . import config as C
from . import report_call as RC
from .p3_timing import transform

ROOT = C.OUT_DIR / "report_call_v2"
_FEAT = RC._features
_SPECS0 = list(RC.SPECS)
_PATH0 = RC._path
_ZAK0 = RC.zak_cols
_LV = {}


def _features(code, close, amount):
    return transform(_FEAT(code, close, amount), code, close, amount, "lag1")


def _path_lv(code, close, vol, widx, Fw):
    p = _PATH0(code, close, vol, widx, Fw)
    tab = _LV["t"]
    x, d, sig, s0 = p.x.values, p.d.values, p.vol.values, p.s0.values
    p["q_bs"] = p.q_target.values.copy()
    p["q_target"] = np.array([float(np.clip(tab.lookup("delta", sig[t], int(min(d[t], 251)), x[t]), -C.DELTA_CAP, C.DELTA_CAP)) / s0[t]
                              for t in range(len(p))])
    return p


def _zak_lv(p, lam, *a, **k):
    q = p.q_target.values.copy()
    p["q_target"] = p["q_bs"].values
    _ZAK0(p, lam, *a, **k)                 # 中心偏移按 BS 目标算
    p["q_target"] = q


def _setup(var):
    RC.OUT = ROOT / var
    RC._features = _features
    RC.SPECS = [(n, f, r if r.kind == "every_k" else replace(r, name=r.name + "_m7", max_days=7), p, k) for n, f, r, p, k in _SPECS0]
    RC.SCEN_KEY = RC.SCEN_ALL
    if var == "lv":
        from .pricing import GreekTable
        _LV["t"] = GreekTable.load("call_lv")
        RC._path = _path_lv
        RC.zak_cols = _zak_lv


def _init_bs():
    _setup("bs")
    RC.F3._initw()


def _init_lv():
    _setup("lv")
    RC.F3._initw()


def part(var, i0, i1, procs=6):
    _setup(var)
    RC._init = _init_bs if var == "bs" else _init_lv
    RC.run_part(i0, i1, procs)


def merge(var):
    _setup(var)
    RC.merge()


def _cvar(x, a=0.05):
    x = np.sort(np.asarray(x))
    return float(x[: max(1, int(round(a * len(x))))].mean())


KEY = ["每日对冲", "Zakamouline γ1000 + 上限 5%", "现任：每日 + 强收不追", "Zakamouline γ1000 + 上限 5% + 强收不追",
       "推荐：Zakamouline γ1000 + 强收 + VWAP + 炸板不追"]


def summ():
    vers = {"原报告": C.OUT_DIR / "report_call" / "contracts.parquet", "BS + 7 天 + 昨日收盘版": ROOT / "bs" / "contracts.parquet",
            "局部波动 + 7 天 + 昨日收盘版": ROOT / "lv" / "contracts.parquet"}
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 300)
    rows, pairs = [], []
    for tag, f in vers.items():
        d = pd.read_parquet(f)
        d = d[d.scenario.isin(["主口径", "只算手续费"]) & d.rule.isin(KEY)]
        for (smp, knd, sc, r), g in d.groupby(["sample", "kind", "scenario", "rule"]):
            bw = g.groupby("window").dpnl.mean()
            se = bw.std(ddof=1) / np.sqrt(len(bw)) if len(bw) > 1 else np.nan
            rows.append(dict(版本=tag, sample=smp, kind=knd, scenario=sc, rule=r, n=len(g), mean=g.pnl.mean(), sd=g.pnl.std(), cvar5=_cvar(g.pnl),
                             cost=g.cost.mean(), err=g.err.mean(), vs_daily=g.dpnl.mean(), lo=bw.mean() - 2 * se, pos=f"{int((bw > 0).sum())}/{len(bw)}"))
    T = pd.DataFrame(rows)
    T.to_csv(ROOT / "step103_key.csv", index=False, encoding="utf-8-sig")
    print(T[T.scenario == "主口径"].round(2).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "part":
        part(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else 6)
    elif cmd == "merge":
        merge(sys.argv[2])
    else:
        summ()
