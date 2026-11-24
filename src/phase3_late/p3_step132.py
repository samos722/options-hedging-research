"""第 132 步：同一套 Imaki 代码（第 126、127 步的局部波动配置），只改两样：
A 组：前馈、不交易带 a = 5，输入加"已敲入"；B 组：前馈 a = 3、10，不加"已敲入"。各 2 个种子。

S122_MODEL=lv python -m src.p3_step132 train KIND KI SEED A   # KIND = ntb / ffn；KI = 0 / 1
S122_MODEL=lv python -m src.p3_step132 eval
"""
import sys

import numpy as np
import pandas as pd

from .p3 import OUTD
from . import p3_step122 as M
from . import p3_step125 as S125
from . import p3_step127 as S127

assert M.MODEL == "lv", "第 132 步要 S122_MODEL=lv"
OUT = OUTD / "step132"
GROUPS = S127.GROUPS


def _rel(T, rule):
    """一个网络相对每日局部波动 delta 的差（五组），返回 dict。"""
    r = T[T.set != "模拟"].assign(sample=lambda d: d["sample"].astype(str))
    key = lambda d: d.set_index(["sample", "kind"]).loc[GROUPS]
    B, x = key(r[r.rule == M.BASE]), key(r[r.rule == rule])
    return dict(mean=(x["mean"] - B["mean"]).values, tail=(x.cvar5 - B.cvar5).values, sd=(x.sd - B.sd).values, cost=x.cost.values)


def judge_ki(T):
    """判定 2：加"已敲入"的网络 vs 同类不加的 6 个种子平均（a = 5）。"""
    fmt = lambda v: " ".join(f"{x:+.0f}" for x in v)
    rows = []
    for kind in ("ffn", "ntb"):
        ref = [r for r in T.rule.unique() if r.startswith(f"{kind}_ki0") and "_a5_" in r]
        R = {k: np.mean([_rel(T, r)[k] for r in ref], 0) for k in ("mean", "tail", "sd")}
        for rule in sorted(r for r in T.rule.unique() if r.startswith(f"{kind}_ki1")):
            x = _rel(T, rule)
            rows.append(dict(rule=rule, ref=f"{kind} ki0 a5 平均（{len(ref)} 个）", d_sd=fmt(x["sd"] - R["sd"]), d_tail=fmt(x["tail"] - R["tail"]),
                             d_mean=fmt(x["mean"] - R["mean"]), useful=bool(((x["sd"] - R["sd"]) < 0).all() and ((x["tail"] - R["tail"]) >= -5).all())))
    return pd.DataFrame(rows)


def a_table(T):
    """判定 3：前馈不加"已敲入"，a = 1、3、5、10，相对每日的差（各 a 的种子平均）。"""
    fmt = lambda v: " ".join(f"{x:+.0f}" for x in v)
    rows = []
    for a in (1.0, 3.0, 5.0, 10.0):
        rules = [r for r in T.rule.unique() if r.startswith("ffn_ki0") and (f"_a{a:g}_" in r if a != 1 else "_a" not in r)]
        if not rules:
            continue
        X = [_rel(T, r) for r in rules]
        rows.append(dict(a=a, n=len(rules), **{k: fmt(np.mean([x[k] for x in X], 0)) for k in ("mean", "tail", "sd")},
                         cost=" ".join(f"{v:.0f}" for v in np.mean([x["cost"] for x in X], 0))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        M.OUT = M.OUT123 = OUT
        M.train(sys.argv[2], bool(int(sys.argv[3])), 1000, int(sys.argv[4]), float(sys.argv[5]))
    else:
        models = {k + "（第126步）": v for k, v in M._models(M.OUTD / "step126", "ffn_ki0_s[01]_e1000.pt").items()}
        models.update({k + "（第126步）": v for k, v in M._models(M.OUTD / "step126", "*_ki0_s[01]_a5_e1000.pt").items()})
        models.update(M._models(M.OUTD / "step127", "*_e1000.pt"))
        models.update(M._models(OUT, "*_e1000.pt"))
        rows = M.eval_sim(models) + M.eval_real(models)
        T = pd.DataFrame(rows)
        T.to_csv(OUT / "step132_summary.csv", index=False, encoding="utf-8-sig")
        K = S127.compare(T)
        K.to_csv(OUT / "step132_compare.csv", index=False, encoding="utf-8-sig")
        J = judge_ki(T)
        J.to_csv(OUT / "step132_ki.csv", index=False, encoding="utf-8-sig")
        Aa = a_table(T)
        Aa.to_csv(OUT / "step132_a.csv", index=False, encoding="utf-8-sig")
        S125.updown().to_csv(OUT / "step132_updown.csv", index=False, encoding="utf-8-sig")
        new = {k: v for k, v in models.items() if "第12" not in k and k[:3] in ("ffn", "ntb") and (k.split("_")[1] == "ki1" or "_a3_" in k or "_a10_" in k)}
        S125.where_dev(new).to_csv(OUT / "step132_where.csv", index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 300)
        pd.set_option("display.max_rows", 500)
        pd.set_option("display.max_colwidth", 60)
        print(T[T.set == "模拟"].round(2).to_string(index=False))
        print(K.to_string(index=False))
        print(J.to_string(index=False))
        print(Aa.to_string(index=False))
