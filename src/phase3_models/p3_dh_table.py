"""汇总（不跑新东西）：局部波动下 Imaki 代码的各个配置（第 126、127、132、133 步…），每份合约相对每日局部波动 delta、48c 的差，按配置把种子平均。

S122_MODEL=lv python -m src.p3_dh_table
读各步的 *_summary.csv（真实路径五组的原始数），配置 = 网络 + 是否加"已敲入" + 损失（a 或 CVaR 的 p），去掉种子。
第 135 步以后：前馈一律用按 2 倍 cap 截断后的结果（第 135 步重新检验的、第 136、137 步训练时就截断的，后者配置名加 _训练时截断），不交易带不受截断影响，用原来的。
第 139 步（方差、QuadraticCVaR，训练时截断）：前馈、不交易带都从 TRAINED_CAPPED 读，配置名加 _训练时截断。
"""
import re

import numpy as np
import pandas as pd

from .p3 import OUTD
from . import p3_step122 as M

GROUPS = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"), ("711", "其余月份"), ("711", "2016–2017")]
STEPS = ["step126", "step127", "step132", "step133"]                       # 不交易带
CAPPED = ["step135/step135", "step135/step135_133", "step136/step136", "step137/step137"]   # 前馈（截断后）
TRAINED_CAPPED = ["step139/step139", "step142/step142"]                                                        # 前馈、不交易带都训练时截断


def config(rule):
    r = rule.split("（")[0]
    m = re.match(r"(ffn|ntb)_(ki[01])_s\d+(?:_(a[\d.]+|es[\d.]+|var|qcvar|ms))?_e(\d+)$", r)
    if not m:
        return None
    return f"{m.group(1)}_{m.group(2)}_{m.group(3) or 'a1'}_e{m.group(4)}" + ("_训练时截断" if "训练时截断" in rule else "")


def load():
    out = []
    for st in STEPS:
        f = OUTD / st / f"{st}_summary.csv"
        if not f.exists():
            continue
        T = pd.read_csv(f, dtype={"sample": str})
        T = T[(T.set != "模拟") & ~T.rule.str.startswith("ffn")]
        out.append(T.assign(step=st))
    for st in CAPPED:
        f = OUTD / f"{st}_summary.csv"
        if not f.exists():
            continue
        T = pd.read_csv(f, dtype={"sample": str})
        T = T[(T.set != "模拟") & T.rule.str.startswith("ffn")]
        out.append(T.assign(step=st))
    for st in TRAINED_CAPPED:
        f = OUTD / f"{st}_summary.csv"
        if not f.exists():
            continue
        T = pd.read_csv(f, dtype={"sample": str})
        T = T[T.set != "模拟"]
        net = T.rule.str[:3].isin(["ffn", "ntb"])
        T.loc[net, "rule"] = T.loc[net, "rule"] + "（训练时截断）"
        out.append(T[net].assign(step=st))
    T = pd.concat(out, ignore_index=True)
    trc = T.rule.str.contains("训练时截断")
    T["rule"] = T.rule.str.split("（").str[0] + np.where(trc, "（训练时截断）", "")   # 同一个网络在后面几步里会再出现（带"（第126步）"），只留一份
    T = T.drop_duplicates(["rule", "set", "sample", "kind"])
    T["cfg"] = T.rule.map(config)
    return T


def table(T):
    key = lambda d: d.groupby(["sample", "kind"])[["mean", "cvar5", "sd", "cost", "slope"]].mean().loc[GROUPS]
    B = key(T[T.rule == M.BASE])
    C8 = key(T[T.rule.str.startswith("48c")])
    fmt = lambda v: " ".join(f"{x:+.0f}" for x in v)
    rows = []
    for cfg, g in T[T.cfg.notna()].groupby("cfg"):
        if "_e1000" not in cfg:
            continue
        seeds = g.rule.unique()
        D = {k: np.array([(key(g[g.rule == r])[k] - B[k]).values for r in seeds]) for k in ("mean", "cvar5", "sd")}
        D8 = {k: np.array([(key(g[g.rule == r])[k] - C8[k]).values for r in seeds]) for k in ("mean", "cvar5")}
        cost = np.mean([key(g[g.rule == r]).cost.values for r in seeds], 0)
        rows.append(dict(cfg=cfg, seeds=len(seeds),
                         tail_vs_daily=fmt(D["cvar5"].mean(0)), mean_vs_daily=fmt(D["mean"].mean(0)), sd_vs_daily=fmt(D["sd"].mean(0)),
                         tail_vs_48c=fmt(D8["cvar5"].mean(0)), mean_vs_48c=fmt(D8["mean"].mean(0)), cost=" ".join(f"{v:.0f}" for v in cost),
                         seeds_tail_all_better=int(((D["cvar5"] > 0).all(1)).sum()), seeds_sd_all_lower=int(((D["sd"] < 0).all(1)).sum()),
                         seeds_mean_all_ge_48c=int(((D8["mean"] > 0).all(1)).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    T = load()
    R = table(T)
    R.to_csv(OUTD / "step133" / "dh_table.csv" if (OUTD / "step133").exists() else OUTD / "dh_table.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 60)
    print(R.to_string(index=False))
