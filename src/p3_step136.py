"""第 136 步：训练时就按 2 倍 cap 截断网络的持仓（S122_CAP=1），前馈 a = 5 重新训练 6 个种子，其余同第 126、127 步。

S122_MODEL=lv S122_CAP=1 python -m src.p3_step136 train SEED
S122_MODEL=lv S122_CAP=1 python -m src.p3_step136 eval
种子、初始权重、每轮抽的路径跟第 126、127 步同一个种子完全一样，唯一的差别是训练时持仓截断到 [−2, 2]。
"""
import sys

import numpy as np
import pandas as pd
import torch

from .p3 import OUTD
from . import p3_step122 as M
from . import p3_step125 as S125
from . import p3_step127 as S127

assert M.MODEL == "lv" and M.CAP_NET, "第 136 步要 S122_MODEL=lv S122_CAP=1"
OUT = OUTD / "step136"
SFX = "（训练时截断）"


def pair_table(K, K135):
    """同一个种子：训练时截断（第 136 步） vs 训练时不截断、检验时截断（第 135 步）。"""
    cols = ["tail_vs_daily", "mean_vs_daily", "sd_vs_daily", "mean_vs_48c", "tail_vs_48c", "slope", "crit2", "stable"]
    rows = []
    for r in K.rule:
        base = r.replace(SFX, "")
        o = K135[K135.rule.str.split("（").str[0] == base]
        rows.append({"rule": r, **{c: K.loc[K.rule == r, c].iloc[0] for c in cols}, **{c + "_第135步": (o[c].iloc[0] if len(o) else None) for c in cols}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        M.OUT = M.OUT123 = OUT
        M.train("ffn", False, 1000, int(sys.argv[2]), 5.0)
    else:
        torch.set_num_threads(2)
        mods = {k + SFX: v for k, v in M._models(OUT, "*_e1000.pt").items()}
        rows = M.eval_sim(mods) + M.eval_real(mods)
        T = pd.DataFrame(rows)
        T.to_csv(OUT / "step136_summary.csv", index=False, encoding="utf-8-sig")
        K = S127.compare(T)
        K.to_csv(OUT / "step136_compare.csv", index=False, encoding="utf-8-sig")
        S125.updown().to_csv(OUT / "step136_updown.csv", index=False, encoding="utf-8-sig")
        S125.where_dev(mods).to_csv(OUT / "step136_where.csv", index=False, encoding="utf-8-sig")
        P = pair_table(K, pd.read_csv(OUTD / "step135" / "step135_compare.csv"))
        P.to_csv(OUT / "step136_pair.csv", index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 400)
        pd.set_option("display.max_rows", 500)
        pd.set_option("display.max_colwidth", 60)
        print(T[T.set == "模拟"].round(2).to_string(index=False))
        print(K.to_string(index=False))
        print(P.to_string(index=False))
