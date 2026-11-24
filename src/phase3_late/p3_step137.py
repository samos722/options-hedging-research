"""第 137 步：前馈 50% CVaR（第 133 步），训练时就按 2 倍 cap 截断（S122_CAP=1）。种子 0、1。

S122_MODEL=lv S122_CAP=1 python -m src.p3_step137 train SEED
S122_MODEL=lv S122_CAP=1 python -m src.p3_step137 eval
"""
import sys

import pandas as pd
import torch

from .p3 import OUTD
from . import p3_step122 as M
from . import p3_step125 as S125
from . import p3_step127 as S127
from . import p3_step133 as S133

assert M.MODEL == "lv" and M.CAP_NET, "第 137 步要 S122_MODEL=lv S122_CAP=1"
OUT = OUTD / "step137"
SFX = "（训练时截断）"

if __name__ == "__main__":
    if sys.argv[1] == "train":
        S133.OUT = OUT
        S133.train("ffn", False, int(sys.argv[2]), 0.5)
    else:
        torch.set_num_threads(2)
        S133.OUT = OUT
        mods = {k + SFX: v for k, v in S133.load().items()}
        E = S133.sim_es(mods)
        E.to_csv(OUT / "step137_sim_es.csv", index=False, encoding="utf-8-sig")
        rows = M.eval_sim(mods) + M.eval_real(mods)
        T = pd.DataFrame(rows)
        T.to_csv(OUT / "step137_summary.csv", index=False, encoding="utf-8-sig")
        K = S127.compare(T)
        K.to_csv(OUT / "step137_compare.csv", index=False, encoding="utf-8-sig")
        S125.updown().to_csv(OUT / "step137_updown.csv", index=False, encoding="utf-8-sig")
        S125.where_dev(mods).to_csv(OUT / "step137_where.csv", index=False, encoding="utf-8-sig")
        from .p3_step136 import pair_table
        P = pair_table(K, pd.read_csv(OUTD / "step135" / "step135_133_compare.csv"))
        P.to_csv(OUT / "step137_pair.csv", index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 400)
        pd.set_option("display.max_colwidth", 60)
        print(E.round(1).to_string(index=False))
        print(K.to_string(index=False))
        print(P.to_string(index=False))
