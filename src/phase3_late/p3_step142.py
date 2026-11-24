"""第 142 步：损失换成 Cao、Chen、Hull、Poulos 2021（JFDS 3(1)）第 3.4 节式 (5)：Y(0) = E(C) + c·sd(C)，c = 1.5，C = 对冲成本 = −损益。
训练时就按 2 倍 cap 截断（S122_CAP=1）；其余同第 139 步。原文用强化学习，这里沿用 Buehler 框架直接求梯度，只借目标函数。

S122_MODEL=lv S122_CAP=1 python -m src.p3_step142 train KIND SEED    # KIND = ffn / ntb
S122_MODEL=lv S122_CAP=1 python -m src.p3_step142 eval
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam

from .p3 import OUTD
from . import p3_step122 as M
from . import p3_step125 as S125
from . import p3_step127 as S127
from . import p3_step133 as S133

assert M.MODEL == "lv" and M.CAP_NET, "第 142 步要 S122_MODEL=lv S122_CAP=1"
OUT = OUTD / "step142"
C_SD = 1.5                                   # 原文正文取 c = 1.5


def mean_sd_loss(pnl):
    cost = -pnl
    return cost.mean() + C_SD * cost.std()


def train(kind, seed, n_epochs=1000):
    """逐行同 p3_step139.train，只换损失。"""
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42 + seed)
    model = M.NoTransactionBandNet(3) if kind == "ntb" else M.FeedForwardNet(3)
    tag = f"{kind}_ki0_s{seed}_ms"
    optim = Adam(model.parameters())
    gen = torch.Generator().manual_seed(1000 + seed)
    hist, t0 = [], time.time()
    for ep in range(1, n_epochs + 1):
        optim.zero_grad()
        pnl = M.compute_profit_and_loss(model, use_ki=False, gen=gen)
        lo = mean_sd_loss(pnl)
        lo.backward()
        optim.step()
        hist.append(lo.item())
        if ep in (200, n_epochs):
            torch.save(model.state_dict(), OUT / f"{tag}_e{ep}.pt")
        if ep % 50 == 0:
            print(f"第 {ep} 轮 loss {np.mean(hist[-50:]):.6f} {time.time() - t0:.0f}s", flush=True)
    json.dump(hist, open(OUT / f"{tag}_hist.json", "w"))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], int(sys.argv[3]))
    else:
        torch.set_num_threads(2)
        S133.OUT = OUT
        mods = S133.load()
        E = S133.sim_es(mods)
        E["Y"] = -E["mean"] + C_SD * E["sd"]                  # 判定 1：bp / 份
        E.to_csv(OUT / "step142_sim_es.csv", index=False, encoding="utf-8-sig")
        rows = M.eval_sim(mods) + M.eval_real(mods)
        T = pd.DataFrame(rows)
        T.to_csv(OUT / "step142_summary.csv", index=False, encoding="utf-8-sig")
        K = S127.compare(T)
        K.to_csv(OUT / "step142_compare.csv", index=False, encoding="utf-8-sig")
        S125.updown().to_csv(OUT / "step142_updown.csv", index=False, encoding="utf-8-sig")
        S125.where_dev(mods).to_csv(OUT / "step142_where.csv", index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 400)
        pd.set_option("display.max_colwidth", 60)
        print(E.round(1).to_string(index=False))
        print(K.to_string(index=False))
