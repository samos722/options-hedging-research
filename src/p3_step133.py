"""第 133 步：同一套 Imaki 代码（第 126、127 步的局部波动配置），损失换成 Buehler 等 2019 用的 CVaR（pfhedge v0.23.0 的 ExpectedShortfall(p)）。

S122_MODEL=lv python -m src.p3_step133 train KIND KI SEED P   # P = 最差的那部分比例：0.5 对应论文的 50% CVaR，0.01 对应 99% CVaR
S122_MODEL=lv python -m src.p3_step133 eval
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam

from .p3 import OUTD
from . import p3_step122 as M
from . import p3_step125 as S125
from . import p3_step127 as S127

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "pfhedge"))
from pfhedge.nn import ExpectedShortfall   # noqa: E402  官方库

assert M.MODEL == "lv", "第 133 步要 S122_MODEL=lv"
OUT = OUTD / "step133"


def train(kind, use_ki, seed, p, n_epochs=1000):
    """跟 M.train / M.fit 一样（Adam 默认学习率、每轮新抽 1 万条、第 200 轮另存），只把损失换成 ExpectedShortfall(p)。"""
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42 + seed)
    nin = 4 if use_ki else 3
    model = M.NoTransactionBandNet(nin) if kind == "ntb" else M.FeedForwardNet(nin)
    tag = f"{kind}_ki{int(use_ki)}_s{seed}_es{p:g}"
    loss_fn = ExpectedShortfall(p)
    optim = Adam(model.parameters())
    gen = torch.Generator().manual_seed(1000 + seed)
    hist, t0 = [], time.time()
    for ep in range(1, n_epochs + 1):
        optim.zero_grad()
        pnl = M.compute_profit_and_loss(model, use_ki=use_ki, gen=gen)
        loss = loss_fn(pnl)
        loss.backward()
        optim.step()
        hist.append(loss.item())
        if ep in (200, n_epochs):
            torch.save(model.state_dict(), OUT / f"{tag}_e{ep}.pt")
        if ep % 50 == 0:
            print(f"第 {ep} 轮 loss {np.mean(hist[-50:]):.6f} {time.time() - t0:.0f}s", flush=True)
    json.dump(hist, open(OUT / f"{tag}_hist.json", "w"))


def load(pattern="*_e1000.pt"):
    out = {}
    for f in sorted(OUT.glob(pattern)):
        kind, kis = f.stem.split("_")[:2]
        nin = 4 if kis == "ki1" else 3
        m = M.NoTransactionBandNet(nin) if kind == "ntb" else M.FeedForwardNet(nin)
        m.load_state_dict(torch.load(f))
        m.eval()
        out[f.stem] = (m, kis == "ki1", 1.0)
    return out


def sim_es(models, n=100000, chunk=10000):
    """模拟检验集（同 M.eval_sim 的种子 777）上的 50% CVaR、最差 1%、最差 5%，单位 bp / 份。"""
    gen = torch.Generator().manual_seed(777)
    rows = []
    with torch.no_grad():
        for name, (m, uk, _) in [(M.BASE, (None, False, 1.0))] + list(models.items()):
            gen.manual_seed(777)
            P = np.concatenate([M.compute_profit_and_loss(m, n_paths=chunk, use_ki=uk, gen=gen).numpy() for _ in range(n // chunk)]) * 1e4
            rows.append(dict(rule=name, es50=M._cvar(P, 0.5), es5=M._cvar(P, 0.05), es1=M._cvar(P, 0.01), mean=P.mean(), sd=P.std()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], bool(int(sys.argv[3])), int(sys.argv[4]), float(sys.argv[5]))
    else:
        models = load()
        E = sim_es(models)
        E.to_csv(OUT / "step133_sim_es.csv", index=False, encoding="utf-8-sig")
        print(E.round(1).to_string(index=False))
        rows = M.eval_sim(models) + M.eval_real(models)
        T = pd.DataFrame(rows)
        T.to_csv(OUT / "step133_summary.csv", index=False, encoding="utf-8-sig")
        K = S127.compare(T)
        K.to_csv(OUT / "step133_compare.csv", index=False, encoding="utf-8-sig")
        S125.updown().to_csv(OUT / "step133_updown.csv", index=False, encoding="utf-8-sig")
        S125.where_dev(models).to_csv(OUT / "step133_where.csv", index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 300)
        pd.set_option("display.max_rows", 500)
        pd.set_option("display.max_colwidth", 60)
        print(T[T.set == "模拟"].round(2).to_string(index=False))
        print(K.to_string(index=False))
