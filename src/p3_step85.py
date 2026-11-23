"""第 85 步：按状态决定"最多拖几天"（t+几，带教第 6 条），局部波动下的 48c（见 docs/第三阶段_研究日志.md）。

状态 10 组：敲入后 / 敲入前 x < 0.85、0.85–0.95、0.95–1.00、≥ 1.00，再分"离敲出观察日 ≤ 2 天"和"其他"。
每组的上限 k ∈ {1, 2, 3, 5, 7}，在训练年份上坐标下降挑（两遍），目标 J = 成本 + γ·误差²（γ = 3e-4，同第 77 步中间一档）。
python -m src.p3_step85 fit
python -m src.p3_step85 eval
"""
import json
import sys

import numpy as np
import pandas as pd

from . import p3_dl4 as D4
from . import p3_dl9 as D9
from . import p3_dl10 as D10
from . import p3_dl11 as M
from .p3 import OUTD

KS = (1, 2, 3, 5, 7)
GAMMA = 3e-4
NS = 10
LAB = [f"{a}·{b}" for a in ("敲入后", "<0.85", "0.85–0.95", "0.95–1.00", "≥1.00") for b in ("观察日前 ≤2 天", "其他")]
FI = {f: D4.FEATS.index(f) for f in ("ki", "ln_x", "ko_days")}


def states(tt, B):
    X = B["X"]
    ki, x, kod = X[..., FI["ki"]] > 0.5, tt.exp(X[..., FI["ln_x"]]), tt.round(X[..., FI["ko_days"]] * 21)
    reg = tt.where(ki, tt.zeros_like(x, dtype=tt.long),
                   tt.where(x < 0.85, tt.ones_like(x, dtype=tt.long), tt.where(x < 0.95, 2 * tt.ones_like(x, dtype=tt.long),
                                                                               tt.where(x < 1.0, 3 * tt.ones_like(x, dtype=tt.long), 4 * tt.ones_like(x, dtype=tt.long)))))
    obs = (kod <= 2).long()
    return reg * 2 + (1 - obs)


def J(tt, B, st, kvec, ret=False):
    kc = tt.tensor(kvec, dtype=tt.float32)[st]
    with tt.no_grad():
        pnl, cst = M.sim(tt, B, "band", 1.0, kcap=kc)
        P, Cc, E, E2 = M.per_contract(tt, pnl, cst, B["mask"])
    out = float(Cc.mean() + GAMMA * E2.mean())
    return (out, P, Cc, E) if ret else out


def fit():
    import torch as tt
    tt.set_num_threads(8)
    res = {}
    for fold in "AB":
        D, meta = D9._load(f"sb_LV{fold}_train")
        tr = np.where(meta.window.isin(D10._months(D10.FOLDS[fold]["train"])).values)[0]
        va = np.where(meta.window.isin(D10._months(D10.FOLDS[fold]["val"])).values)[0]
        z = np.zeros(len(D4.FEATS), np.float32), np.ones(len(D4.FEATS), np.float32)
        Btr, Bva = D9._tensors(tt, D, tr, *z), D9._tensors(tt, D, va, *z)
        str_, sva = states(tt, Btr), states(tt, Bva)
        k = [7] * NS
        base_tr, base_va = J(tt, Btr, str_, k), J(tt, Bva, sva, k)
        print(f"折 {fold}：全部 7 天 J 训练 {base_tr:.2f} 验证 {base_va:.2f}", flush=True)
        for it in range(2):
            for s in range(NS):
                best = (J(tt, Btr, str_, k), k[s])
                for v in KS:
                    if v == k[s]:
                        continue
                    kk = list(k)
                    kk[s] = v
                    jv = J(tt, Btr, str_, kk)
                    if jv < best[0] - 1e-6:
                        best = (jv, v)
                k[s] = best[1]
            print(f"  第 {it + 1} 遍：", dict(zip(LAB, k)), f"训练 J {J(tt, Btr, str_, k):.2f}  验证 J {J(tt, Bva, sva, k):.2f}（全部 7 天 {base_va:.2f}）", flush=True)
        share = np.bincount(str_[Btr["mask"] > 0].numpy(), minlength=NS) / float((Btr["mask"] > 0).sum())
        res[fold] = dict(k=k, share=share.round(4).tolist(), J_val=J(tt, Bva, sva, k), J_val_7=base_va)
        D9._D.clear()
    json.dump(res, open(OUTD / "step85_k.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


def eval_():
    import torch as tt
    tt.set_num_threads(8)
    D10._patch()
    res = json.load(open(OUTD / "step85_k.json"))
    rows = []
    for f, nm, keep in (("A", "real", lambda m: m.window.isin(D10.TEST_A_REAL)), ("A", "fresh", lambda m: m.window >= "2022-01"),
                        ("B", "h1617", lambda m: m.window.notna())):
        name = D10._subset(f"sb_lvreal_{nm}", f"sb_lvreal_{nm}_{f}", keep)
        D, meta = D9._load(name)
        z = np.zeros(len(D4.FEATS), np.float32), np.ones(len(D4.FEATS), np.float32)
        for (smp, knd), g in meta.groupby(["sample", "kind"]):
            ii = g.index.values
            B = D9._tensors(tt, D, ii, *z)
            st = states(tt, B)
            for lab, k in (("48c（7 天）", [7] * NS), ("48c（按状态）", res[f]["k"])):
                jv, P, Cc, E = J(tt, B, st, k, ret=True)
                P = P.numpy()
                rows.append(dict(set=nm, sample=smp, kind=knd, rule=lab, J=jv, cost=float(Cc.mean()), err=float(E.mean()),
                                 cvar5=float(np.sort(P)[: max(1, int(round(0.05 * len(P))))].mean()), mean=float(P.mean())))
        D9._D.clear()
    T = pd.DataFrame(rows)
    T.to_csv(OUTD / "step85_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    {"fit": fit, "eval": eval_}[sys.argv[1]]()
