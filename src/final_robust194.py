"""第 194 步（11-15 03:26 改：分开两种"只算手续费"；雪球收盘那部分改成 WW γ300，同第 190 步）（研究日志"第 194 步登记"，11-15 03:20）：候选规则"只对前 k 档做盘中检查"在别的成本口径、别的风险权重下。只描述。
python -m src.final_robust194 run   → p3/final_robust194/robust.csv、pnl_{sb,call}.npz
口径：主口径 / 只算手续费 / 冲击 Y = 0.5 / 加回半个价差；每种口径重算每日 delta｜收盘、WW｜收盘、WW｜盘中（call γ1000、雪球 γ100），各自比同一口径的每日对冲。
排序用主口径、早期样本（同 final_special190.cost_sens）；c ∈ {1, 1.5, 2} 只改打分。
"""
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from .p3 import OUTD
from . import final_special190 as SP

OUT = OUTD / "final_robust194"
SETS_ENG = {"sb": ("sb_final_real", "sb_final_fresh"), "call": ("call172_real", "call172_fresh")}
GAM = {"sb": 100.0, "call": 1000.0}
# 收盘那部分：雪球同第 190 步（早期样本上最好的收盘规则 WW γ300｜收盘）；call 第 190 步用的是 Zakamouline γ3000｜收盘，final_nn179 的引擎没有 Zakamouline，改用 WW γ1000｜收盘（11-15 03:26 改，见研究日志第 194 步结果）
GAMC = {"sb": 300.0, "call": 1000.0}
SEG = {"sb": "起息 vol", "call": "市值"}
CONVS = {"主口径": {}, "只算手续费（保留涨跌停）": dict(eta=0.0), "只算手续费、不加涨跌停限制": dict(main=False), "冲击 Y = 0.5": dict(eta=0.5), "加回半个价差": dict(spread=True)}
# 11-15 03:26 改：引擎里 main=False 同时去掉冲击和涨跌停限制（final_nn179.pnl 里 "if main and FC.LIMITS"），所以分成两个口径
CS = (1.0, 1.5, 2.0)


def _run(NN, prod, rule, intra, kw, gam, chunk=4000):
    import torch
    kw = dict(kw)
    eta = kw.pop("eta", None)
    eta0 = C.IMPACT_CAL["eta"]
    if eta is not None:
        C.IMPACT_CAL["eta"] = eta
    try:
        parts = []
        for name in SETS_ENG[prod]:
            B, meta, I = NN.load_real(name)
            N = B["S"].shape[0]
            for a in range(0, N, chunk):
                idx = torch.arange(a, min(a + chunk, N))
                Bs = {k: (v[idx] if torch.is_tensor(v) and v.shape[0] == N else v) for k, v in B.items()}
                Is = {k: v[idx] for k, v in I.items()}
                with torch.no_grad():
                    parts.append(NN.pnl(Bs, Is, rule, None, ww_gamma=gam, intra=intra, full=False, **kw)["p"].numpy().astype(np.float64) * 1e4)
    finally:
        C.IMPACT_CAL["eta"] = eta0
    return np.concatenate(parts)


def run():
    import torch
    from . import final_nn179 as NN
    from .final_split186 import _weights, _group_sums, _stats_from_sums
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    for prod in ("call", "sb"):
        Le, Pe = SP._lab(prod, "early"), SP.load_pnl(prod, "early")
        Ll, Pl = SP._lab(prod, "late"), SP.load_pnl(prod, "late")
        ui, uc = f"WW γ{int(GAM[prod])}｜盘中", f"WW γ{int(GAMC[prod])}｜收盘"
        seg = SEG[prod]
        ce, cl = SP._cells(Le, seg), SP._cells(Ll, seg)
        adv = {c: SP.sc(Pe[ui][ce == c]) - SP.sc(Pe[uc][ce == c]) for c in sorted(set(ce[ce >= 0]))}
        order = sorted(adv, key=lambda c: -adv[c])
        print(prod, "排序（早期、主口径）", [SP.cell_name(seg, c) for c in order], flush=True)
        rng = np.random.default_rng(194)
        W, _ = _weights(Ll, np.ones(len(Ll), bool), 12, "two_way", rng, 1000)
        store = {}
        for cv, kw in CONVS.items():
            b = _run(NN, prod, "daily", False, kw, GAM[prod])
            xc = _run(NN, prod, "ww", False, kw, GAMC[prod])
            xi = _run(NN, prod, "ww", True, kw, GAM[prod])
            if cv == "主口径":
                d = max(float(np.abs(b - Pl[SP.BASE]).max()), float(np.abs(xc - Pl[uc]).max()), float(np.abs(xi - Pl[ui]).max()))
                print(prod, "自查：主口径重算 vs 第 178b 步存的", d, flush=True)
                assert d < 1e-2, d
            if cv == "加回半个价差":
                print(prod, "自查：加回半个价差只影响盘中成交——收盘规则跟主口径差", float(np.abs(xc - store["主口径｜收盘"]).max()), "；每日 delta 差", float(np.abs(b - store["主口径｜基准"]).max()), flush=True)
            store.update({f"{cv}｜基准": b, f"{cv}｜收盘": xc, f"{cv}｜盘中": xi})
            print(prod, cv, "算完", round(time.time() - t0), "秒", flush=True)
            for c in CS:
                sc = lambda v: v.mean() - c * v.std()
                full_gain = sc(xi) - sc(b)
                for k in range(len(order) + 1):
                    on = np.isin(cl, order[:k])
                    x = np.where(on, xi, xc)
                    row = dict(prod=prod, conv=cv, c=c, seg=seg, k=k, cells="、".join(SP.cell_name(seg, cc) for cc in order[:k]) or "（全部只在收盘）", share_intra=float(on.mean()),
                               d_score_all=sc(x) - sc(b), d_mean_all=float((x - b).mean()), d_sd_all=float(x.std() - b.std()), base_mean=float(b.mean()), base_sd=float(b.std()))
                    row["share_of_full_gain"] = row["d_score_all"] / full_gain if abs(full_gain) > 1e-9 else np.nan
                    for g in SP.GRPS:
                        s_ = Ll.grp.values == g
                        row[f"d_score|{g}"] = sc(x[s_]) - sc(b[s_])
                        row[f"slope|{g}"] = SP._slope(x[s_], Ll.own.values[s_])
                        row[f"slope_base|{g}"] = SP._slope(b[s_], Ll.own.values[s_])
                    row["crit1"] = all(row[f"d_score|{g}"] > 1e-9 for g in SP.GRPS)
                    row["crit2"] = all(abs(row[f"slope|{g}"]) <= abs(row[f"slope_base|{g}"]) + 1e-9 for g in SP.GRPS)
                    for per, sel in (("2122", Ll.month.values < 202301), ("23", Ll.month.values >= 202301)):
                        row[f"d_score_all|{per}"] = sc(x[sel]) - sc(b[sel])
                        fg = sc(xi[sel]) - sc(b[sel])
                        row[f"share|{per}"] = row[f"d_score_all|{per}"] / fg if abs(fg) > 1e-9 else np.nan
                        row[f"crit1|{per}"] = all(sc(x[sel & (Ll.grp.values == g)]) - sc(b[sel & (Ll.grp.values == g)]) > 1e-9 for g in SP.GRPS if (sel & (Ll.grp.values == g)).sum() >= 50)
                    if c == 1.5:
                        full, boot = _group_sums(W, x, b, np.zeros(len(Ll), int), 1)
                        sb_ = _stats_from_sums(boot)
                        row["d_score_lo"], row["d_score_hi"] = (float(v) for v in np.quantile(sb_["d_score"][:, 0], [0.025, 0.975]))
                    rows.append(row)
        np.savez_compressed(OUT / f"pnl_{prod}.npz", **{k: v.astype(np.float32) for k, v in store.items()})
        del W
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "robust.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(R[["prod", "conv", "c", "k", "cells", "d_score_all", "share_of_full_gain", "crit1", "crit2", "d_score_all|2122", "share|2122", "d_score_all|23", "share|23", "crit1|2122", "crit1|23"]].round(2).to_string(index=False))
    print("用时", round(time.time() - t0), "秒")


if __name__ == "__main__":
    {"run": run}[sys.argv[1]]()
