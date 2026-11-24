# -*- coding: utf-8 -*-
"""第 309 步（研究日志"第 309 步登记"）：贪心 G 的协方差换成因子模型（Bergault–Guéant 2021 的降维做法）。
只换整本账风险的算法：原来 √(x′Σ̂x)/n（这本账的股票前 60 天样本协方差）→ √(x′Σ_F x)/n，贡献 x_i·(Σ_F x)_i；
Σ_F = B_k B_kᵀ / W + diag(D_k)（残差对角）或 B_k B_kᵀ / W（残差记 0，论文的做法）。B、D 在每个检查日用整批股票前 60 天收益的主成分估
（窗口内数据齐的股票做主成分，所有股票对因子回归；缺的天同原来记 0）。其余同第 305 步（final_book283d.simulate_cal，EXCL = True，窗口 60、每轮 10%）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book309 calib
    同上 -m src.final_book309 run <part> <nb> <k> <resid 0|1> <mult>
    同上 -m src.final_book309 summary
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from . import final_book283d as D283
from . import final_book299 as B9
from .final_book283 import OUT as O283, _risk as risk_sample
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book309"
KMAX = 3
CFG = dict(k=1, resid=True, gamma=100.0)
NBOOKS = 200                   # 11-21 18:0x 算力不够（机器负载 21），每个起息月只用第 305 步同一批账的前 200 本；对照（原来的 G、0.05 带）也只取这 200 本
H_DAYS = 5                     # 第 309b 步：价值函数里持仓不动的期限（到下一个检查日）
COST_RATE = 4.5e-4             # 第 309b 步：决定里用的成本率 = 万 2、万 7 的平均（冲击不进决定，损益里照算）
GAMMAS = (30, 100, 300, 1000, 3000)
VARIANTS_B = [(k, r) for k in (1, 3) for r in (0, 1)]
VARIANTS = [(k, r) for k in (1, 2, 3) for r in (0, 1)]
MULTS9 = (0.25, 0.5, 1.0)
PARTS4 = ("h1315", "h1617", "early", "late")
BUDGET = {"h1617": 36.55, "early": 51.36, "late": 41.48, "h1315": 63.3}      # 每段每日对冲一年的成本（前三段 = 随机 50 只的账，简化版 tail.csv；2013–2015 = 第 289 步记的 63.3）
_CACHE = {}
REC = None


def _vtag(k, r):
    return f"k{k}{'d' if r else '0'}"


def _fm(Z, c):
    """检查日 c 的因子模型：返回 B（股票 × KMAX）、D_k（k = 1..KMAX 的残差方差）、第一主成分解释的方差占比。"""
    key = (id(Z["Rc"]), c)
    if key in _CACHE:
        return _CACHE[key]
    W = D283.W
    lo = max(0, c - W + 1)
    R = Z["Rc"][:, lo:c + 1].astype(np.float64)
    Rc = R - R.mean(1, keepdims=True)
    full = Z["first"] <= lo
    _, s, Vt = np.linalg.svd(Rc[full], full_matrices=False)
    F = Vt[:KMAX]                                                       # 因子收益序列（单位正交），F Fᵀ = I
    B = Rc @ F.T                                                         # 载荷：Rc_i ≈ B_i F
    Ds = [((Rc - B[:, :k] @ F[:k]) ** 2).mean(1) for k in range(1, KMAX + 1)]
    out = (B, Ds, float(s[0] ** 2 / (s ** 2).sum()))
    _CACHE[key] = out
    return out


def _risk_f(Bs, Dsb, x, W):
    y = np.einsum("bnk,bn->bk", Bs, x)
    sx = np.einsum("bnk,bk->bn", Bs, y) / W
    if Dsb is not None:
        sx = sx + Dsb * x
    n = x.shape[1]
    return np.sqrt(np.maximum((x * sx).sum(1), 0.0)) / n, x * sx


def _decide_book_f(Z, cidx_b, c, x, can, qin, tgt, mode, h):
    """同 final_book283d._decide_book，只把 _risk 换成因子模型；mode = 'band_rec' 时按 0.05 带调并记下调之前的风险（定阈值用）。"""
    W = D283.W
    first = Z["first"]
    lo = max(0, c - W + 1)
    hist = c + 1 - np.maximum(first[cidx_b], lo)
    short = hist < 20
    band_go = can & short & (np.abs(qin - tgt) > 0.05)
    xb = np.where(short, 0.0, x)
    cb = can & ~short
    Bf, Ds, share1 = _fm(Z, c)
    if mode == "band_rec":
        sel = can.any(1)
        R = Z["Rc"][cidx_b][..., lo:c + 1].astype(np.float64)
        rs, _ = risk_sample(R, xb)
        REC["sample"].extend(rs[sel].tolist())
        for k, r in VARIANTS:
            rk, _ = _risk_f(Bf[cidx_b][..., :k], Ds[k - 1][cidx_b] if r else None, xb, W)
            REC[_vtag(k, r)].extend(rk[sel].tolist())
        REC["share1"].append(share1)
        return can & (np.abs(qin - tgt) > 0.05)
    k = CFG["k"]
    Bs = Bf[cidx_b][..., :k]
    Dsb = Ds[k - 1][cidx_b] if CFG["resid"] else None
    if mode == "M":                                                     # 第 309b 步：论文做法的对冲版——价值函数差 vs 成本，各只同时判
        n = xb.shape[1]
        sx = np.einsum("bnk,bk->bn", Bs, np.einsum("bnk,bn->bk", Bs, xb)) / W
        sii = (Bs ** 2).sum(2) / W
        if Dsb is not None:
            sx = sx + Dsb * xb
            sii = sii + Dsb
        gain = 0.5 * CFG["gamma"] * H_DAYS * (2 * xb * sx - sii * xb ** 2) / n ** 2
        return (cb & (gain > COST_RATE * np.abs(xb) / n)) | band_go
    risk, contrib = _risk_f(Bs, Dsb, xb, W)
    trig = risk > h
    n = xb.shape[1]
    kk = max(1, int(np.ceil(D283.FRAC * n)))
    gb = np.zeros(xb.shape, bool)
    need = trig.copy()
    for _ in range(10):
        if not need.any():
            break
        score = np.where(cb & ~gb & (contrib > 0) & need[:, None], contrib, -np.inf)
        top = np.argsort(-score, axis=1, kind="stable")[:, :kk]
        selm = np.zeros(gb.shape, bool)
        np.put_along_axis(selm, top, True, axis=1)
        selm &= np.isfinite(score)
        gb |= selm
        risk, contrib = _risk_f(Bs, Dsb, np.where(gb, 0.0, xb), W)
        need = need & (risk > h) & selm.any(1)
    return gb | band_go


D283._decide_book = _decide_book_f


def calib():
    """同 final_book283.calib 的定法（2016–2017，每 4 个起息月取一个、每月 100 本，按股票 0.05 带），在日历模拟器里记检查日调之前的风险中位数。"""
    global REC
    OUT.mkdir(parents=True, exist_ok=True)
    A, Z, w, wins, perm = B9._inputs("h1617")
    out = {}
    for nb in (50, 100):
        REC = {"sample": [], "share1": [], **{_vtag(k, r): [] for k, r in VARIANTS}}
        for wv in wins[::4]:
            idx = np.where(w == wv)[0][perm[wv][:100, :nb]]
            D283.simulate_cal(A, Z, idx, "band_rec", 0.0)
        out[nb] = {kk: float(np.median(v)) for kk, v in REC.items() if kk != "share1"}
        out[nb]["share1_mean"] = float(np.mean(REC["share1"]))
        out[nb]["share1_min"] = float(np.min(REC["share1"]))
        out[nb]["n_rec"] = len(REC["sample"])
        print(nb, out[nb], flush=True)
    ref = json.load(open(O283 / "calib.json"))
    print("自查：原来的 h₀（calib.json）", ref, "；这里按样本协方差记的中位数", {nb: out[nb]["sample"] for nb in out}, flush=True)
    json.dump(out, open(OUT / "calib309.json", "w"), indent=1)


def run(part, nb, k, resid, mult):
    nb, k, resid, mult = int(nb), int(k), int(resid), float(mult)
    CFG.update(k=k, resid=bool(resid))
    assert D283.W == 60 and D283.FRAC == 0.1
    cal = json.load(open(OUT / "calib309.json"))
    ref = json.load(open(O283 / "calib.json"))
    h0 = cal[str(nb)][_vtag(k, resid)] * ref[str(nb)] / cal[str(nb)]["sample"]      # 日历模拟器里样本协方差的中位数比 calib.json 低 11%～17%（模拟器不同），按同一批状态上的比例换算，跟原来 G 的 h₀ 同一个基准
    A, Z, w, wins, perm = B9._inputs(part)
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for wv in wins:
        idx = np.where(w == wv)[0][perm[wv][:NBOOKS, :nb]]
        P, Px, ntr = D283.simulate_cal(A, Z, idx, "G", h0 * mult)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    sh = [v[2] for v in _CACHE.values()]
    np.savez_compressed(OUT / f"book_{part}_{nb}_{_vtag(k, resid)}_{mult:g}.npz", V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins),
                        share1=np.array(sh))
    print(part, nb, _vtag(k, resid), mult, "平均", round(float(np.mean(V)), 2), "次 / 年", round(float(np.mean(Tr)), 1), round(time.time() - t0), "s", flush=True)


def run_b(part, nb, k, resid, gamma):
    """第 309b 步：mode M。"""
    nb, k, resid, gamma = int(nb), int(k), int(resid), float(gamma)
    CFG.update(k=k, resid=bool(resid), gamma=gamma)
    A, Z, w, wins, perm = B9._inputs(part)
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    V, Vx, Tr = [], [], []
    for wv in wins:
        idx = np.where(w == wv)[0][perm[wv][:NBOOKS, :nb]]
        P, Px, ntr = D283.simulate_cal(A, Z, idx, "M", 0.0)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    np.savez_compressed(OUT / f"bookM_{part}_{nb}_{_vtag(k, resid)}_{gamma:g}.npz", V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins))
    print(part, nb, "M", _vtag(k, resid), gamma, "平均", round(float(np.mean(V)), 2), "次 / 年", round(float(np.mean(Tr)), 1), round(time.time() - t0), "s", flush=True)


def _stats(f, part):
    z = np.load(f)
    V, Vx = z["V"][:, :NBOOKS].ravel(), z["Vx"][:, :NBOOKS].ravel()
    q, qx = np.quantile(V, 0.05), np.quantile(Vx, 0.05)
    r = dict(mean=V.mean(), cvar05=V[V <= q].mean(), q05=q, mean_x=Vx.mean() if part != "h1617" else V.mean(),
             cvar05_x=Vx[Vx <= qx].mean() if part != "h1617" else V[V <= q].mean(), tr=z["Tr"][:, :NBOOKS].mean(), sd=V.std(), n_books=len(V))
    r["ok"] = (r["mean"] >= 0) and (r["cvar05"] >= -BUDGET[part])
    r["okx"] = r["ok"] and (part == "h1617" or (r["mean_x"] >= 0 and r["cvar05_x"] >= -BUDGET[part]))
    return r


def _ref_file(part, nb, tag):
    """对照：原来的 G（样本协方差）和 0.05 带。"""
    if tag == "G_0.25":
        return OUTD / "final_book305" / f"book_{part}_{nb}_G_0.25.npz"
    if tag == "G_0.5":
        return (OUTD / "final_book292" / f"book_{nb}_G_0.5.npz") if part == "h1315" else (O283 / "e" / f"book_{part}_{nb}_G_0.5.npz")
    if tag == "band":
        return (OUTD / "final_book292" / f"book_{nb}_band.npz") if part == "h1315" else (O283 / "e" / f"book_{part}_{nb}_band.npz")


def summary():
    rows = []
    for nb in (50, 100):
        for part in PARTS4:
            for k, r in VARIANTS:
                for mt in MULTS9:
                    f = OUT / f"book_{part}_{nb}_{_vtag(k, r)}_{mt:g}.npz"
                    if f.exists():
                        rows.append(dict(n=nb, part=part, rule=f"因子 {_vtag(k, r)} h₀×{mt:g}", k=k, resid=r, mult=mt, **_stats(f, part)))
            for k, r in VARIANTS_B:
                for gm in GAMMAS:
                    f = OUT / f"bookM_{part}_{nb}_{_vtag(k, r)}_{gm:g}.npz"
                    if f.exists():
                        rows.append(dict(n=nb, part=part, rule=f"论文版 {_vtag(k, r)} γ{gm:g}", k=k, resid=r, gamma=gm, **_stats(f, part)))
            for tag in ("G_0.25", "G_0.5", "band"):
                f = _ref_file(part, nb, tag)
                if f is not None and f.exists():
                    rows.append(dict(n=nb, part=part, rule={"G_0.25": "原来的 G h₀×0.25", "G_0.5": "原来的 G h₀×0.5", "band": "只在末日查 0.05 带"}[tag], **_stats(f, part)))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary309.csv", index=False, encoding="utf-8-sig")
    wide = S.pivot_table(index=["n", "rule"], columns="part", values=["mean", "cvar05", "cvar05_x", "tr"]).round(1)
    sel = []
    for fam, pre in (("贪心 + 因子风险（第 309 步）", "因子"), ("论文版（第 309b 步）", "论文版")):
        for nb in (50, 100):
            g = S[(S.n == nb) & S.rule.str.startswith(pre)]
            cand, ncell = [], g.rule.nunique()
            for rule, h in g.groupby("rule"):
                hh = h.set_index("part")
                if {"h1617", "early"} <= set(hh.index) and hh.loc["h1617", "ok"] and hh.loc["early", "ok"]:
                    cand.append((hh.loc["h1617", "mean"] + hh.loc["early", "mean"], rule))
            pick = max(cand)[1] if cand else None
            sel.append(dict(family=fam, n=nb, n_cells=ncell, n_cand=len(cand), pick=pick))
    pd.DataFrame(sel).to_csv(OUT / "select309.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(wide.to_string())
    print(pd.DataFrame(sel).to_string())


if __name__ == "__main__":
    {"calib": calib, "run": lambda: run(*sys.argv[2:7]), "runb": lambda: run_b(*sys.argv[2:7]), "summary": summary}[sys.argv[1]]()
