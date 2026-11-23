# -*- coding: utf-8 -*-
"""第 312b 步（研究日志"第 312b 步登记"）：已有规则按比例搭配，用 Rockafellar–Uryasev（2000）/ Krokhmal–Palmquist–Uryasev（2002）的线性规划
直接解"两段（2016–2020）去掉大行情的平均之和最大，且每段尾部平均（最差 5% 的账的平均）不超额度"。
只用已经存下的每本账的 d（前 200 本），搭配的 d = 各规则 d 按比例相加（真实持仓按比例合起来时成交会抵消，真实 d 不低于它，近似）。
    /Users/yrx/opt/anaconda3/bin/python -W ignore -m src.final_book312b check      （自查 iv：重跑 2 本账 × 2 条规则，跟存的 d 比）
    /Users/yrx/opt/anaconda3/bin/python -W ignore -m src.final_book312b solve      （全样本 + 按年留一交叉验证 + 余量 10/20/30%）
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from .p3 import OUTD

OUT = OUTD / "final_book312b"
PARTS = ("h1617", "early", "late", "h1315")
TRAIN = ("h1617", "early")                   # 选的两段；目标 = 这两段去掉大行情的平均之和
STRESS = ("late", "h1315")                   # 压力两段：尾部平均（含 / 去掉大行情）≥ −(1 − 余量) × 额度
XPARTS = ("early", "late", "h1315")          # 有"去掉大行情 / 股灾"口径的段
ALPHA = 0.05
NBK = 200
P308, P305, P283, P292, P311, P317, P318 = (OUTD / f"final_book{s}" for s in ("308", "305", "283", "292", "311", "317", "318"))


def _budgets():
    B = pd.read_csv(OUTD.parents[2] / "report_simple" / "budget.csv").set_index("part").budget.to_dict()
    B["h1315"] = float(np.load(P308 / "book_h1315_50.npz")["C0|每日对冲"].mean())   # 第 308 步算的 2013–2015 年额度（63.3）
    return B


def _rules(nb):
    """规则名 → 读文件的函数 f(part) → (V, Vx, wins)。V、Vx：(批数, 200)。"""
    def r308(key):
        def f(part):
            z = np.load(P308 / f"book_{part}_{nb}.npz")
            return z[f"V|{key}"][:, :NBK], z[f"Vx|{key}"][:, :NBK], [str(x) for x in z["wins"]]
        return f

    def rfile(fn):
        def f(part):
            z = np.load(fn(part))
            return z["V"][:, :NBK], z["Vx"][:, :NBK], [str(x) for x in z["wins"]]
        return f

    def daily(part):
        V, Vx, wins = r308("每日对冲")(part)
        return np.zeros_like(V), np.zeros_like(Vx), wins
    g05 = lambda part: (P292 / f"book_{nb}_G_0.5.npz") if part == "h1315" else (P283 / "e" / f"book_{part}_{nb}_G_0.5.npz")
    R = {"每日对冲": daily, "最后交易日 0.05 带": r308("最后交易日 0.05 带")}
    if nb == 50:
        R["每 10 天错开 + 末日 0.075"] = r308("E10 + 0.075")
    R["每 15 天错开 + 末日 0.075"] = r308("E15 + 0.075")
    if nb == 100:
        R["每 20 天错开 + 末日 0.075"] = r308("E20 + 0.075")
    R["G h₀×0.25"] = rfile(lambda part: P305 / f"book_{part}_{nb}_G_0.25.npz")
    R["G h₀×0.5"] = rfile(g05)
    R["G h₀×0.5 + 每 15 天清零 + 0.075"] = rfile(lambda part: P311 / f"book_{part}_{nb}_N15_m0.5_H1.npz")
    if nb == 100:
        R["G h₀×0.5 + 每 20 天清零 + 0.075"] = rfile(lambda part: P311 / f"book_{part}_{nb}_N20_m0.5_H1.npz")
    R["第 317 步最后的规则"] = rfile(lambda part: P317 / f"book_{part}_{nb}_b0.npz")
    if nb == 50:
        R["G h₀×0.5 + 统一每 5 天清零"] = rfile(lambda part: P318 / f"book_{part}_u5_m0.5.npz")
        R["G h₀×0.5 + 统一每 7 天清零"] = rfile(lambda part: P318 / f"book_{part}_u7_m0.5.npz")
    return R


def load(nb):
    """返回 names、D[part] = dict(V=(N_books, K), Vx=(N_books, K), win=(N_books,) 批名, yr=(N_books,) 年)。"""
    R = _rules(nb)
    names = list(R)
    D = {}
    for part in PARTS:
        Vs, Vxs, W0 = [], [], None
        for nm in names:
            V, Vx, wins = R[nm](part)
            assert V.shape[1] == NBK, (nm, part, V.shape)
            if W0 is None:
                W0 = wins
            assert wins == W0, (nm, part)                    # 同一批批次、同样的顺序
            Vs.append(V.ravel()); Vxs.append(Vx.ravel())
        win = np.repeat(np.array(W0), NBK)
        yr = np.array([2025 if x == "last1y" else int(x[:4]) for x in win])
        D[part] = dict(V=np.stack(Vs, 1).astype(np.float64), Vx=np.stack(Vxs, 1).astype(np.float64), win=win, yr=yr)
        if part == "h1617":
            print(nb, "只 2016–2017 年 Vx 与 V 的最大差（这段没有要去掉的日子）", float(np.abs(D[part]["Vx"] - D[part]["V"]).max()), flush=True)
    return names, D


def _cvar(a):
    q = np.quantile(a, ALPHA)
    return float(a[a <= q].mean())


def stats(D, w, mask=None):
    """搭配 w 在每段的平均、尾部平均（含 / 去掉大行情）。mask[part] = 用哪些账（交叉验证用）。"""
    out = {}
    for p in PARTS:
        m = slice(None) if mask is None or p not in mask else mask[p]
        v, vx = D[p]["V"][m] @ w, D[p]["Vx"][m] @ w
        if len(v) == 0:
            continue
        out[p] = dict(mean=float(v.mean()), mean_x=float(vx.mean()), cvar=_cvar(v), cvar_x=_cvar(vx), sd=float(v.std()), n=len(v))
    return out


def feasible(st, B, margin):
    ok = True
    for p in TRAIN:
        s = st[p]
        ok &= s["mean"] >= 0 and s["cvar"] >= -B[p]
        if p in XPARTS:
            ok &= s["mean_x"] >= 0 and s["cvar_x"] >= -B[p]
    for p in STRESS:
        s = st[p]
        ok &= s["mean"] >= 0 and s["mean_x"] >= 0 and s["cvar"] >= -(1 - margin) * B[p] and s["cvar_x"] >= -(1 - margin) * B[p]
    return bool(ok)


def objective(st):
    return sum(st[p]["mean_x"] for p in TRAIN)


def _cons(D, B, margin, mask):
    """线性约束列表：每条 (kind, part, M, bound)。kind = mean：M.mean(0)·w ≥ bound；cvar：CVaR_α(M w) ≥ bound。"""
    C = []
    for p in PARTS:
        m = slice(None) if mask is None or p not in mask else mask[p]
        V, Vx = D[p]["V"][m], D[p]["Vx"][m]
        if len(V) == 0:
            continue
        lim = -B[p] if p in TRAIN else -(1 - margin) * B[p]
        C.append(("mean", p, V, 0.0)); C.append(("cvar", p, V, lim))
        if p in XPARTS:
            C.append(("mean", p, Vx, 0.0)); C.append(("cvar", p, Vx, lim))
    return C


def lp(D, B, margin=0.2, mask=None, theta=False):
    """theta = False：max 目标 s.t. 约束；theta = True：min θ s.t. 尾部平均 ≥ θ × 界（界 < 0），平均 ≥ 0（看最多能把尾部压到额度的几成）。
    变量 [w (K), θ?, 每条 cvar 约束的 ζ (1) 和 s (N)]。返回 (w, 值, status)。"""
    K = D[PARTS[0]]["V"].shape[1]
    C = _cons(D, B, margin, mask)
    nv = K + (1 if theta else 0)
    blocks = []
    for kind, p, M, b in C:
        if kind == "cvar":
            blocks.append((nv, M.shape[0])); nv += 1 + M.shape[0]
        else:
            blocks.append(None)
    rows, rhs = [], []
    ti = K if theta else None
    for (kind, p, M, b), blk in zip(C, blocks):
        if kind == "mean":
            r = np.zeros(nv); r[:K] = -M.mean(0)
            rows.append(sparse.csr_matrix(r)); rhs.append(-b)
        else:
            z0, N = blk
            # 损失 L = −M w；ζ + Σ s / (αN) ≤ −b（theta 时 ≤ −b·θ，即 ζ + Σ s/(αN) + b θ ≤ 0）；s_i ≥ −M_i w − ζ
            r = np.zeros(nv); r[z0] = 1.0; r[z0 + 1:z0 + 1 + N] = 1.0 / (ALPHA * N)
            if theta:
                r[ti] = b; rows.append(sparse.csr_matrix(r)); rhs.append(0.0)
            else:
                rows.append(sparse.csr_matrix(r)); rhs.append(-b)
            Aw = sparse.csr_matrix(-M)
            Az = sparse.csr_matrix(-np.ones((N, 1)))
            As = -sparse.identity(N, format="csr")
            left = sparse.hstack([Aw, sparse.csr_matrix((N, z0 - K))]) if z0 > K else Aw
            blk_m = sparse.hstack([left, Az, As, sparse.csr_matrix((N, nv - (z0 + 1 + N)))]) if nv > z0 + 1 + N else sparse.hstack([left, Az, As])
            rows.append(blk_m.tocsr()); rhs.extend([0.0] * N)
    A_ub = sparse.vstack(rows).tocsr()
    A_eq = np.zeros((1, nv)); A_eq[0, :K] = 1.0
    c = np.zeros(nv)
    if theta:
        c[ti] = 1.0
    else:
        for p in TRAIN:
            m = slice(None) if mask is None or p not in mask else mask[p]
            c[:K] -= D[p]["Vx"][m].mean(0)
    bounds = [(0, None)] * K + ([(0, None)] if theta else [])
    for blk in blocks:
        if blk is not None:
            z0, N = blk
            bounds += [(None, None)] + [(0, None)] * N
    assert len(bounds) == nv
    res = linprog(c, A_ub=A_ub, b_ub=np.array(rhs), A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if res.status != 0:
        return None, np.nan, res.status
    w = np.clip(res.x[:K], 0, None); w /= w.sum()
    return w, (res.x[ti] if theta else -res.fun), res.status


def single(D, B, names, margin=0.2, mask=None):
    """只许选一条规则：逐条算现行判定，过的里目标最大的。"""
    best, bo = None, -np.inf
    for k in range(len(names)):
        w = np.eye(len(names))[k]
        st = stats(D, w, mask)
        if feasible(st, B, margin) and objective(st) > bo:
            best, bo = k, objective(st)
    return best, bo


def check():
    """自查 iv：2016–2017 年前两批、各 2 本账，0.05 带（final_book283d 'band'）和第 317 步最后的规则（final_book317.books），跟存的 d 逐本比。"""
    from . import final_book283d as D283
    from . import final_book299 as B9
    from . import final_book317 as F317
    from .final_book283 import OUT as O283
    D283.EXCL = True
    A, Z, w, wins, perm = B9._inputs("h1617")
    N = A["S"].shape[0]
    Pd, _, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd = Pd[0]
    for nb in (100, 50):
        z = np.load(P308 / f"book_h1617_{nb}.npz")
        mx = 0.0
        for j, wv in enumerate(wins[:2]):
            idx = np.where(w == wv)[0][perm[wv][:2, :nb]]
            P, _, _ = D283.simulate_cal(A, Z, idx, "band")
            mx = max(mx, float(np.abs(((P - Pd[idx]) * 1e4).mean(1) - z["V|最后交易日 0.05 带"][j, :2]).max()))
        h0 = json.load(open(O283 / "calib.json"))[str(nb)]
        V, _, _ = F317.books(A, Z, w, wins[:2], perm, nb, 0.0, h0 * F317.MULT, nbk=(0, 2))
        z2 = np.load(P317 / f"book_h1617_{nb}_b0.npz")
        print(nb, "只：0.05 带 逐本最大差", mx, "bp；第 317 步规则 逐本最大差", float(np.abs(V - z2["V"][:2, :2]).max()), "bp", flush=True)


def solve():
    OUT.mkdir(parents=True, exist_ok=True)
    B = _budgets()
    print("额度", {k: round(v, 2) for k, v in B.items()})
    rows_w, rows_s, rows_cv, rows_th = [], [], [], []
    for nb in (100, 50):
        names, D = load(nb)
        K = len(names)
        # 每条规则自己（描述 + 自查 i）
        for k, nm in enumerate(names):
            st = stats(D, np.eye(K)[k])
            rows_s.append(dict(n=nb, rule=nm, ok20=feasible(st, B, 0.2), obj=objective(st), **{f"{p}_{a}": st[p][a] for p in PARTS for a in ("mean", "mean_x", "cvar", "cvar_x", "sd")}))
        print(nb, "只 第 308 步存的每日对冲 d 最大绝对值", max(float(np.abs(np.load(P308 / f"book_{p}_{nb}.npz")["V|每日对冲"]).max()) for p in PARTS), flush=True)
        ks, os_ = single(D, B, names)
        print(nb, "只：只选一条（余量 20%）→", names[ks] if ks is not None else "（没有规则过）", round(os_, 2), flush=True)
        # 自查 i：只许选一条时，线性规划 = 逐条判定。用"把 w 固定成单位向量"的 LP 可行性来比
        for k in range(K):
            Dk = {p: dict(D[p], V=D[p]["V"][:, [k]], Vx=D[p]["Vx"][:, [k]]) for p in PARTS}
            wk, val, stt = lp(Dk, B, 0.2)
            assert (stt == 0) == feasible(stats(D, np.eye(K)[k]), B, 0.2), (nb, names[k], stt)
        for margin in (0.1, 0.2, 0.3):
            w, val, stt = lp(D, B, margin)
            th_w, th, _ = lp(D, B, margin, theta=True)
            rows_th.append(dict(n=nb, margin=margin, theta_min=th, **{f"w|{names[k]}": th_w[k] for k in range(K)} if th_w is not None else {}))
            if w is None:
                print(nb, "只 余量", margin, "：线性规划不可行（status", stt, "）；尾部最多压到额度的", round(th, 3), "倍", flush=True)
                rows_w.append(dict(n=nb, margin=margin, status=stt, obj=np.nan, theta_min=th)); continue
            st = stats(D, w)
            assert abs(objective(st) - val) < 1e-6 * max(1, abs(val)), (objective(st), val)          # 自查 iii
            assert feasible({p: dict(s, cvar=s["cvar"] + 1e-4, cvar_x=s["cvar_x"] + 1e-4, mean=s["mean"] + 1e-4, mean_x=s["mean_x"] + 1e-4) for p, s in st.items()}, B, margin)
            r = dict(n=nb, margin=margin, status=stt, obj=val, theta_min=th, single=names[ks] if ks is not None else "", single_obj=os_)
            r.update({f"w|{names[k]}": w[k] for k in range(K)})
            r.update({f"{p}_{a}": st[p][a] for p in PARTS for a in ("mean", "mean_x", "cvar", "cvar_x", "sd")})
            # 2021 年以后按批重抽 ≥ 90%（不是线性的，解完再查）
            yr = D["late"]["win"]; uw = np.unique(yr); rb = np.random.default_rng(3122)
            v = D["late"]["V"] @ w
            ix = {u: np.where(yr == u)[0] for u in uw}
            r["late_p_batch"] = float(np.mean([(lambda a: a.mean() >= 0 and _cvar(a) >= -B["late"])(v[np.concatenate([ix[u] for u in rb.choice(uw, size=len(uw))])]) for _ in range(1000)]))
            rows_w.append(r)
            print(nb, "只 余量", margin, "：目标", round(val, 2), "（只选一条", round(os_, 2), "）权重", {names[k]: round(w[k], 3) for k in range(K) if w[k] > 1e-4}, "2021 后重抽", r["late_p_batch"], flush=True)
        # 按年留一交叉验证（2016–2020）
        years = sorted(set(D["h1617"]["yr"]) | set(D["early"]["yr"]))
        oos = {sel: {p: (np.full(len(D[p]["yr"]), np.nan), np.full(len(D[p]["yr"]), np.nan)) for p in TRAIN} for sel in ("搭配", "只选一条")}
        for y in years:
            mask = {p: D[p]["yr"] != y for p in TRAIN}
            test = {p: D[p]["yr"] == y for p in TRAIN}
            w, val, stt = lp(D, B, 0.2, mask)
            k1, o1 = single(D, B, names, 0.2, mask)
            w1 = np.eye(K)[k1] if k1 is not None else None
            rows_cv.append(dict(n=nb, fold=y, lp_status=stt, lp_obj_train=val, single=names[k1] if k1 is not None else "（没有）", single_obj_train=o1,
                                **({f"w|{names[k]}": w[k] for k in range(K)} if w is not None else {})))
            for sel, ww in (("搭配", w), ("只选一条", w1)):
                if ww is None:
                    continue
                for p in TRAIN:
                    t = test[p]
                    oos[sel][p][0][t] = D[p]["V"][t] @ ww
                    oos[sel][p][1][t] = D[p]["Vx"][t] @ ww
        for sel in oos:
            r = dict(n=nb, fold="样本外（拼起来）", single=sel)
            for p in TRAIN:
                v, vx = oos[sel][p]
                r.update({f"{p}_mean": v.mean(), f"{p}_mean_x": vx.mean(), f"{p}_cvar": _cvar(v), f"{p}_cvar_x": _cvar(vx)})
            r["obj_oos"] = sum(r[f"{p}_mean_x"] for p in TRAIN)
            r["missing_folds"] = int(sum(np.isnan(oos[sel][p][0]).sum() for p in TRAIN))     # 某折没有可行解时留空，判定作"没用"
            rows_cv.append(r)
        a, b_ = rows_cv[-2], rows_cv[-1]
        useful = a["missing_folds"] == 0 and b_["missing_folds"] == 0 and (a["obj_oos"] - b_["obj_oos"] > 1) and all(a[f"{p}_{m}"] >= b_[f"{p}_{m}"] - 1 for p in TRAIN for m in ("cvar", "cvar_x"))
        rows_cv.append(dict(n=nb, fold="判定", single=("搭配有用" if useful else "没用"), obj_oos=a["obj_oos"] - b_["obj_oos"]))
        print(nb, "只 交叉验证：搭配样本外目标", round(a["obj_oos"], 2), "只选一条", round(b_["obj_oos"], 2), "→", "搭配有用" if useful else "没用", flush=True)
    pd.DataFrame(rows_s).to_csv(OUT / "rules.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_w).to_csv(OUT / "lp.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_cv).to_csv(OUT / "cv.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows_th).to_csv(OUT / "theta.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    {"check": check, "solve": solve}[sys.argv[1]]()
