# -*- coding: utf-8 -*-
"""第 308 步（研究日志"第 308 步登记"）：每天只调偏离最大的几只。
每天调的只数固定（预算 = 当天在场份数 ÷ N，跟每 N 天错开调同样多），挑当天偏离最大的调回 δ；跟每 N 天错开调在同一个按日历的整本账模拟器里配对比。
模拟器照 final_book283d.simulate_cal 的写法（不改原文件），加三种规则：
    every：每 N 天错开（每本账每份合约自己的相位，同引擎 every_r：计划日被涨跌停挡住就接着调）
    topk ：每天预算 b += 在场份数 / N，调 floor(b) 只偏离最大的（偏离按金额 |q − δ|·S 或 |q − δ|）
    band ：只在每周最后一个交易日查 |q − δ| > 0.05（同 final_book283d 的 band）
每种都可以另加"每周最后一个交易日 |q − δ| > H 调回"（同引擎 band_close）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book308 check
    同上（2013–2015 要另加 S289_DATA_DIR=/Users/yrx/GitHub/my_repo/cms/data_ext）-m src.final_book308 run <part> <nb>
    同上 -m src.final_book308 summary
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import final_core as FC
from . import final_book283d as D283
from .final_book283 import OUT as O283, _cost
from .final_wk257 import last_days
from .p3 import OUTD

OUT = OUTD / "final_book308"
O292 = OUTD / "final_book292"
PARTS = ("h1315", "h1617", "early", "late")
NS = (10, 15, 20)
H = 0.075
KEYS = D283.KEYS
BUD_FILE = OUTD.parents[2] / "report_simple" / "budget.csv"     # outputs/report_simple/budget.csv（用户 11-21 定的每段额度）
SEED_PH = 9000


def specs():
    """(标签, 规则, N, 量法, 加不加 H)。T 族 12 格是这一步的试验；E 族、band、每日对冲是对照。"""
    out = [("每日对冲", "daily", None, None, False), ("最后交易日 0.05 带", "band", None, None, False)]
    for n in NS:
        for hb in (False, True):
            sfx = " + 0.075" if hb else ""
            out.append((f"E{n}{sfx}", "every", n, None, hb))
            out.append((f"T{n} 按金额{sfx}", "topk", n, "money", hb))
            out.append((f"T{n} 按δ{sfx}", "topk", n, "delta", hb))
    return out


def simulate(A, Z, idx, rule, n=None, meas=None, hb=False, ph=None, rec=None):
    """按日历推进（同 final_book283d.simulate_cal 的 daily / band 部分，逐行照抄），加 every、topk 和 H。
    idx：(B, n) 合约下标；ph：(B, n) 相位（every 用）；rec：给一个 dict 就记下自查和诊断用的量。返回 P、Px、ntr。"""
    cap = C.DELTA_CAP
    S, dl, sd, adv, lim, roll, m, mk, drop = (A[k][idx] for k in KEYS)
    dm = Z["dm"][idx]; cal = Z["cal"]
    Bn, nb, T = S.shape
    live = m > 0
    life = live.sum(2)
    assert (live == (np.arange(T)[None, None, :] < life[..., None])).all(), "存续的列不是开头连续的一段"
    ci = np.where(dm > 0, np.searchsorted(cal, np.where(dm > 0, dm, cal[0])), -1)
    assert (cal[ci[live]] == dm[live]).all(), "有日期不在日历上"
    cmin, cmax = int(ci[live].min()), int(ci[live].max())
    rows = np.arange(Bn)[:, None]; cols = np.arange(nb)[None, :]
    ptr = np.zeros((Bn, nb), np.int64)
    qin = np.zeros((Bn, nb))
    P = np.zeros((Bn, nb)); Px = np.zeros((Bn, nb)); ntr = np.zeros((Bn, nb))
    pend = np.zeros((Bn, nb), bool)
    bud = np.zeros(Bn)
    last = np.zeros((Bn, nb), np.int64); gap = np.zeros((Bn, nb), np.int64)
    for c in range(cmin, cmax + 1):
        t = np.minimum(ptr, T - 1)
        act = (ptr < life) & (ci[rows, cols, t] == c)
        if not act.any():
            continue
        g = lambda Xa: Xa[rows, cols, t]
        tgt = np.clip(g(dl), -cap, cap)
        St = g(S)
        rl, lm = g(roll), g(lim)
        if rule == "daily":
            go = act.copy()
        elif rule == "band":
            go = act & g(mk) & (np.abs(qin - tgt) > 0.05)
        elif rule == "every":
            due = (((t + ph) % n) == 0) | pend
            go = act & due
        elif rule == "topk":
            pool = act & (t > 0) & (rl <= 0)
            bud = bud + pool.sum(1) / n
            k = np.floor(bud + 1e-9).astype(np.int64)
            bud = bud - k
            dev = np.abs(qin - tgt) * (St if meas == "money" else 1.0)
            blocked = ((lm > 0) & (tgt > qin)) | ((lm < 0) & (tgt < qin))
            cand = pool & ~blocked & (np.abs(qin - tgt) > 0)
            score = np.where(cand, dev, -np.inf)
            order = np.argsort(-score, axis=1, kind="stable")
            rank = np.empty_like(order); np.put_along_axis(rank, order, np.arange(nb)[None, :].repeat(Bn, 0), axis=1)
            go = cand & (rank < k[:, None])
            if rec is not None:
                rec["max_over"] = max(rec.get("max_over", 0), int((go.sum(1) - k).max()))
                rec["bad_cand"] = rec.get("bad_cand", 0) + int((go & ((t == 0) | (rl > 0) | blocked)).sum())
                rec["k_sum"] = rec.get("k_sum", 0) + int(k.sum()); rec["go_sum"] = rec.get("go_sum", 0) + int(go.sum())
        else:
            raise ValueError(rule)
        q = np.where(go, tgt, qin)
        if hb:
            q = np.where(act & g(mk) & (np.abs(q - tgt) > H), tgt, q)
        q = np.where(rl > 0, tgt, q)
        q = np.where(t == 0, tgt, q)
        q = np.clip(q, -cap, cap)
        if FC.LIMITS:
            q = np.where(lm > 0, np.minimum(q, qin), q)
            q = np.where(lm < 0, np.maximum(q, qin), q)
        q = np.where(act, q, qin)
        if rule == "every":
            pend = np.where(act & (t > 0), due & (q != tgt), pend)
        tr = q - qin
        did = (tr != 0) & act
        ntr += did
        gap = np.where(act, np.maximum(gap, t - last), gap)
        last = np.where(did, t, last)
        cst = _cost(tr, St, g(sd), g(adv)) * act
        Sp = S[rows, cols, np.maximum(t - 1, 0)]
        hed = np.where(t > 0, qin * (St - Sp) - C.R * FC.DT * qin * Sp, 0.0)
        gg = hed * act - cst
        P += gg
        Px += np.where(g(drop), 0.0, gg)
        qin = q
        ptr = ptr + act
    assert (ptr == life).all()
    if rec is not None:
        rec["gap"] = gap
    return P, Px, ntr


def _load(part):
    if part == "h1315":
        A = dict(np.load(O292 / "arr_h1315.npz", allow_pickle=True))
        Z = dict(np.load(O292 / "cal_h1315.npz"))
        return A, Z
    A = dict(np.load(O283 / f"arr_{part}.npz", allow_pickle=True))
    Z = dict(np.load(O283 / f"cal_{part}.npz"))
    return A, Z


def _perm(part, w, wins):
    if part == "h1315":
        from . import final_pre289 as P9
        return P9._perm(w, wins)
    from .final_hol253 import _perm as pm
    return pm(part, w, wins)


def check():
    """自查 1：daily、band 跟 final_book283d.simulate_cal 逐份一样；自查 2：E(N) + 0.075 跟引擎 every_r + band_close 逐份一样；自查 3：T 的只数、候选。"""
    import torch
    from . import final_intraday178 as E
    from .final_hol253 import date_mat
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    part = "late"
    A, Z = _load(part)
    w = A["window"].astype(str)
    wins = sorted(set(w))
    perm = _perm(part, w, wins)
    for wv in wins[:3]:
        idx = np.where(w == wv)[0][perm[wv][:40, :50]]
        for rule in ("daily", "band"):
            P0, Px0, n0 = D283.simulate_cal(A, Z, idx, rule)
            P1, Px1, n1 = simulate(A, Z, idx, rule)
            rows.append(dict(check=f"自查 1 {wv} {rule}：新函数 vs final_book283d（P、Px 逐份最大差，bp；次数差）",
                             value=max(np.abs(P1 - P0).max(), np.abs(Px1 - Px0).max()) * 1e4, ntr_diff=float(np.abs(n1 - n0).max())))
    # 自查 2：引擎（第一组合约 = arr 的开头几行，同 final_book283.prep 的顺序）
    name = E.SETS["call"][part][0]
    D = E.load("call", name, part)
    keep = (D["meta"]["sample"].astype(str) == "711").values
    nk = int(keep.sum())
    dm = date_mat(D, part, keep)
    L = last_days()
    live = D["B"]["mask"].numpy() > 0
    mk = torch.from_numpy(np.isin(dm, L) & live)
    assert (np.isin(dm, L) & live)[keep].sum() == A["mk"][:nk].sum(), "最后交易日的标记跟 arr 对不上"
    rs = np.random.default_rng(1)
    for n in NS:
        phk = rs.integers(0, n, size=nk)
        ph_all = np.zeros(len(keep), np.int64); ph_all[keep] = phk
        with torch.no_grad():
            g0 = E.pnl(D, "daily", {}, intra=False)["p"].double().numpy()[keep]
            for hb in (False, True):
                o = E.pnl(D, "every_r", dict(n=n, phase=torch.from_numpy(ph_all)), intra=False, idle=0,
                          **(dict(band_close=(mk, H)) if hb else {}))
                de = (o["p"].double().numpy()[keep] - g0) * 1e4
                ne = o["ntr"].double().numpy()[keep]
                idx = np.arange(nk)[None, :]
                Pd, _, _ = simulate(A, Z, idx, "daily")
                Pe, _, nsim = simulate(A, Z, idx, "every", n=n, hb=hb, ph=phk[None, :])
                ds = ((Pe - Pd) * 1e4)[0]
                rows.append(dict(check=f"自查 2 {name} E{n}{' + 0.075' if hb else ''}：新函数 vs 引擎 every_r（逐份 d 最大差，bp；次数差）",
                                 value=float(np.abs(ds - de).max()), ntr_diff=float(np.abs(nsim[0] - ne).max())))
    # 自查 3
    for wv in wins[:3]:
        idx = np.where(w == wv)[0][perm[wv][:40, :50]]
        for n in NS:
            for meas in ("money", "delta"):
                rec = {}
                simulate(A, Z, idx, "topk", n=n, meas=meas, rec=rec)
                rows.append(dict(check=f"自查 3 {wv} T{n} {meas}：一天调的只数超过 k 的最大值 / 候选里出现起息、到期、被挡住的次数 / 实际调的 ÷ 预算",
                                 value=float(rec["max_over"]), ntr_diff=float(rec["bad_cand"]), extra=rec["go_sum"] / max(rec["k_sum"], 1)))
    K = pd.DataFrame(rows)
    K.to_csv(OUT / "check.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300); pd.set_option("display.max_colwidth", 120)
    print(K.to_string(index=False))


def run(part, nb):
    OUT.mkdir(parents=True, exist_ok=True)
    A, Z = _load(part)
    w = A["window"].astype(str)
    wins = sorted(set(w))
    perm = _perm(part, w, wins)
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = simulate(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    c0 = A["c0"]
    res = {}
    for lab, rule, n, meas, hb in specs():
        V, Vx, Tr, Gm, C0 = [], [], [], [], []
        for j, wv in enumerate(wins):
            idx = np.where(w == wv)[0][perm[wv][:, :nb]]
            ph = None
            if rule == "every":
                ph = np.random.default_rng([SEED_PH, n, j]).integers(0, n, size=idx.shape)
            rec = {}
            P, Px, ntr = simulate(A, Z, idx, rule, n=n, meas=meas, hb=hb, ph=ph, rec=rec)
            V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
            Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
            Gm.append(rec["gap"].ravel())
            C0.append((c0[idx] * 1e4).mean(1))
        res[lab] = dict(V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), gap_med=np.median(np.concatenate(Gm)), gap_p95=np.quantile(np.concatenate(Gm), 0.95),
                        C0=np.array(C0))
        print(part, nb, lab, round(float(res[lab]["V"].mean()), 2), round(float(res[lab]["Tr"].mean()), 1), round(time.time() - t0), "s", flush=True)
    np.savez_compressed(OUT / f"book_{part}_{nb}.npz", wins=np.array(wins),
                        **{f"{k}|{lab}": v for lab, r in res.items() for k, v in r.items()})


def _cvar(v):
    q = np.quantile(v, 0.05)
    return v[v <= q].mean(), q


def _year(wv):
    return 2025 if wv == "last1y" else int(wv[:4])


def summary():
    B = pd.read_csv(BUD_FILE).set_index("part").budget.to_dict()
    # 2013–2015 年的额度：同 report/simple_book_calc.py 的算法（这一段随机 50 只的账每日对冲一年的成本，同一段所有账同一条线）
    z50 = np.load(OUT / "book_h1315_50.npz")
    B["h1315"] = float(z50["C0|每日对冲"].mean())
    rows, prs = [], []
    for part in PARTS:
        for nb in (50, 100):
            z = np.load(OUT / f"book_{part}_{nb}.npz")
            wins = [str(x) for x in z["wins"]]
            yr = np.array([_year(x) for x in wins])
            uy = np.unique(yr)
            for lab, rule, n, meas, hb in specs():
                V, Vx, Tr = z[f"V|{lab}"], z[f"Vx|{lab}"], z[f"Tr|{lab}"]
                v, vx = V.ravel(), Vx.ravel()
                cv, q05 = _cvar(v)
                cvx, q05x = _cvar(vx)
                bud = B[part]
                okf = lambda a: (a.mean() >= 0) and (_cvar(a)[0] >= -bud)
                rb = np.random.default_rng(3080)
                r = dict(part=part, n=nb, rule=lab, fam=rule, N=n, meas=meas, H=hb, budget=bud, mean=v.mean(), sd=v.std(), q05=q05, cvar05=cv,
                         mean_x=vx.mean(), q05_x=q05x, cvar05_x=cvx, tr=Tr.mean(), gap_med=float(z[f"gap_med|{lab}"]), gap_p95=float(z[f"gap_p95|{lab}"]),
                         p_batch=np.mean([okf(V[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(1000)]),
                         p_year=np.mean([okf(V[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(1000)]))
                xpart = part in ("early", "late")
                r["ok"] = bool((r["mean"] >= 0) and (cv >= -bud) and ((not xpart) or ((r["mean_x"] >= 0) and (cvx >= -bud))))
                r["ok_q415"] = bool((r["mean"] >= 0) and (q05 >= -41.5) and ((not xpart) or ((r["mean_x"] >= 0) and (q05x >= -41.5))))
                rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    # 配对：T − E（同 N、同 H、同一批账；逐本账相减）
    for part in PARTS:
        for nb in (50, 100):
            z = np.load(OUT / f"book_{part}_{nb}.npz")
            for n in NS:
                for hb in (False, True):
                    sfx = " + 0.075" if hb else ""
                    e = z[f"V|E{n}{sfx}"].ravel()
                    for meas, mn in (("money", "按金额"), ("delta", "按δ")):
                        tlab = f"T{n} {mn}{sfx}"
                        t_ = z[f"V|{tlab}"].ravel()
                        dif = t_ - e
                        prs.append(dict(part=part, n=nb, N=n, H=hb, meas=meas, d_mean=dif.mean(), d_mean_se=dif.std() / np.sqrt(len(dif)),
                                        d_cvar=_cvar(t_)[0] - _cvar(e)[0], d_q05=_cvar(t_)[1] - _cvar(e)[1],
                                        d_tr=z[f"Tr|{tlab}"].mean() - z[f"Tr|E{n}{sfx}"].mean(), corr=np.corrcoef(t_, e)[0, 1]))
    Pr = pd.DataFrame(prs)
    Pr.to_csv(OUT / "paired.csv", index=False, encoding="utf-8-sig")
    # 按登记读配对
    verdict = []
    for (nb, n, hb, meas), g in Pr.groupby(["n", "N", "H", "meas"]):
        g = g.set_index("part").loc[list(PARTS)]
        better = (g.d_mean >= -1).all() and (g.d_cvar >= -1).all() and (g.d_mean > 0).sum() >= 3
        worse = (g.d_mean < -1).sum() >= 3
        verdict.append(dict(n=nb, N=n, H=hb, meas=meas, verdict="挑偏离最大的更好" if better else ("挑偏离大的反而少赚" if worse else "互有胜负"),
                            **{f"d_mean_{p}": g.loc[p, "d_mean"] for p in PARTS}, **{f"d_cvar_{p}": g.loc[p, "d_cvar"] for p in PARTS},
                            **{f"d_tr_{p}": g.loc[p, "d_tr"] for p in PARTS}))
    Vd = pd.DataFrame(verdict)
    Vd.to_csv(OUT / "verdict.csv", index=False, encoding="utf-8-sig")
    # 选法：T 族，2016–2017、2018–2020 两段都过的格子里，两段平均之和最大
    W_ = S.pivot_table(index=["n", "rule", "fam"], columns="part", values=["mean", "cvar05", "ok", "p_batch", "p_year", "tr"], aggfunc="first")
    W_.columns = [f"{a}_{b}" for a, b in W_.columns]
    W_ = W_.reset_index()
    W_["ok_all4"] = W_[[f"ok_{p}" for p in PARTS]].all(1) & (W_.p_batch_late >= 0.9)
    W_.to_csv(OUT / "wide.csv", index=False, encoding="utf-8-sig")
    pick = []
    for nb in (50, 100):
        c = W_[(W_.n == nb) & (W_.fam == "topk") & W_.ok_h1617.astype(bool) & W_.ok_early.astype(bool)]
        if len(c):
            pk = c.assign(s=c.mean_h1617 + c.mean_early).sort_values("s").iloc[-1]
            pick.append(dict(n=nb, pick=pk.rule, **{k: pk[k] for k in W_.columns if k not in ("n", "rule", "fam")}))
        else:
            pick.append(dict(n=nb, pick="（T 族没有格子两段都过）"))
    Pk = pd.DataFrame(pick)
    Pk.to_csv(OUT / "pick.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 400); pd.set_option("display.max_rows", 300)
    print("额度", {k: round(v, 2) for k, v in B.items()})
    cols = ["n", "rule"] + [f"{a}_{p}" for p in PARTS for a in ("mean", "cvar05", "ok")] + ["tr_late", "p_batch_late", "p_year_late", "ok_all4"]
    print(W_[cols].round(1).to_string(index=False))
    print(Vd.round(1).to_string(index=False))
    print(Pk.round(1).to_string(index=False))
    print(S[["part", "n", "rule", "tr", "gap_med", "gap_p95"]].round(1).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check()
    elif cmd == "run":
        run(sys.argv[2], int(sys.argv[3]))
    else:
        summary()
