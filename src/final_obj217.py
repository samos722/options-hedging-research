"""第 217 步：call 按带教的新目标重评（研究日志"第 217 步登记"；用户 11-19："按新目标重评"）。
目标 = 平均多赚（省下的成本 + delta 盈亏，比"每日 delta｜收盘"）；风险改成约束：
  约束一 方向：每组"持仓 − δ"平均跟每日对冲的差 ≤ 0.5 个百分点（四组）；
  约束二 亏损：每个起息日的 711 只 = 一个组合，最差一批 ≥ −每日对冲每份的平均交易成本；
  约束三 稳：四组平均多赚都 ≥ 0，按起息年 6 档里至少 4 档 ≥ 0。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_obj217 run PART    # PART = early / late：每 N 天（随机相位）、止损线 → pnl_{part}_{name}.npz（p、dev、c，按名义本金）
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_obj217 check       # 自查：每 N 天 vs 第 201 步 table2、止损线 vs 第 199 / 200 / 204 步存的逐份损益
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 python -m src.final_obj217 judge       # 选参数、新判定、三层、敏感性、前沿 → select / judge / contract / industry / book / sens / frontier .csv
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import final_intraday178 as E
from .p3 import OUTD

assert not E.SPREAD, "要用第 178b 步的口径：S178_SPREAD=0"
PROD = "call"
OUT = OUTD / "final_obj217"
BASE = "每日 delta｜收盘"
NS = (2, 3, 4, 5, 6, 7, 10, 15, 20)
LS = ((0, "0⁺"), (0.1, "0.1"), (0.2, "0.2"), (0.5, "0.5"), (1, "1"), (2, "2"), (5, "5"), (10, "10"), (20, "20"), (50, "50"), (100, "100"), (200, "200"), (500, "500"))
L0 = 1e-6                                                                  # 0⁺ 同第 204 步
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
G711 = "711 只三组合起来"
YB = ["2021", "2022", "2023", "2024", "2025", "近 1 年"]
TH = dict(nd=0.5, cost_mult=1.0, years=4)                                  # 登记的门槛
SENS = [("约束一 0.25", dict(nd=0.25)), ("约束一 1", dict(nd=1.0)), ("约束二 × 0.5", dict(cost_mult=0.5)), ("约束二 × 2", dict(cost_mult=2.0)),
        ("约束三 3 / 6", dict(years=3)), ("约束三 5 / 6", dict(years=5))]
LASSO = OUTD / "final_lasso214" / "eval"                                    # 第 219、220 步设成 None：不做 LASSO
SKIP = ()                                                                    # 第 219、220 步设成 ("LMKW",)：扩的网格里不跑 LMKW（太慢）
DO_REG = True                                                                # 第 219、220 步设成 False：不做回归 + WW 带
F178 = ("delta 容忍带", "固定带宽", "股价容忍带", "WW 带", "Zakamouline 带", "LMKW 带 + 有限速度")
PRESET = ("WW γ1000｜收盘", "WW γ1000｜盘中", "LMKW η1000｜收盘", "LMKW η1000｜盘中", "每 30 分钟调到 delta｜盘中")


def new_rules():
    """这一步重跑的：规则名 → (族, 版本, kind, prm, intra, idle)。"""
    from .final_tplus201 import _phase
    H = {}
    for n in NS:
        H[f"每 {n} 天（随机相位）｜收盘"] = ("每 N 天（随机相位）", "收盘", "every_r", dict(n=n), False, 0)
    for ver, intra in (("收盘", False), ("盘中", True)):                       # 补登记 02:50：选到最宽一端的族往宽的一端扩
        for g in (1, 3):
            H[f"WW γ{g}｜{ver}"] = ("WW 带", ver, "ww", dict(ww_gamma=float(g)), intra, None)
            H[f"LMKW η{g}｜{ver}"] = ("LMKW 带 + 有限速度", ver, "lmkw", dict(eta=float(g)), intra, None)
        for g in (3, 10):
            H[f"Zakamouline γ{g}｜{ver}"] = ("Zakamouline 带", ver, "zak", dict(g=g), intra, None)
    for dd, fam in ((False, "止损线"), (True, "回撤止损")):              # 名字同第 199、200 步
        for L, lab in LS:
            for ver, intra in (("收盘", False), ("盘中", True)):
                H[f"{fam} {lab}bp｜{ver}"] = (fam, ver, "stop", dict(L=(L if L > 0 else L0) * 1e-4, dd=dd), intra, None)
    return H, _phase


def _grp(meta):
    k = meta.kind.astype(str).values
    s = meta["sample"].astype(str).values
    g = np.where(s == "另外249", "另外 249 只 1 月起息", np.where(k == "1 月起息", "711 1 月起息", np.where(k == "7 月起息", "711 7 月起息", "711 其余月份")))
    return g


def _meta(name, part):
    meta = pd.read_csv(OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
    f = (E.FI.OUT / f"intra_{name}.npz") if part == "late" else (E.ARR / f"intra_{name}_early.npz")
    idx = np.load(f)["idx"]
    return meta.iloc[idx].reset_index(drop=True)


def run(part, only=None):
    from . import final_eval as FE
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    H, _phase = new_rules()
    for name in E.SETS[PROD][part]:
        D = E.load(PROD, name, part)
        B, meta = D["B"], D["meta"]
        N = B["S"].shape[0]
        own = FE.own_ret(B)
        fp = OUT / f"pnl_{part}_{name}.npz"
        res = dict(np.load(fp)) if (only and fp.exists()) else {}
        res["_own"] = own.astype(np.float64)
        t0 = time.time()
        with torch.no_grad():
            o = E.pnl(D, "daily", {}, intra=False)
            res[BASE] = np.stack([o["p"].double().numpy(), o["dev"].double().numpy(), o["c"].double().numpy()])
            for h, (fam, ver, kind, prm, intra, idle) in H.items():
                if only and not any(h.startswith(o_) for o_ in only):
                    continue
                if any(h.startswith(s_) for s_ in SKIP):
                    continue
                p_ = dict(prm)
                if kind == "every_r":
                    p_["phase"] = _phase(prm["n"], name, N)
                kw = {} if idle is None else dict(idle=idle)
                o = E.pnl(D, kind, p_, intra=intra, **kw)
                res[h] = np.stack([o["p"].double().numpy(), o["dev"].double().numpy(), o["c"].double().numpy()])
                print(part, name, h, f"{time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(fp, **res)
        del D


# ─────────────────────────── 读逐份结果 ───────────────────────────
def _src178(part):
    """第 178b 步存的逐份损益（bp）+ 第 178b 步表里的持仓 − δ、斜率（按组）。"""
    P = {}
    for name in E.SETS[PROD][part]:
        z = np.load(E.OUT / f"pnl_{PROD}_{part}_{name}.npz")
        for h in z.files:
            P.setdefault(h, []).append(z[h].astype(np.float64) * 1e4)
    return {h: np.concatenate(v) for h, v in P.items() if len(v) == len(E.SETS[PROD][part])}


def _srclasso(part):
    P = {}
    if LASSO is None:
        return P
    for name in E.SETS[PROD][part]:
        z = np.load(LASSO / f"pnl_{PROD}_{part}_{name}.npz")
        for h in z.files:
            if h.startswith("LASSO"):
                P.setdefault(h, []).append(z[h].astype(np.float64) * 1e4)
    return {h: np.concatenate(v) for h, v in P.items()}


def _srcnew(part):
    P, DV, own = {}, {}, []
    for name in E.SETS[PROD][part]:
        z = np.load(OUT / f"pnl_{part}_{name}.npz")
        own.append(z["_own"])
        for h in z.files:
            if h != "_own":
                P.setdefault(h, []).append(z[h][0] * 1e4)
                DV.setdefault(h, []).append(z[h][1] * 100)
    return {h: np.concatenate(v) for h, v in P.items()}, {h: np.concatenate(v) for h, v in DV.items()}, np.concatenate(own)


def _tab_nd(part):
    """第 178b 步、第 214a 步表里的 持仓 − δ（%）和斜率，按组（早期只有一组）。"""
    rows = []
    for f in [E.OUT / f"table_{PROD}_{part}.csv"] + ([LASSO / f"table_{PROD}_{part}.csv"] if LASSO is not None else []):
        t = pd.read_csv(f, dtype={"sample": str})
        if part == "late":
            t["g"] = [("另外 249 只 1 月起息" if s == "另外249" else ("711 1 月起息" if k == "1 月起息" else ("711 7 月起息" if k == "7 月起息" else "711 其余月份")))
                      for s, k in zip(t["sample"], t.kind)]
        else:
            t["g"] = "早期"
        rows.append(t[["rule", "g", "n", "over_delta_pct", "slope", "cost"]])
    return pd.concat(rows).drop_duplicates(["rule", "g"]).set_index(["rule", "g"])


def load_all(part):
    meta = pd.concat([_meta(n, part) for n in E.SETS[PROD][part]], ignore_index=True)
    meta["g"] = _grp(meta) if part == "late" else "早期"
    P = _src178(part)
    P.update(_srclasso(part))
    Pn, DV, own = _srcnew(part)
    assert len(own) == len(meta)
    for h in Pn:
        if h != BASE:
            P[h] = Pn[h]
    d0 = float(np.abs(Pn[BASE] - P[BASE]).max())                           # 这一步重跑的每日对冲 = 第 178b 步存的
    assert d0 < 0.01, d0
    assert all(len(v) == len(meta) for v in P.values())
    T = _tab_nd(part)
    nd, sl = {}, {}
    groups = sorted(set(meta.g))
    for h in P:
        for g in groups:
            k = (meta.g == g).values
            if h in DV:
                nd[(h, g)] = float(DV[h][k].mean())
                ok = np.isfinite(own[k])
                sl[(h, g)] = float(np.polyfit(own[k][ok], P[h][k][ok], 1)[0])
            elif (h, g) in T.index:
                nd[(h, g)] = float(T.loc[(h, g)].over_delta_pct)
                sl[(h, g)] = float(T.loc[(h, g)].slope)
    return meta, P, nd, sl, own, T


def _family(h):
    H178 = E.hedgers()
    if h in H178:
        return H178[h]["family"], H178[h]["version"], H178[h]["base"]
    base, ver = h.split("｜")
    for pre, fam in (("WW γ", "WW 带"), ("Zakamouline γ", "Zakamouline 带"), ("LMKW η", "LMKW 带 + 有限速度")):
        if base.startswith(pre) and base[len(pre):].replace(".", "").isdigit():
            return fam, ver, base
    if h.startswith("LASSO"):
        return "LASSO 带", ver, base
    if h.startswith("每 ") and "随机相位" in h:
        return "每 N 天（随机相位）", ver, base
    if h.startswith("回撤止损"):
        return "回撤止损", ver, base
    if h.startswith("止损线"):
        return "止损线", ver, base
    return "其他", ver, base


def _param(base):
    """规则的参数（选参数时判断"在不在网格边上"用）：γ、η、H、h、α、N、L。0⁺ 当 0。"""
    import re
    m = re.search(r"(?:γ|η|H|h|α|每 |止损线 |回撤止损 )([\d.]+)", base.replace("0⁺", "0"))
    return float(m.group(1)) if m else np.nan


# ─────────────────────────── 判定 ───────────────────────────
def _year(w):
    w = str(w)
    return "近 1 年" if w >= "2025-10" else w[:4]


def stats_late(h, meta, P, nd, sl, base_cost, th=TH):
    b = P[BASE]
    d = P[h] - b
    m711 = (meta["sample"].astype(str) == "711").values
    r = dict(rule=h)
    for g in G4:
        k = (meta.g == g).values
        r[f"mean|{g}"] = float(d[k].mean())
        r[f"nd|{g}"] = nd.get((h, g), np.nan) - nd.get((BASE, g), np.nan)
        r[f"score|{g}"] = float((P[h][k].mean() - 1.5 * P[h][k].std()) - (b[k].mean() - 1.5 * b[k].std()))
        r[f"slope|{g}"] = sl.get((h, g), np.nan)
        r[f"slope0|{g}"] = sl.get((BASE, g), np.nan)
    r["mean711"] = float(d[m711].mean())
    W = pd.DataFrame(dict(w=meta.window.values[m711], d=d[m711], x=P[h][m711], b=b[m711])).groupby("w").mean()
    r.update(n_book=len(W), book_worst=float(W.d.min()), book_pos=float((W.d > 0).mean()), book_te=float(W.d.std()),          # book_te = 每批（规则 − 每日对冲）的标准差（跟踪误差）
             book_sd_rule=float(W.x.std()), book_sd_base=float(W.b.std()), book_sd_d=float(W.x.std() - W.b.std()))
    Y = pd.Series(d[m711]).groupby(pd.Series(meta.window.values[m711]).map(_year).values).mean().reindex(YB)
    r.update({f"year|{y}": float(Y[y]) for y in YB})
    r["years_pos"] = int((Y >= 0).sum())
    r["sd_diff711"] = float(P[h][m711].std() - b[m711].std())
    srt = lambda x: np.sort(x)[: max(1, int(0.05 * len(x)))].mean()
    r["cvar5_diff711"] = float(srt(P[h][m711]) - srt(b[m711]))
    r["better_share711"] = float((d[m711] > 0).mean())
    r.update(judge(r, base_cost, th))
    return r


def judge(r, base_cost, th=TH):
    c1 = all(abs(r[f"nd|{g}"]) <= th["nd"] + 1e-12 for g in G4)
    c2 = r["book_worst"] >= -th["cost_mult"] * base_cost
    c3 = all(r[f"mean|{g}"] >= 0 for g in G4) and r["years_pos"] >= th["years"]
    old1 = all(r[f"score|{g}"] > 0 for g in G4)
    old2 = all(abs(r[f"slope|{g}"]) <= abs(r[f"slope0|{g}"]) + 1e-9 for g in G4)
    return dict(c1=c1, c2=c2, c3=c3, new=bool(r["mean711"] > 0 and c1 and c2 and c3), old1=old1, old2=old2)


def _regbias(ml):
    """第 180 步回归目标比 BS δ 多拿多少（存续日平均 (目标 − 截过的 δ) × S，% 名义本金），按组；方法同独立核对 check217/c4_regbias.py。
    第 180 步表里的"持仓 − δ"是相对回归自己的目标量的，加上这一项才是相对 BS δ。"""
    from . import config as C
    out, gs = {}, []
    for name, short in (("call172_real", "real"), ("call172_fresh", "fresh")):
        idx = np.load(E.FI.OUT / f"intra_{name}.npz")["idx"]
        with np.load(OUTD / f"dl9_{name}.npz") as z:
            S = z["S"][idx].astype(np.float64); d = z["delta"][idx].astype(np.float64); m = z["mask"][idx].astype(np.float64)
        S = np.where(m > 0, S, 1.0)
        meta = _meta(name, "late")
        g = _grp(meta)
        with np.load(OUTD / "final_callb180" / f"targets_{short}.npz") as z:
            tg = {k: z[k][idx] for k in z.files}
        dc = np.clip(d, -C.DELTA_CAP, C.DELTA_CAP)
        for mth in ("Delta-only", "Delta-Vega-Vanna", "Delta-Vega-Gamma-Vanna", "Hull-White", "Relaxed Hull-White", "check_dx"):
            x = np.clip(np.nan_to_num(tg[mth].astype(np.float64)), -C.DELTA_CAP, C.DELTA_CAP)
            per = ((x - dc) * S * m).sum(1) / np.maximum(m.sum(1), 1) * 100
            for gg in set(g):
                out[(mth, gg)] = float(per[g == gg].mean())
    assert all(abs(v) < 1e-6 for (k_, g_), v in out.items() if k_ == "check_dx")
    pd.DataFrame([dict(method=k_, group=g_, bias_pct=v) for (k_, g_), v in out.items()]).to_csv(OUT / "regbias.csv", index=False, encoding="utf-8-sig")
    return out


def judge_all():
    OUT.mkdir(parents=True, exist_ok=True)
    me, Pe, nde, _, _, Te = load_all("early")
    ml, Pl, ndl, sll, own, Tl = load_all("late")
    # 每日对冲的平均成本（约束二的额度）
    m711 = (ml["sample"].astype(str) == "711").values
    cost_l = sum(Tl.loc[(BASE, g)].cost * Tl.loc[(BASE, g)].n for g in G4 if g != "另外 249 只 1 月起息") / sum(Tl.loc[(BASE, g)].n for g in G4 if g != "另外 249 只 1 月起息")
    cost_e = float(Te.loc[(BASE, "早期")].cost)
    # ── 早期样本选参数 ──
    be = Pe[BASE]
    rows = []
    for h in Pe:
        if h == BASE:
            continue
        fam, ver, base = _family(h)
        if fam not in F178 + ("每 N 天（随机相位）", "止损线", "回撤止损", "LASSO 带"):
            continue
        d = Pe[h] - be
        W = pd.Series(d).groupby(me.window.values).mean()
        ndd = nde.get((h, "早期"), np.nan) - nde.get((BASE, "早期"), np.nan)
        rows.append(dict(rule=h, family=fam, version=ver, base=base, mean_early=float(d.mean()), nd_early=ndd, worst_early=float(W.min()), n_book_early=len(W),
                         feas=bool(abs(ndd) <= TH["nd"] and W.min() >= -TH["cost_mult"] * cost_e)))
    S = pd.DataFrame(rows)
    S["selected"] = False
    S["edge"] = False
    S["param"] = S.base.map(_param)
    for (fam, ver), g in S.groupby(["family", "version"]):
        f = g[g.feas]
        if len(f):
            i = f.mean_early.idxmax()
            S.loc[i, "selected"] = True
            S.loc[i, "edge"] = S.loc[i, "param"] in (g.param.min(), g.param.max())
    S.to_csv(OUT / "select.csv", index=False, encoding="utf-8-sig")
    # ── 2021 年以后判定 ──
    judged = list(S[S.selected].rule) + [h for h in PRESET if h not in set(S[S.selected].rule)]
    J = pd.DataFrame([dict(stats_late(h, ml, Pl, ndl, sll, cost_l), family=_family(h)[0], version=_family(h)[1], selected=h in set(S[S.selected].rule)) for h in judged])
    J["cost_base711"] = cost_l
    J.to_csv(OUT / "judge.csv", index=False, encoding="utf-8-sig")
    # 全部网格（2021 年以后，描述 + 前沿）
    A = pd.DataFrame([dict(stats_late(h, ml, Pl, ndl, sll, cost_l), family=_family(h)[0], version=_family(h)[1]) for h in Pl if h != BASE and _family(h)[0] != "其他"])
    A.to_csv(OUT / "grid_late.csv", index=False, encoding="utf-8-sig")
    # 门槛敏感性
    sens = []
    for lab, ch in SENS:
        th = dict(TH, **ch)
        for _, r in J.iterrows():
            sens.append(dict(sens=lab, rule=r.rule, **judge(r.to_dict(), cost_l, th)))
    pd.DataFrame(sens).to_csv(OUT / "sens.csv", index=False, encoding="utf-8-sig")
    # ── 回归 + WW 带（只描述）：报告的逐份损益 + 第 180 步表的持仓 − δ ──
    if not DO_REG:
        return _levels(S, J, ml, Pl, m711, judged, cost_l, cost_e)
    R = np.load(OUTD / "final_report30c" / "pnl.npz")
    assert float(np.abs(R["每日 delta（基准）｜收盘"].astype(np.float64) - Pl[BASE]).max()) < 0.01
    T180 = pd.concat([pd.read_csv(OUTD / "final_callb180" / f"table_{n}.csv", dtype={"sample": str}) for n in ("call172_real", "call172_fresh")])
    T180 = T180[T180.variant == "主口径"]
    RB = _regbias(ml)                                                          # 核对第 1 条：回归目标 − BS δ（% 名义本金，按组）
    reg = []
    for k in R.files:
        if " + WW 带" in k and k.split("｜")[0].split(" + ")[0] in ("Delta-only", "Delta-Vega-Vanna", "Delta-Vega-Gamma-Vanna", "Hull-White", "Relaxed Hull-White"):
            Pr = dict(Pl)
            Pr[k] = R[k].astype(np.float64)
            ndr, slr = dict(ndl), dict(sll)
            rk = "B " + k.replace("｜每 30 分钟", "｜盘中")                        # 第 180 步表里的名字有前缀"B "
            for _, t in T180[T180.rule == rk].iterrows():
                g = "另外 249 只 1 月起息" if t["sample"] == "另外249" else ("711 1 月起息" if t.kind == "1 月起息" else ("711 7 月起息" if t.kind == "7 月起息" else "711 其余月份"))
                ndr[(k, g)], slr[(k, g)] = float(t.over_delta_pct) + RB[(k.split(" + ")[0], g)], float(t.slope)
            reg.append(dict(stats_late(k, ml, Pr, ndr, slr, cost_l), family="回归 + WW 带", version=k.split("｜")[1]))
    pd.DataFrame(reg).to_csv(OUT / "regression_desc.csv", index=False, encoding="utf-8-sig")
    return _levels(S, J, ml, Pl, m711, judged, cost_l, cost_e)


def _levels(S, J, ml, Pl, m711, judged, cost_l, cost_e):
    # ── 三层：单份、行业、组合（判定的规则） ──
    lab = pd.read_csv(OUTD / "final_split186" / "labels.csv", dtype={"code": str, "window": str, "sample": str})
    key = lambda d_: d_["sample"].astype(str) + "|" + d_.kind.astype(str) + "|" + d_.code.astype(str) + "|" + d_.window.astype(str)
    ind = pd.Series(lab["行业 6 类"].values, index=key(lab))
    ml_ind = ind.reindex(key(ml)).values
    assert pd.notna(ml_ind).all()
    IR, CR = [], []
    for h in judged:
        d = Pl[h] - Pl[BASE]
        for c in sorted(set(ml_ind)):
            k = m711 & (ml_ind == c)
            Wc = pd.Series(d[k]).groupby(ml.window.values[k]).mean()
            IR.append(dict(rule=h, industry=c, n=int(k.sum()), mean=float(d[k].mean()), worst_book=float(Wc.min()), book_pos=float((Wc > 0).mean())))
        x, b0 = Pl[h][m711], Pl[BASE][m711]
        CR.append(dict(rule=h, mean=float((x - b0).mean()), sd_diff=float(x.std() - b0.std()), better_share=float((x > b0).mean())))
    I = pd.DataFrame(IR)
    I.to_csv(OUT / "industry.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(CR).to_csv(OUT / "contract.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    print("每日对冲平均成本：2021 年以后 711 只三组 %.2f，早期 %.2f" % (cost_l, cost_e))
    print(S[S.selected][["family", "version", "base", "mean_early", "nd_early", "worst_early", "edge"]].round(2).to_string(index=False))
    print(S.groupby(["family", "version"]).feas.sum().to_string())
    cols = ["rule", "mean711"] + [f"mean|{g}" for g in G4] + ["book_worst", "book_pos", "years_pos", "c1", "c2", "c3", "new", "old1", "old2"]
    print(J[cols].round(1).to_string(index=False))


def check():
    """自查：每 N 天（随机相位）的 711 只三组合起来均值差 vs 第 201 步 table2；止损线 vs 第 199 / 200 / 204 步存的逐份损益。"""
    ml, Pl, ndl, sll, own, Tl = load_all("late")
    m711 = (ml["sample"].astype(str) == "711").values
    t2 = pd.read_csv(OUTD / "final_tplus201" / "table2_call.csv")
    t2 = t2[(t2.version == "随机相位") & (t2.group == G711)].set_index("N")
    rows = []
    for n in NS:
        h = f"每 {n} 天（随机相位）｜收盘"
        if n not in t2.index:                                                    # 第 201 步没有 N = 6
            continue
        rows.append(dict(check=f"{h} 均值差 vs 第 201 步", value=float((Pl[h] - Pl[BASE])[m711].mean() - t2.loc[n].d_mean)))
    for s_ in ("199", "200"):
        z = np.load(OUTD / f"final_stop{s_}" / "pnl_call_late.npz", allow_pickle=True)
        for k in z.files:
            if k.startswith("止损") or k.startswith("回撤"):
                mine = k.replace("｜每 30 分钟", "｜盘中")
                if mine not in Pl:
                    continue
                v = z[k].astype(np.float64)                                        # 第 199、200 步存的是 bp
                if len(v) == len(Pl[mine]):
                    rows.append(dict(check=f"{k} vs 第 {s_} 步（逐份最大差，bp）", value=float(np.abs(v - Pl[mine]).max())))
    K = pd.DataFrame(rows)
    K.to_csv(OUT / "check.csv", index=False, encoding="utf-8-sig")
    print(K.to_string(index=False))


def extra():
    """补登记二（看了结果以后加的描述）：组合大小（每批随机抽 n 只）、涨跌两半。→ booksize.csv、updown.csv"""
    ml, Pl, ndl, sll, own, Tl = load_all("late")
    J = pd.read_csv(OUT / "judge.csv")
    cost_l = float(J.cost_base711.iloc[0])
    rules = list(J[J.new].rule) + [f"每 {n} 天（随机相位）｜收盘" for n in NS]
    rules = list(dict.fromkeys(rules))
    m711 = (ml["sample"].astype(str) == "711").values
    w = ml.window.values
    rng = np.random.default_rng(217)
    rows = []
    for h in rules:
        d = (Pl[h] - Pl[BASE])
        for n in (10, 30, 100, 300, 711):
            vals = []
            for wv in sorted(set(w[m711])):
                idx = np.where(m711 & (w == wv))[0]
                if n >= len(idx):
                    vals.append(d[idx].mean())
                    continue
                draws = np.array([d[rng.choice(idx, n, replace=False)].mean() for _ in range(200)])
                vals.extend(draws)
            v = np.asarray(vals)
            rows.append(dict(rule=h, n=n, mean=float(v.mean()), sd=float(v.std()), q05=float(np.quantile(v, 0.05)), worst=float(v.min()),
                             share_below=float((v < -cost_l).mean()), share_neg=float((v < 0).mean())))
    pd.DataFrame(rows).to_csv(OUT / "booksize.csv", index=False, encoding="utf-8-sig")
    U = []
    for h in rules:
        d = (Pl[h] - Pl[BASE])
        for half, k in (("上涨", m711 & (own > 0)), ("下跌", m711 & (own <= 0))):
            U.append(dict(rule=h, half=half, n=int(k.sum()), mean=float(d[k].mean())))
    pd.DataFrame(U).to_csv(OUT / "updown.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(1).to_string(index=False))
    print(pd.DataFrame(U).round(1).to_string(index=False))



def seeds():
    """核对第 2 条：每 N 天（N = 10、15、20）的相位换 8 个种子重跑 2021 年以后，看约束二、新判定过几个。→ seeds.csv"""
    from . import final_eval as FE
    torch.set_num_threads(4)
    ml, Pl, ndl, sll, own, Tl = load_all("late")
    cost_l = float(pd.read_csv(OUT / "judge.csv").cost_base711.iloc[0])
    acc = {}
    for name in E.SETS[PROD]["late"]:
        D = E.load(PROD, name, "late")
        N_ = D["B"]["S"].shape[0]
        with torch.no_grad():
            for n in (10, 15, 20):
                for sd in range(8):
                    ph = np.random.default_rng([n, sd, 217]).integers(0, n, size=N_)
                    o = E.pnl(D, "every_r", dict(n=n, phase=ph), intra=False, idle=0)
                    acc.setdefault((n, sd), dict(p=[], dev=[]))
                    acc[(n, sd)]["p"].append(o["p"].double().numpy() * 1e4); acc[(n, sd)]["dev"].append(o["dev"].double().numpy() * 100)
                print(name, n, flush=True)
        del D
    rows = []
    for (n, sd), v in acc.items():
        h = f"每 {n} 天（种子 {sd}）｜收盘"
        P2 = dict(Pl); P2[h] = np.concatenate(v["p"])
        nd2 = dict(ndl)
        dv = np.concatenate(v["dev"])
        for g in G4:
            nd2[(h, g)] = float(dv[(ml.g == g).values].mean())
        r = stats_late(h, ml, P2, nd2, sll, cost_l)
        rows.append(dict(n=n, seed=sd, **{k: r[k] for k in ("mean711", "book_worst", "years_pos", "c1", "c2", "c3", "new")}))
    for n in (10, 15, 20):
        r = stats_late(f"每 {n} 天（随机相位）｜收盘", ml, Pl, ndl, sll, cost_l)
        rows.append(dict(n=n, seed="原", **{k: r[k] for k in ("mean711", "book_worst", "years_pos", "c1", "c2", "c3", "new")}))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "seeds.csv", index=False, encoding="utf-8-sig")
    print(T.round(1).to_string(index=False))
    print(T.groupby("n")[["c2", "new"]].sum())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else None)
    elif cmd == "judge":
        judge_all()
    elif cmd == "check":
        check()
    elif cmd == "extra":
        extra()
    elif cmd == "seeds":
        seeds()
