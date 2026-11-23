# -*- coding: utf-8 -*-
"""第 232 步：固定打平比例、再让平均 PnL 最大（研究日志"第 232 步登记"）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_fix232 run
→ p3/final_fix232/grid_{part}.csv（每条规则 × n 的打平比例、平均）、select.csv（每个 n、p* 早期选出的和样本外表现）
"""
import sys

import numpy as np
import pandas as pd

from . import final_book227 as B7
from . import final_obj217 as O
from .p3 import OUTD

OUT = OUTD / "final_fix232"
NS = (10, 20, 30, 50, 100, 200, 300, 711)
PSTAR = (0.80, 0.90, 0.95)
DAILY = "每日对冲"
DRAWS = 500


def _part(part, rules=None):
    """一段样本：711 只的 d（规则 − 每日对冲）、批次、方向约束需要的持仓 − δ 差。"""
    if part == "h1617":
        O.LASSO = None
    ml, Pl, nd, sl, own, T = O.load_all(part)
    k = (ml["sample"].astype(str) == "711").values
    rules = rules or sorted(set(Pl) - {O.BASE})
    rules = [h for h in rules if h in Pl and _keep(h)]
    X = np.column_stack([np.zeros(k.sum())] + [(Pl[h] - Pl[O.BASE])[k] for h in rules])
    names = [DAILY] + rules
    g = "早期" if part != "late" else None
    if part == "late":
        gs = sorted({gg for (_, gg) in nd})
        dev = {h: max(abs(nd[(h, gg)] - nd[(O.BASE, gg)]) for gg in gs if (h, gg) in nd) for h in rules if any((h, gg) in nd for gg in gs)}
    else:
        dev = {h: abs(nd[(h, g)] - nd[(O.BASE, g)]) for h in rules if (h, g) in nd}
    meta = ml[k].reset_index(drop=True)
    return dict(X=X, names=names, w=meta.window.astype(str).values, wins=B7._order(meta), dev=dev)


def _keep(h):
    """按核对改：候选只要登记里列的族——去掉第 178b 步的对照规则（调到带边、WW 带 + MMS 速度、出 WW 带调回 δ）和相位 0 的每 N 天（第 217 步登记"不用"）。"""
    if any(k in h for k in ("调到带边", "MMS", "出 WW 带")):
        return False
    if h.startswith("每 ") and "天" in h and "随机相位" not in h:
        return False
    return True


def grid(P, seed):
    """所有规则共用同一组随机排列：每个 n 的打平比例、平均、5% 分位。"""
    rng = np.random.default_rng(seed)
    X, w = P["X"], P["w"]
    out = {n: [] for n in NS}
    mm = []
    for wv in P["wins"]:
        ii = np.where(w == wv)[0]
        x = X[ii]
        mm.append(x.mean(0))
        perm = np.argsort(rng.random((DRAWS, len(ii))), axis=1)
        for n in NS:
            if n >= len(ii):
                out[n].append(np.repeat(x.mean(0, keepdims=True), DRAWS, axis=0))
                continue
            W = np.zeros((DRAWS, len(ii)))
            np.put_along_axis(W, perm[:, :n], 1.0 / n, axis=1)
            out[n].append(W @ x)
    rows = []
    for n in NS:
        V = np.concatenate(out[n])
        pe, mu, q = (V >= 0).mean(0), V.mean(0), np.quantile(V, 0.05, axis=0)
        ex = np.mean(mm, axis=0)                                               # 按核对改：选的时候用精确的平均（各月平均的平均 = 抽样平均的期望），不用抽样平均
        for j, h in enumerate(P["names"]):
            rows.append(dict(rule=h, n=n, p_even=float(pe[j]), mean=float(ex[j]), mean_sim=float(mu[j]), q05=float(q[j]),
                             dev=P["dev"].get(h, np.nan) if h != DAILY else 0.0))
    return pd.DataFrame(rows)


def choose(G, n, ps, nd_max=0.5):
    g = G[(G.n == n) & (G.p_even >= ps) & (G.dev <= nd_max)]
    return g.loc[g["mean"].idxmax(), "rule"] if len(g) else DAILY


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    E = _part("early")
    GE = grid(E, 232)
    GE.to_csv(OUT / "grid_early.csv", index=False, encoding="utf-8-sig")
    L = _part("late")
    GL = grid(L, 2320)
    GL.to_csv(OUT / "grid_late.csv", index=False, encoding="utf-8-sig")
    print("early / late 规则数", len(E["names"]), len(L["names"]), flush=True)
    picks = sorted({choose(GE, n, ps) for n in NS for ps in PSTAR} | {choose(GL, n, ps) for n in NS for ps in PSTAR})
    H = _part("h1617", [h for h in picks if h != DAILY])
    GH = grid(H, 2321)
    GH.to_csv(OUT / "grid_h1617.csv", index=False, encoding="utf-8-sig")
    have_h = set(H["names"])
    rows = []
    for ps in PSTAR:
        for n in NS:
            h = choose(GE, n, ps)
            r = dict(p_star=ps, n=n, chosen=h)
            for nm, G in (("early", GE), ("late", GL), ("h1617", GH)):
                if nm == "h1617" and h not in have_h:
                    r.update({f"{nm}_p": np.nan, f"{nm}_mean": np.nan})
                    continue
                x = G[(G.rule == h) & (G.n == n)].iloc[0]
                r.update({f"{nm}_p": x.p_even, f"{nm}_mean": x["mean"], f"{nm}_q05": x.q05, f"{nm}_dev": x.dev})
            r["late_chosen"] = choose(GL, n, ps)                                   # 对照：如果在 2021 年以后选
            xl = GL[(GL.rule == r["late_chosen"]) & (GL.n == n)].iloc[0]
            r["late_chosen_p"], r["late_chosen_mean"] = xl.p_even, xl["mean"]
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "select.csv", index=False, encoding="utf-8-sig")
    print("2016–2017 缺的规则：", sorted(set(picks) - have_h - {DAILY}))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.max_colwidth", 40)
    print(S.round(3).to_string(index=False))


NS2 = (10, 20, 30, 50, 60, 80, 100, 200, 300, 711)


def run2():
    """第 233 步：2016–2017、2018–2020 两段的打平比例都 ≥ p*、方向约束都过，选两段合起来（按份数加权）平均最大的；2021 年以后检验。"""
    global NS
    NS = NS2
    OUT.mkdir(parents=True, exist_ok=True)
    E, L = _part("early"), _part("late")
    H = _part("h1617", [h for h in E["names"] if h != DAILY])
    common = [h for h in E["names"] if h in set(H["names"]) and h in set(L["names"]) and not h.startswith("LASSO")]
    print("候选（三段都有、去掉 LASSO）：", len(common), flush=True)
    G = {}
    for nm, P_, sd in (("early", E, 233), ("late", L, 2330), ("h1617", H, 2331)):
        g = grid(P_, sd)
        G[nm] = g[g.rule.isin(common)].reset_index(drop=True)
        G[nm].to_csv(OUT / f"grid2_{nm}.csv", index=False, encoding="utf-8-sig")
    wE, wH = len(E["X"]), len(H["X"])
    rows = []
    for ps in PSTAR:
        for n in NS2:
            e = G["early"][G["early"].n == n].set_index("rule")
            h = G["h1617"][G["h1617"].n == n].set_index("rule")
            l = G["late"][G["late"].n == n].set_index("rule")
            ok = (e.p_even >= ps) & (h.reindex(e.index).p_even >= ps) & (e.dev <= 0.5) & (h.reindex(e.index).dev <= 0.5)
            pooled = (e["mean"] * wE + h.reindex(e.index)["mean"] * wH) / (wE + wH)
            pick = pooled[ok].idxmax() if ok.any() else DAILY
            one = choose(G["early"], n, ps)                                         # 对照：第 232 步的只按 2018–2020 选
            r = dict(p_star=ps, n=n, chosen=pick, n_feasible=int(ok.sum()), early_p=e.p_even[pick], h1617_p=h.p_even[pick], pooled_mean=float(pooled[pick]) if pick != DAILY else 0.0,
                     late_p=l.p_even[pick], late_mean=l["mean"][pick], late_q05=l.q05[pick], late_dev=l.dev[pick],
                     one_chosen=one, one_late_p=l.p_even[one], one_late_mean=l["mean"][one])
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "select2.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.max_colwidth", 40)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "run2": run2}[sys.argv[1]]()
