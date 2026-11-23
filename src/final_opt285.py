# -*- coding: utf-8 -*-
"""第 285 步（研究日志"第 285 步登记"）：买指数期权保护——每月滚动买 1 个月期的 300ETF call（或 call + put），数量按每批对大盘的 gamma 定，期权每天 delta 对冲。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_opt285 gamma <part>   → p3/final_opt285/G_<part>.npz（每批每天的大盘 gamma）
    同上 -m src.final_opt285 overlay                                                                              → 每批的保护损益（bp / 份）
    同上 -m src.final_opt285 book                                                                                 → summary.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import config as C
from . import final_etf236 as X
from .p3 import OUTD

OUT = OUTD / "final_opt285"
STRUCTS = {"S1 平值 call": [("c", 0.0)], "S2 虚值 5% call": [("c", 0.05)], "S3 虚值 10% call": [("c", 0.10)], "S4 虚值 5% call + put": [("c", 0.05), ("p", -0.05)]}
KS = (0.25, 0.5, 1.0)
SPREAD = 0.025
FEE_B, FEE_S = C.FEE_BUY, C.FEE_SELL


def _bs(F, K, tau, sig, kind):
    tau = np.maximum(tau, 1e-8)
    d1 = (np.log(F / K) + (C.R + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))
    d2 = d1 - sig * np.sqrt(tau)
    if kind == "c":
        px = F * norm.cdf(d1) - K * np.exp(-C.R * tau) * norm.cdf(d2)
        de = norm.cdf(d1)
    else:
        px = K * np.exp(-C.R * tau) * norm.cdf(-d2) - F * norm.cdf(-d1)
        de = norm.cdf(d1) - 1.0
    ga = norm.pdf(d1) / (F * sig * np.sqrt(tau))
    return px, de, ga


def _market():
    e = pd.read_csv(C.DATA_DIR / "etf_daily" / "510300.csv", parse_dates=["date"]).set_index("date")
    F = e.close_qfq.dropna()
    q3 = pd.read_csv(C.DATA_DIR / "qvix_300etf.csv", parse_dates=["date"], encoding="utf-8-sig").set_index("date").close
    q5 = pd.read_csv(C.DATA_DIR / "qvix_50etf.csv", parse_dates=["date"], encoding="utf-8-sig").set_index("date").close
    sig = q3.reindex(F.index).combine_first(q5.reindex(F.index)).ffill() / 100.0
    return F, sig, q3, q5


def gamma(part):
    """每批（同月起息）每个日历日的大盘 gamma：G = 平均(Γ_i·S_i²·β_i²)，只算当天存续的合约。"""
    import torch
    from . import final_intraday178 as E
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    F, _, _, _ = _market()
    cal = F.index
    cal_int = cal.strftime("%Y%m%d").astype(int).values
    meta, R, base, dates = X.load(part)
    w = meta.window.astype(str).values
    codes = meta.code.astype(str).values
    beta = np.nan_to_num(X._beta_mat(codes, dates, F), nan=1.0)
    g_all = []
    for name in E.SETS["call"][part]:
        D = E.load("call", name, part)
        keep = (D["meta"]["sample"].astype(str) == "711").values
        S = D["B"]["S"].double().clamp(min=1e-6)
        hs = D["B"]["hs"].double().clamp(min=0)
        gam = torch.sqrt(hs ** 3 * 1000.0 / (1.5 * C.FEE_SELL * S))
        g_all.append(((gam * S ** 2).numpy() * (D["B"]["mask"].numpy() > 0))[keep])
    g = np.concatenate(g_all) * beta ** 2
    out = {}
    for wv in sorted(set(w)):
        ii = np.where(w == wv)[0]
        dw = dates[ii]
        ok = dw > 0
        k = np.searchsorted(cal_int, np.where(ok, dw, cal_int[0]))
        match = ok & (cal_int[np.clip(k, 0, len(cal_int) - 1)] == dw)
        s = np.zeros(len(cal_int)); c = np.zeros(len(cal_int))
        np.add.at(s, k[match], g[ii][match]); np.add.at(c, k[match], 1.0)
        G = np.where(c > 0, s / np.maximum(c, 1), 0.0)
        out[wv] = G
    np.savez_compressed(OUT / f"G_{part}.npz", cal=cal_int, **{f"G|{k}": v for k, v in out.items()})
    print(part, len(out), "批", flush=True)


def _overlay_one(G, F, sig, cal, legs, kmult):
    """一批的保护：每月第一个交易日买、下一个月第一个交易日到期；每天收盘 delta 对冲；返回总损益（名义本金比例，每份合约）和拆分。"""
    Fv, sv = F.values, sig.values
    alive = np.where(G > 0)[0]
    if not len(alive):
        return 0.0, {}
    lo, hi = alive[0], alive[-1]
    months = pd.Series(cal[lo:hi + 1]).dt.to_period("M")
    starts = lo + np.where(months.ne(months.shift()).values)[0]
    pnl = prem = fee = hedge = 0.0
    payoff_sum = 0.0
    for a, b in zip(starts[:-1], starts[1:]):
        if G[a] <= 0:
            continue
        T = b - a
        tau0 = T / 252.0
        Ks = [Fv[a] * (1 + m) for _, m in legs]
        gsum = sum(_bs(Fv[a], K, tau0, sv[a], kd)[2] for (kd, _), K in zip(legs, Ks))
        n_sh = kmult * G[a] / (gsum * Fv[a] * Fv[a])                           # ETF 份数（每份合约名义本金 = 1）；Γ_BS·F²·n = k·G
        V_prev = sum(_bs(Fv[a], K, tau0, sv[a], kd)[0] for (kd, _), K in zip(legs, Ks)) * n_sh
        prem += V_prev * (1 + SPREAD)
        pnl -= V_prev * SPREAD
        h_prev = -sum(_bs(Fv[a], K, tau0, sv[a], kd)[1] for (kd, _), K in zip(legs, Ks)) * n_sh
        fee += abs(h_prev) * Fv[a] * (FEE_B if h_prev > 0 else FEE_S)
        for t in range(a + 1, b + 1):
            tau = (b - t) / 252.0
            if t == b:
                V = sum((max(Fv[t] - K, 0.0) if kd == "c" else max(K - Fv[t], 0.0)) for (kd, _), K in zip(legs, Ks)) * n_sh
                h = 0.0
                payoff_sum += V
            else:
                V = sum(_bs(Fv[t], K, tau, sv[t], kd)[0] for (kd, _), K in zip(legs, Ks)) * n_sh
                h = -sum(_bs(Fv[t], K, tau, sv[t], kd)[1] for (kd, _), K in zip(legs, Ks)) * n_sh
            hed = h_prev * (Fv[t] - Fv[t - 1])
            tr = h - h_prev
            f = abs(tr) * Fv[t] * (FEE_B if tr > 0 else FEE_S)
            pnl += (V - V_prev) + hed - f
            hedge += hed
            fee += f
            V_prev, h_prev = V, h
    return pnl, dict(prem=prem, fee=fee, hedge=hedge, payoff=payoff_sum)


def overlay():
    F, sig, q3, q5 = _market()
    cal = F.index
    ov = pd.concat([q3, q5], axis=1, keys=["q300", "q50"]).dropna()
    print("QVIX 300 vs 50 重叠期：平均差", round(float((ov.q300 - ov.q50).mean()), 2), "相关", round(float(ov.q300.corr(ov.q50)), 3), flush=True)
    rv = np.log(F).diff().rolling(21).std().shift(-21) * np.sqrt(252)
    iv_rv = (sig - rv).dropna()
    print("隐含 − 之后 21 天实际波动（年化，%）：", {y: round(float(v * 100), 2) for y, v in iv_rv.groupby(iv_rv.index.year).mean().items()}, flush=True)
    rows = []
    for part in X.PARTS:
        z = np.load(OUT / f"G_{part}.npz")
        for key in [k for k in z.files if k.startswith("G|")]:
            wv = key[2:]
            G = z[key]
            for sname, legs in STRUCTS.items():
                for km in KS:
                    p, info = _overlay_one(G, F, sig, cal, legs, km)
                    rows.append(dict(part=part, win=wv, struct=sname, k=km, pnl=p * 1e4, **{a: v * 1e4 for a, v in info.items()}))
        print(part, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "overlay.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.groupby(["struct", "k", "part"])[["pnl", "prem", "fee", "payoff"]].mean().round(1).unstack("part").to_string())


def book():
    from .final_hol253 import _perm, BUDGET
    ov = pd.read_csv(OUT / "overlay.csv", dtype={"win": str})
    rules = {"每 20 天": ("N20|H∞", 20), "每 15 天 + 最后交易日 0.10": ("N15|H0.1", 15), "只在最后交易日检查的 0.05 带": ("N∞|H0.05", 1), "每 10 天": ("N10|H∞", 10)}
    rows, bt = [], []
    for part in X.PARTS:
        meta, _, _, _ = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        perm = _perm(part, w, wins)
        zg = dict(np.load(OUTD / "final_wk257" / f"runs_g_{part}.npz"))
        ovp = ov[ov.part == part]
        opts = [("不加保护", None, 0.0)] + [(s, s, k) for s in STRUCTS for k in KS]
        for rlab, (key, K) in rules.items():
            Dm = np.stack([zg[f"d|{key}|{p}"] for p in range(K)], 1)
            Xm = np.stack([zg[f"x|{key}|{p}"] for p in range(K)], 1)
            for olab, s, km in opts:
                add = {wv: 0.0 for wv in wins} if s is None else ovp[(ovp.struct == s) & (ovp.k == km)].set_index("win").pnl.reindex(wins).fillna(0.0).to_dict()
                for nb in (50, 100):
                    for seed in range(6 if K > 1 else 1):
                        r = np.random.default_rng(9000 + seed)
                        V, Vx, per = [], [], []
                        for wv in wins:
                            pl = np.where(w == wv)[0][perm[wv][:, :nb]]
                            ph = r.integers(0, K, size=pl.shape)
                            v = Dm[pl, ph].mean(1) + add[wv]
                            V.append(v); Vx.append(Xm[pl, ph].mean(1) + add[wv]); per.append(v)
                        V, Vx = np.concatenate(V), np.concatenate(Vx)
                        rows.append(dict(part=part, rule=rlab, opt=olab, k=km, n=nb, seed=seed, mean=V.mean(), q05=np.quantile(V, 0.05), mean_x=Vx.mean(), q05_x=np.quantile(Vx, 0.05)))
                        if part == "late" and seed == 0:
                            per = np.array(per); yr = np.array([2025 if v == "last1y" else int(v[:4]) for v in wins]); uy = np.unique(yr); rb = np.random.default_rng(2850)
                            okf = lambda A: (np.quantile(A, 0.05) >= -BUDGET) and (A.mean() >= 0)
                            bt.append(dict(rule=rlab, opt=olab, k=km, n=nb, p_batch=np.mean([okf(per[rb.integers(0, len(wins), size=len(wins))].ravel()) for _ in range(500)]),
                                           p_year=np.mean([okf(per[np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy))])].ravel()) for _ in range(500)])))
        print(part, flush=True)
    G = pd.DataFrame(rows)
    G["ok"] = (G["mean"] >= 0) & (G.q05 >= -BUDGET)
    G["okx"] = G.ok & ((G.part == "h1617") | ((G.mean_x >= 0) & (G.q05_x >= -BUDGET)))
    P = G.groupby(["rule", "opt", "k", "n", "seed"])[["ok", "okx"]].all().groupby(["rule", "opt", "k", "n"]).sum()
    S = G.groupby(["rule", "opt", "k", "n", "part"])[["mean", "q05", "q05_x"]].mean().unstack("part")
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    S = S.join(P).join(G.groupby(["rule", "opt", "k", "n"]).seed.nunique().rename("n_seed")).reset_index().merge(pd.DataFrame(bt), on=["rule", "opt", "k", "n"], how="left")
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320)
    S["v"] = S.apply(lambda t: f"{t.mean_h1617:.0f}/{t.mean_early:.0f}/{t.mean_late:.0f}；{t.q05_h1617:.0f}/{t.q05_early:.0f}/{t.q05_late:.0f}（{t.q05_x_early:.0f}/{t.q05_x_late:.0f}）{'✓' if t.okx == t.n_seed and t.p_batch >= 0.9 and t.p_year >= 0.9 else ''}", axis=1)
    for nb in (50, 100):
        print("==", nb)
        print(S[S.n == nb].pivot_table(index=["opt", "k"], columns="rule", values="v", aggfunc="first").to_string())


if __name__ == "__main__":
    {"gamma": lambda: gamma(sys.argv[2]), "overlay": lambda: overlay(), "book": lambda: book()}[sys.argv[1]]()
