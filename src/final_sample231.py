# -*- coding: utf-8 -*-
"""第 231 步：抽样的规律（研究日志"第 231 步登记"）。只用第 227、229 步已有的逐份 d（1 年期三段）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_sample231 decomp   # 方差分解、预测曲线 → decomp_curve.csv、decomp_sum.csv
    同上 strat    # 随机 / 行业分层 / 行业集中 / 市值分层 → strat.csv
    同上 boot     # 按起息月的移动块自助法 → boot.csv
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from . import final_book227 as B7
from . import final_group228 as G8
from .p3 import OUTD

OUT = OUTD / "final_sample231"
PARTS = ("h1617", "early", "late")
SHOW = ["每 3 天（随机相位）｜收盘", "每 5 天（随机相位）｜收盘", "每 10 天（随机相位）｜收盘", "每 20 天（随机相位）｜收盘",
        "WW γ1000｜收盘", "LMKW η1000｜收盘", "WW γ1000｜盘中", "LMKW η1000｜盘中"]
NGRID = (10, 20, 30, 50, 100, 200, 300)
DRAWS = 500


def _load(part):
    meta, d, dv, cost, _ = B7.load(part)
    F = pd.read_csv(G8.OUT / ("features_h1617.csv" if part == "h1617" else "features.csv"), dtype={"code": str, "window": str, "sample": str}).set_index("key")
    f = F.reindex(G8._key(meta).values)
    assert f.part.notna().all()
    w = meta.window.astype(str).values
    wins = B7._order(meta)
    X = np.column_stack([d[h] for h in B7.RULES])
    return dict(X=X, w=w, wins=wins, ind=f["行业 6 类"].fillna("").astype(str).values, cap=f["市值"].fillna("").astype(str).values, cost=cost)


def _month_stats(P):
    """每个起息月、每条规则：均值、标准差（ddof = 1）、份数。"""
    mu, sd, N = [], [], []
    for wv in P["wins"]:
        x = P["X"][P["w"] == wv]
        mu.append(x.mean(0))
        sd.append(x.std(0, ddof=1))
        N.append(len(x))
    return np.array(mu), np.array(sd), np.array(N)


def pred_p(mu, sd, N, n):
    """正态近似下 n 只同月账的打平比例（不放回，有限总体修正）；n ≥ 整批时就是整批均值 ≥ 0。"""
    out = np.zeros(mu.shape[1])
    for m in range(len(N)):
        if n >= N[m]:
            out += (mu[m] >= 0)
        else:
            se = sd[m] / np.sqrt(n) * np.sqrt((N[m] - n) / (N[m] - 1))
            out += norm.cdf(mu[m] / np.maximum(se, 1e-12))
    return out / len(N)


def decomp():
    OUT.mkdir(parents=True, exist_ok=True)
    S = {"h1617": pd.read_csv(B7.OUT / "book_same_h1617.csv"), **{p: pd.read_csv(B7.OUT / "book_same.csv").query("part == @p") for p in ("early", "late")}}
    curve, summ = [], []
    for part in PARTS:
        P = _load(part)
        mu, sd, N = _month_stats(P)
        sim = S[part].set_index(["rule", "n"]).p_even
        fine = np.arange(1, 712)                                              # 按核对改：逐个 n 找第一次到 90%
        PP = {n: pred_p(mu, sd, N, int(n)) for n in fine}
        for j, h in enumerate(B7.RULES):
            for n in NGRID + (711,):
                curve.append(dict(part=part, rule=h, n=n, p_pred=PP[n][j] if n in PP else pred_p(mu, sd, N, n)[j], p_sim=float(sim[(h, n)])))
            n90 = next((int(n) for n in fine if PP[n][j] >= 0.9), None)
            n90s = next((int(n) for n in NGRID + (711,) if sim[(h, n)] >= 0.9), None)
            summ.append(dict(part=part, rule=h, mean=float(mu[:, j].mean()), sd_between=float(mu[:, j].std(ddof=1)), sd_within=float(np.sqrt((sd[:, j] ** 2).mean())),
                             ceiling=float((mu[:, j] >= 0).mean()), n90_pred=n90, n90_sim=n90s,
                             share_between_n30=float(mu[:, j].var(ddof=1) / (mu[:, j].var(ddof=1) + (sd[:, j] ** 2).mean() / 30)),
                             share_between_n100=float(mu[:, j].var(ddof=1) / (mu[:, j].var(ddof=1) + (sd[:, j] ** 2).mean() / 100))))
        print(part, "done", flush=True)
    C, Sm = pd.DataFrame(curve), pd.DataFrame(summ)
    C["diff"] = C.p_pred - C.p_sim
    C.to_csv(OUT / "decomp_curve.csv", index=False, encoding="utf-8-sig")
    Sm.to_csv(OUT / "decomp_sum.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(Sm[Sm.rule.isin(SHOW)].round(3).to_string(index=False))
    c = C[C.rule.isin(SHOW) & (C.n <= 300)]
    print("预测 − 抽样（百分点）：n = 10 最大", round(c[c.n == 10]["diff"].abs().max() * 100, 1), "；n ≥ 30 最大", round(c[c.n >= 30]["diff"].abs().max() * 100, 1),
          "；n ≥ 30 平均", round(c[c.n >= 30]["diff"].abs().mean() * 100, 2))
    print(c.pivot_table(index=["part", "rule"], columns="n", values="diff").mul(100).round(1).to_string())


def _alloc(sizes, n):
    """按层分配 n：每层 n / 层数；不够的层全取，差额按剩余容量从大到小补。"""
    k = len(sizes)
    a = np.minimum(np.full(k, n // k), sizes)
    rest = n - a.sum()
    order = np.argsort(-(sizes - a))
    while rest > 0:
        moved = False
        for g in order:
            if rest and a[g] < sizes[g]:
                a[g] += 1
                rest -= 1
                moved = True
        if not moved:
            break
    return a


def strat():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for part in PARTS:
        P = _load(part)
        X, w = P["X"], P["w"]
        rng = np.random.default_rng(231)
        for n in (30, 60, 120):
            res = {k: [] for k in ("随机", "行业分层", "行业集中", "市值分层")}
            for wv in P["wins"]:
                ii = np.where(w == wv)[0]
                x = X[ii]
                pick = np.argsort(rng.random((DRAWS, len(ii))), axis=1)[:, :n]
                res["随机"].append(x[pick].mean(1))
                for lab, key in ((P["ind"][ii], "行业分层"), (P["cap"][ii], "市值分层")):
                    gs = sorted(set(lab) - {""})
                    idx = [np.where(lab == g)[0] for g in gs]
                    a = _alloc(np.array([len(t) for t in idx]), n)
                    tot = np.zeros((DRAWS, X.shape[1]))
                    for t, k in zip(idx, a):
                        if k:
                            pk = np.argsort(rng.random((DRAWS, len(t))), axis=1)[:, :k]
                            tot += x[t][pk].sum(1)
                    res[key].append(tot / a.sum())
                lab = P["ind"][ii]
                gs = sorted(set(lab) - {""})
                per = []
                for g in gs:
                    t = np.where(lab == g)[0]
                    k = min(n, len(t))
                    pk = np.argsort(rng.random((DRAWS, len(t))), axis=1)[:, :k]
                    per.append(x[t][pk].mean(1))
                sz = np.array([np.sum(lab == g) for g in gs], float)
                choice = rng.choice(len(gs), DRAWS, p=sz / sz.sum())             # 按核对改：按行业大小挑，账的期望构成跟随机一样，只看"集中"本身
                res["行业集中"].append(np.stack(per)[choice, np.arange(DRAWS)])
            for key, v in res.items():
                V = np.concatenate(v)
                for j, h in enumerate(B7.RULES):
                    rows.append(dict(part=part, rule=h, n=n, scheme=key, p_even=float((V[:, j] >= 0).mean()), q05=float(np.quantile(V[:, j], 0.05)),
                                     mean=float(V[:, j].mean()), worst=float(V[:, j].min())))
        print(part, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "strat.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    t = R[R.rule.isin(SHOW)].pivot_table(index=["part", "rule", "n"], columns="scheme", values="p_even").mul(100).round(1)
    print(t.to_string())
    t = R[R.rule.isin(SHOW)].pivot_table(index=["part", "rule", "n"], columns="scheme", values="q05").round(1)
    print(t.to_string())


def boot(reps=1000):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for part in PARTS:
        P = _load(part)
        X, w = P["X"], P["w"]
        rng = np.random.default_rng(2310)
        mon = {n: [] for n in (30, 100)}
        mu = []
        for wv in P["wins"]:
            ii = np.where(w == wv)[0]
            x = X[ii]
            mu.append(x.mean(0))
            for n in (30, 100):
                pick = np.argsort(rng.random((DRAWS, len(ii))), axis=1)[:, :n]
                mon[n].append((x[pick].mean(1) >= 0).mean(0))
        mu = np.array(mu)
        M = len(mu)
        stat = {"711": (mu >= 0).astype(float), "30": np.array(mon[30]), "100": np.array(mon[100])}
        for L in (6, 12, 24):
            if L > M / 2:                                                     # 按核对改：块长超过批数一半，重抽只是轮换，区间没有信息，不报
                continue
            L_ = L
            nb = int(np.ceil(M / L_))
            starts = rng.integers(0, M, (reps, nb))
            idx = ((starts[:, :, None] + np.arange(L_)[None, None, :]) % M).reshape(reps, -1)[:, :M]      # 循环的移动块
            for key, v in stat.items():
                bs = v[idx].mean(1)                                                          # reps × 规则
                for j, h in enumerate(B7.RULES):
                    rows.append(dict(part=part, rule=h, n=key, block=L, point=float(v[:, j].mean()), lo=float(np.quantile(bs[:, j], 0.05)), hi=float(np.quantile(bs[:, j], 0.95))))
        print(part, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "boot.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    t = R[R.rule.isin(SHOW) & (R.block == 12)].copy()
    t["区间"] = (t.point * 100).round(0).astype(int).astype(str) + " [" + (t.lo * 100).round(0).astype(int).astype(str) + ", " + (t.hi * 100).round(0).astype(int).astype(str) + "]"
    print(t.pivot_table(index=["part", "rule"], columns="n", values="区间", aggfunc="first").to_string())


def _prop(sizes, n):
    """按比例分配（Cochran 的比例分层）：k_g ≈ n × N_g / N，四舍五入后按小数部分补齐到 n，每层不超过层大小。"""
    raw = n * sizes / sizes.sum()
    k = np.minimum(np.floor(raw).astype(int), sizes)
    for g in np.argsort(-(raw - np.floor(raw))):
        if k.sum() >= n:
            break
        if k[g] < sizes[g]:
            k[g] += 1
    return k


def strat_prop():
    """看了 strat 的结果以后加的：行业按比例分层，跟随机比（同一组随机数的种子不同，只比大小）→ strat_prop.csv。"""
    rows = []
    for part in PARTS:
        P = _load(part)
        X, w = P["X"], P["w"]
        rng = np.random.default_rng(2311)
        for n in (30, 60, 120):
            res = {"随机": [], "行业按比例分层": []}
            for wv in P["wins"]:
                ii = np.where(w == wv)[0]
                x = X[ii]
                pick = np.argsort(rng.random((DRAWS, len(ii))), axis=1)[:, :n]
                res["随机"].append(x[pick].mean(1))
                lab = P["ind"][ii]
                gs = sorted(set(lab) - {""})
                idx = [np.where(lab == g)[0] for g in gs]
                k = _prop(np.array([len(t) for t in idx]), n)
                tot = np.zeros((DRAWS, X.shape[1]))
                for t, kk in zip(idx, k):
                    if kk:
                        pk = np.argsort(rng.random((DRAWS, len(t))), axis=1)[:, :kk]
                        tot += x[t][pk].sum(1)
                res["行业按比例分层"].append(tot / k.sum())
            for key, v in res.items():
                V = np.concatenate(v)
                for j, h in enumerate(B7.RULES):
                    rows.append(dict(part=part, rule=h, n=n, scheme=key, p_even=float((V[:, j] >= 0).mean()), q05=float(np.quantile(V[:, j], 0.05)),
                                     mean=float(V[:, j].mean()), sd=float(V[:, j].std())))
        print(part, "done", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "strat_prop.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    t = R[R.rule.isin(SHOW)].pivot_table(index=["rule", "n"], columns=["part", "scheme"], values=["p_even", "sd"]).round(3)
    print(t.to_string())


if __name__ == "__main__":
    {"decomp": decomp, "strat": strat, "boot": boot, "strat_prop": strat_prop}[sys.argv[1]]()
