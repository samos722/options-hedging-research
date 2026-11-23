# -*- coding: utf-8 -*-
"""第 312m 步（研究日志"第 312m 步登记"）：2025 年起息那一批为什么差——按账、按合约看存续期的涨幅（描述）。只用已存的每本账的 d 和合约数组。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -W ignore -m src.final_book312m
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import final_book299 as B9
from . import final_pre341 as P41
from .p3 import OUTD

OUT = OUTD / "final_book312m"
P = OUTD
NBK = 200
UNFINISHED = {"2025-11", "2025-12", "last1y"}          # 711 只 2025 年还没到期的三批（第 262 步）
YEARS = ("2023", "2024", "2025")


def _cvar(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    q = np.quantile(a, 0.05)
    return float(a[a <= q].mean())


def contract_feats(A):
    """每份合约：存续期涨幅、存续期最大涨幅、碰涨停天数。"""
    S, m = A["S"].astype(np.float64), A["mask"].astype(bool)
    last = m.sum(1) - 1
    S0 = S[:, 0]
    ST = S[np.arange(len(S)), last]
    Smax = np.where(m, S, -np.inf).max(1)
    lim_up = ((A["lim"] == 1) & m).sum(1)
    return dict(ret=ST / S0 - 1, runup=Smax / S0 - 1, giveback=(Smax - ST) / S0, limup=lim_up.astype(np.float64))


SETS = [("711 只", 100, "第 317 步规则", lambda: P / "final_book317" / "book_late_100_b0.npz"),
        ("711 只", 50, "第 334 步候选", lambda: P / "final_book330" / "book_late_50_u5_k2.npz"),
        ("711 只", 50, "两条搭配", lambda: P / "final_book312c" / "pair_late_50_w000.npz"),
        ("留出股票", 100, "第 317 步规则", lambda: P / "final_book341" / "book_late_final100.npz"),
        ("留出股票", 50, "第 334 步候选", lambda: P / "final_book341" / "book_late_cand50.npz"),
        ("留出股票", 50, "两条搭配", lambda: P / "final_book312c" / "pair_H341_late_50_w000.npz")]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inp = {"711 只": {nb: B9._inputs("late") for nb in (50, 100)},
           "留出股票": {nb: P41.inputs("late", 120 if nb == 100 else 70) for nb in (50, 100)}}
    feats = {(s, nb): contract_feats(inp[s][nb][0]) for s in inp for nb in (50, 100)}
    rows, crow = [], []
    for sample, nb, rule, fn in SETS:
        A, Z, w, wins, perm = inp[sample][nb]
        z = np.load(fn())
        zw = [str(x) for x in z["wins"]]
        assert zw == list(wins), (sample, nb, rule)                  # 存档的起息月 = 输入的起息月，账能按排列还原
        F = feats[(sample, nb)]
        for y in YEARS:
            js = [j for j, wv in enumerate(wins) if (wv.startswith(y) or (y == "2025" and wv == "last1y")) and wv not in UNFINISHED]
            if not js:
                continue
            d = np.concatenate([z["V"][j, :NBK] for j in js])
            dx = np.concatenate([z["Vx"][j, :NBK] for j in js])
            book = {k: np.concatenate([F[k][np.where(w == wins[j])[0][perm[wins[j]][:NBK, :nb]]].mean(1) for j in js]) for k in F}
            dbl = np.concatenate([(F["ret"][np.where(w == wins[j])[0][perm[wins[j]][:NBK, :nb]]] > 1).mean(1) for j in js])
            q = np.quantile(d, 0.05)
            worst = d <= q
            rho, pv = spearmanr(d, dbl)
            rho_gb, _ = spearmanr(d, book["giveback"])                       # 另算（登记里量了回落，没写要做相关）
            r = dict(sample=sample, nb=nb, rule=rule, year=y, n_months=len(js), n_books=len(d), mean=float(d.mean()), cvar=_cvar(d), cvar_x=_cvar(dx),
                     dbl_worst=float(dbl[worst].mean()), dbl_rest=float(dbl[~worst].mean()), ret_worst=float(book["ret"][worst].mean()), ret_rest=float(book["ret"][~worst].mean()),
                     runup_worst=float(book["runup"][worst].mean()), runup_rest=float(book["runup"][~worst].mean()),
                     giveback_worst=float(book["giveback"][worst].mean()), giveback_rest=float(book["giveback"][~worst].mean()),
                     limup_worst=float(book["limup"][worst].mean()), limup_rest=float(book["limup"][~worst].mean()), spearman_d_dbl=float(rho), spearman_d_giveback=float(rho_gb))
            # 最差 5% 的账集中在哪几个起息月
            mon = np.concatenate([[wins[j]] * NBK for j in js])
            vc = pd.Series(mon[worst]).value_counts()
            r["worst_months"] = "、".join(f"{k}:{v}" for k, v in vc.head(3).items())
            rows.append(r)
    for (sample, nb), F in feats.items():
        if nb != 100:
            continue
        A, Z, w, wins, perm = inp[sample][nb]
        for y in YEARS:
            js = [j for j, wv in enumerate(wins) if (wv.startswith(y) or (y == "2025" and wv == "last1y")) and wv not in UNFINISHED]
            ix = np.concatenate([np.where(w == wins[j])[0] for j in js])
            crow.append(dict(sample=sample, year=y, n_contracts=len(ix), ret_med=float(np.median(F["ret"][ix])), ret_mean=float(F["ret"][ix].mean()),
                             share_gt50=float((F["ret"][ix] > 0.5).mean()), share_gt100=float((F["ret"][ix] > 1).mean()),
                             runup_mean=float(F["runup"][ix].mean()), giveback_mean=float(F["giveback"][ix].mean()), limup_mean=float(F["limup"][ix].mean())))
    S = pd.DataFrame(rows); C = pd.DataFrame(crow)
    S.to_csv(OUT / "books.csv", index=False, encoding="utf-8-sig"); C.to_csv(OUT / "contracts.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
    print(C.round(3).to_string(index=False))
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
