# -*- coding: utf-8 -*-
"""第 358 步（研究日志"第 358 步登记"；简化版 PDF 那个会话，描述）：每 5、7 天 + 末日 0.05 的尾部，同一批里是不是几只合约拖累的（照 final_book333.summary）。
账：6 类各 10（第 322 步 k = 0）、随机 50 / 100（第 328 步 k = 0）；段：2021 年以后、2013–2015；原口径。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book358 run <part> <book: d60|r50|r100> <N>
    同上 -m src.final_book358 summary
"""
import math
import sys
import time

import numpy as np
import pandas as pd

from . import final_book283d as D283
from . import final_book299 as B9
from . import final_book311 as F311
from . import final_book320 as F320
from . import final_book322 as F322
from . import final_book328 as F328
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book358"
NAME = {"d60": "6 类各 10", "r50": "随机 50", "r100": "随机 100"}


def run(part, book, n):
    n = int(n)
    F311.H = 0.05
    OUT.mkdir(parents=True, exist_ok=True)
    if book == "d60":
        A, Z, wins, P = F320.inputs(part)
        items = [(wv, idx, np.random.default_rng([F320.SEED_PH, n, j, 0]).integers(0, n, size=idx.shape)) for j, (wv, idx) in enumerate(P[F320.DESIGNS[0]])]
    else:
        nb = int(book[1:])
        A, Z, w, wins, perm = B9._inputs(part)
        items = []
        for j, wv in enumerate(wins):
            full = np.where(w == wv)[0][perm[wv][:, :nb]]
            items.append((wv, full[:F311.NBK], F311._ph(n, j, full.shape)))
    N = A["S"].shape[0]
    t0 = time.time()
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    D, Dx, I = [], [], []
    for wv, idx, ph in items:
        Pr, Pxr, _ = F311.simulate(A, Z, idx, n=n, ph=ph, hb=True, h=None)
        D.append(((Pr - Pd[idx]) * 1e4).astype(np.float32)); Dx.append(((Pxr - Pdx[idx]) * 1e4).astype(np.float32)); I.append(idx)
    D, Dx, I = np.array(D), np.array(Dx), np.array(I)
    life = A["mask"].sum(1).astype(int)
    ret = A["S"][np.arange(N), np.maximum(life - 1, 0)] / A["S"][:, 0] - 1.0
    nlu = (A["lim"] > 0).sum(1)
    np.savez_compressed(OUT / f"d_{part}_{book}_N{n}.npz", D=D, Dx=Dx, I=I, ret=ret, nlu=nlu, wins=np.array(wins))
    # 自查：按账平均跟第 322 / 328 步存的一样
    z = np.load(F322.OUT / f"{part}_0_N{n}_H0.05.npz") if book == "d60" else np.load(F328._f(part, int(book[1:]), n, 0.05, 0))
    print(part, book, f"N{n}", round(time.time() - t0), "s", "自查 按账平均跟原来的最大差（bp）", float(np.abs(D.mean(2) - z["V"]).max()), float(np.abs(Dx.mean(2) - z["Vx"]).max()), flush=True)


def summary():
    rows = []
    for book in NAME:
        for n in (5, 7):
            for part in ("late", "h1315"):
                f = OUT / f"d_{part}_{book}_N{n}.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                for key, base in (("Dx", False), ("D", False), ("Dx", True)):
                    D, I = z[key].astype(np.float64), z["I"]
                    ret, nlu = z["ret"], z["nlu"]
                    nbat, nbk, nb = D.shape
                    if base:                                     # 基线：同一批里每本账从这批（6 类各 10 按行业的 10 列一块）所有位置里不重复地重抽合约（连同它的 d）
                        rng = np.random.default_rng(3580)        # 11-22 18:24 按第七轮核对改：原来整批洗牌，一本账里会重复同一份合约（3.6～8.2% 的位置）
                        D0, I0 = D, I
                        D, I = D.copy(), I.copy()
                        blocks = [np.arange(c, c + 10) for c in range(0, nb, 10)] if book == "d60" else [np.arange(nb)]
                        for j in range(nbat):
                            for bl in blocks:
                                flat_d, flat_i = D0[j][:, bl].ravel(), I0[j][:, bl].ravel()
                                for b_ in range(nbk):
                                    o = rng.permutation(len(flat_d))
                                    _, first = np.unique(flat_i[o], return_index=True)
                                    pick = o[np.sort(first)[:len(bl)]]
                                    assert len(pick) == len(bl)
                                    D[j, b_, bl] = flat_d[pick]; I[j, b_, bl] = flat_i[pick]
                    k = math.ceil(0.05 * nb)
                    g = np.repeat(np.arange(nbat), nbk)
                    Df, If = D.reshape(-1, nb), I.reshape(-1, nb)
                    bk = Df.mean(1)
                    worst = bk <= np.quantile(bk, 0.05)
                    o = np.sort(Df, axis=1)
                    wk, rk = o[:, :k].sum(1) / nb, o[:, k:].sum(1) / nb
                    Bb = np.array([bk[g == j].mean() for j in range(nbat)])[g]
                    Wk = np.array([wk[g == j].mean() for j in range(nbat)])[g]
                    Rk = np.array([rk[g == j].mean() for j in range(nbat)])[g]
                    gap = bk.mean() - bk[worst].mean()
                    top = np.zeros(If.shape, bool)
                    for j in range(nbat):
                        ids = np.unique(If[g == j])
                        top[g == j] = ret[If[g == j]] >= np.quantile(ret[ids], 0.95)
                    tb = (Df * top).sum(1) / nb
                    wi = np.argsort(Df, axis=1)[:, :k]
                    wid = np.take_along_axis(If, wi, 1)[worst]
                    u, cnt = np.unique(wid, return_counts=True)
                    rows.append(dict(book=NAME[book], rule=f"每 {n} 天 + 末日 0.05", part=part, 口径=("去掉大行情" if key == "Dx" else "含大行情") + ("（基线：同批打乱）" if base else ""), k=k,
                                     尾部平均=bk[worst].mean(), 缺口=gap, 起息批共同部分=(bk.mean() - Bb[worst].mean()) / gap,
                                     同批里_最差k只=(Wk - wk)[worst].mean() / gap, 同批里_其余=(Rk - rk)[worst].mean() / gap,
                                     涨幅最大5pct合约=(tb.mean() - tb[worst].mean()) / gap,
                                     最差k只涨幅中位=float(np.median(ret[wid])), 全部合约涨幅中位=float(np.median(ret[If])),
                                     最差k只有过涨停=float((nlu[wid] > 0).mean()), 全部合约有过涨停=float((nlu[If] > 0).mean()),
                                     同一合约最多出现在几本最差账=int(cnt.max()), 最差账本数=int(worst.sum())))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary358.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"run": lambda: run(*sys.argv[2:5]), "summary": summary}[sys.argv[1]]()
