# -*- coding: utf-8 -*-
"""第 333 步（描述，研究日志"第 333 步登记"）：最后的规则剩下的尾部从哪来——2021 年以后（去掉大行情）、2013–2015 年（去掉股灾）最差 5% 的账里，亏损是几只股票造成的还是整本账一起的；亏得最多的合约有什么特征（存续期涨跌、涨停天数、波动档）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book333 run <late|h1315>
    同上 -m src.final_book333 summary
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from . import final_book283d as D283
from . import final_book299 as B9
from . import final_book311 as F311
from . import final_book315 as F315
from . import final_book317 as F317
from .final_book283 import OUT as O283
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book333"
NBK = F311.NBK


def run(part):
    OUT.mkdir(parents=True, exist_ok=True)
    h0 = json.load(open(O283 / "calib.json"))["100"]
    A, Z, w, wins, perm = B9._inputs(part)
    t0 = time.time()
    N = A["S"].shape[0]
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    na = F317.narr_of(A)
    sc = np.ones(len(Z["cal"]))
    D, Dx, I = [], [], []
    for j, wv in enumerate(wins):
        full = np.where(w == wv)[0][perm[wv][:, :100]]
        idx = full[:NBK]
        narr = na[idx]
        ph = np.zeros(idx.shape, np.int64)
        for n in (10, 20, 40):
            m = narr == n
            ph[m] = np.random.default_rng([F311.SEED_PH, n, j]).integers(0, n, size=full.shape)[:NBK][m]
        P, Px, _ = F315.simulate(A, Z, idx, narr, ph, 0.0, sc, h0 * 0.5)
        D.append(((P - Pd[idx]) * 1e4).astype(np.float32)); Dx.append(((Px - Pdx[idx]) * 1e4).astype(np.float32)); I.append(idx)
    life = A["mask"].sum(1).astype(int)
    S = A["S"]
    ret = S[np.arange(N), np.maximum(life - 1, 0)] / S[:, 0] - 1.0
    nlu = (A["lim"] > 0).sum(1)
    np.savez_compressed(OUT / f"d_{part}.npz", D=np.array(D), Dx=np.array(Dx), I=np.array(I), ret=ret, nlu=nlu, na=na, wins=np.array(wins))
    print(part, "done", round(time.time() - t0), "s", flush=True)


def summary():
    """按账取平均（能相加）。缺口 = 全部账的平均 − 最差 5% 账的平均，拆成：(1) 起息批的共同部分（最差账所在那一批本来就差）；
    (2) 同一批里：最差 5 只 vs 其余 95 只（跟同批账的平均比）；另拆 (3) 固定一组"每批存续期涨幅最大的 5% 合约"占缺口多少。
    （05:03 的第一版按中位数拆，中位数不能相加；第三十九轮核对指出比例在合约独立时也会机械地出现，改成这样。）"""
    rows = []
    for part, key in (("late", "Dx"), ("h1315", "Dx"), ("late", "D"), ("h1315", "D")):
        f = OUT / f"d_{part}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        D, I = z[key].astype(np.float64), z["I"]
        ret, nlu, na = z["ret"], z["nlu"], z["na"]
        nbat, nbk, nb = D.shape
        g = np.repeat(np.arange(nbat), nbk)
        Df = D.reshape(-1, nb); If = I.reshape(-1, nb)
        book = Df.mean(1)
        worst = book <= np.quantile(book, 0.05)
        o = np.sort(Df, axis=1)
        w5 = o[:, :5].sum(1) / nb; r95 = o[:, 5:].sum(1) / nb
        Bb = np.array([book[g == k].mean() for k in range(nbat)])[g]
        W5 = np.array([w5[g == k].mean() for k in range(nbat)])[g]
        R95 = np.array([r95[g == k].mean() for k in range(nbat)])[g]
        gap = book.mean() - book[worst].mean()
        gap_batch = book.mean() - Bb[worst].mean()
        gap_w5 = (W5 - w5)[worst].mean(); gap_r95 = (R95 - r95)[worst].mean()
        # 固定一组：每批存续期涨幅最大的 5% 合约
        top = np.zeros(If.shape, bool)
        for k in range(nbat):
            ids = np.unique(If[g == k])
            cut = np.quantile(ret[ids], 0.95)
            top[g == k] = ret[If[g == k]] >= cut
        tb = (Df * top).sum(1) / nb
        gap_top = tb.mean() - tb[worst].mean()
        wi = np.argsort(Df, axis=1)[:, :5]
        top_ids = np.take_along_axis(If, wi, 1)
        u, cnt = np.unique(top_ids[worst], return_counts=True)
        bw = np.bincount(g[worst], minlength=nbat)
        r = dict(part=part, 口径="去掉大行情" if key == "Dx" else "含大行情", 尾部平均=book[worst].mean(), 全部账平均=book.mean(), 缺口=gap,
                 起息批共同部分占比=gap_batch / gap, 同批里_最差5只占比=gap_w5 / gap, 同批里_其余95只占比=gap_r95 / gap,
                 涨幅最大5pct合约占比=gap_top / gap, 最差账在几批里=int((bw > 0).sum()), 批数=nbat, 前5批占最差账=np.sort(bw)[::-1][:5].sum() / bw.sum(),
                 最差5只存续期涨幅中位=np.median(ret[top_ids[worst]]), 全部合约涨幅中位=np.median(ret[If]),
                 最差5只有涨停的比例=(nlu[top_ids[worst]] > 0).mean(), 全部合约有涨停的比例=(nlu[If] > 0).mean(),
                 最差5只高波动档比例=(na[top_ids[worst]] == 40).mean(), 全部合约高波动档比例=(na[If] == 40).mean(),
                 同一合约最多出现在几本最差账=int(cnt.max()), 最差账数=int(worst.sum()))
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(S.round(3).T.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"run": lambda: run(sys.argv[2]), "summary": summary}[cmd]()
