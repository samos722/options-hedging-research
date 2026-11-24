# -*- coding: utf-8 -*-
"""第 356 步（研究日志"第 356 步登记"；简化版 PDF 那个会话，描述）：每 5、7 天 + 末日 0.05 的尾部按起息批拆（照第 333 步 07:10 改过的做法）。
只用已存的每本账的 d：6 类各 10（第 322 步 k = 0）、随机 50 / 100（第 328 步 k = 0）。
    /Users/yrx/opt/anaconda3/bin/python -m src.final_book356
"""
import numpy as np
import pandas as pd

from .p3 import OUTD

OUT = OUTD / "final_book356"
P22, P28 = OUTD / "final_book322", OUTD / "final_book328"
PARTS = ("h1617", "early", "late", "h1315")
PL = {"h1617": "2016–2017", "early": "2018–2020", "late": "2021 年以后", "h1315": "2013–2015"}


def _file(book, n, part):
    return P22 / f"{part}_0_N{n}_H0.05.npz" if book == "6 类各 10" else P28 / f"{part}_{book.split()[1]}_N{n}_H0.05_k0.npz"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for book in ("6 类各 10", "随机 50", "随机 100"):
        for n in (5, 7):
            for part in PARTS:
                z = np.load(_file(book, n, part))
                wins = np.array([w + "-01" if len(w) == 4 else ("最后一年" if w == "last1y" else w) for w in z["wins"].astype(str)])   # 1 月的批只写了年份
                for key in (("V",) if part == "h1617" else ("V", "Vx")):
                    D = z[key].astype(np.float64)                       # 起息月 × 账
                    nbat, nbk = D.shape
                    g = np.repeat(np.arange(nbat), nbk)
                    book_d = D.ravel()
                    worst = book_d <= np.quantile(book_d, 0.05)
                    Bb = D.mean(1)[g]
                    gap = book_d.mean() - book_d[worst].mean()
                    gap_batch = book_d.mean() - Bb[worst].mean()
                    bw = np.bincount(g[worst], minlength=nbat)
                    top = np.argsort(-bw)[:3]
                    rows.append(dict(book=book, rule=f"每 {n} 天 + 末日 0.05", part=part, 口径="去掉大行情" if key == "Vx" else "含大行情",
                                     尾部平均=book_d[worst].mean(), 全部账平均=book_d.mean(), 缺口=gap, 起息批共同部分占比=gap_batch / gap,
                                     同批里占比=1 - gap_batch / gap, 最差账在几批里=int((bw > 0).sum()), 批数=nbat,
                                     前5批占最差账=np.sort(bw)[::-1][:5].sum() / bw.sum(),
                                     最多的起息月="、".join(f"{wins[k]}（{bw[k]}）" for k in top if bw[k] > 0)))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary356.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.max_colwidth", 60)
    print(S.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
