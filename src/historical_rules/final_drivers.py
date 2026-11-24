"""最终规则改进多 / 变差的合约-年是什么样的：按路径特征（事后，用来解释）和股票特征（事先可知）分五档，
每档的 相对每日对冲 = 省下的手续费 + 暴露损益（Σ 昨日净 delta × 今日涨跌，每日对冲 ≡ 0）。
另记每份合约-年里条件生效的天数（强收日且确实触发了"调到目标"或"不调"）。711 只，只有手续费。

python -m src.final_drivers
python -m src.final_drivers iv     # 按定价 vol 分档
python -m src.final_drivers stock  # 按股票：9 年平均为正的比例；前后两半是否持续
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .final_rules import RULES, strong_dir
from .final_tick import tick_sd

OUT = G.OUT
FEATS = [("vr5", "5 日方差比"), ("ret_y", "全年涨跌"), ("vol_ratio", "实现 vol / 定价 vol"),
         ("n_strong", "强收日天数"), ("tick_sd", "一跳 / σ"), ("adv", "日均成交额（亿）")]


def process(code):
    close, amount = P._load(code)
    vol = blended_hv(close)
    dirs = strong_dir(code, close, amount)
    ts = tick_sd(code, close)
    adv = amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index)
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            p["dir"] = dirs[st].reindex(widx).values
            a = run_rule(p, rules[0], C.COST_BASE)
            b = run_rule(p, rules[2], C.COST_BASE)
            out.append(dict(code=code, window=w, structure=st, dpnl=(b.pnl.sum() - a.pnl.sum()) * 1e4,
                            saved=(a.cost.sum() - b.cost.sum()) * 1e4, expo=(b.gross_pnl.sum() - a.gross_pnl.sum()) * 1e4,
                            n_strong=int((p.dir != 0).sum()), tick_sd=float(ts.reindex(widx).mean()),
                            adv=float(adv.reindex(widx).mean() / 1e8)))
    return out


def iv_table():
    """按定价 vol（全年平均）分五档：合计、为正年数（读 final_drivers.parquet）。"""
    d = pd.read_parquet(OUT / "final_drivers.parquet")
    out = []
    for st, h in d.groupby("structure"):
        q = pd.qcut(h.iv.rank(method="first"), 5, labels=False)
        yr = h.groupby([q, "window"]).dpnl.mean().unstack()
        for b, g in h.groupby(q):
            out.append(dict(structure=st, bucket=int(b), lo=g.iv.min(), hi=g.iv.max(), dpnl=g.dpnl.mean(), years_pos=int((yr.loc[b] > 0).sum())))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "final_drivers_iv.csv", index=False)
    return o


def per_stock():
    """按股票看：每只股票 9 个窗口的平均（最终规则、第一版 − 每日对冲）为正的比例，以及单只股票为正年份比例的中位数（读 final_rules.parquet）。"""
    d = pd.read_parquet(OUT / "final_rules.parquet")
    d = d[d.case.isin(["711", "另外249"])]
    w = d.pivot_table(index=["case", "structure", "code", "window"], columns="rule", values="pnl").reset_index()
    w["dn"], w["d1"] = (w["新规则"] - w.daily) * 1e4, (w["第一版"] - w.daily) * 1e4
    out = []
    for (case, st), h in w.groupby(["case", "structure"]):
        g = h.groupby("code").agg(m=("dn", "mean"), m1=("d1", "mean"), pos=("dn", lambda x: (x > 0).mean()))
        out.append(dict(sample=case, structure=st, n=len(g), share_pos=(g.m > 0).mean(), share_pos_v1=(g.m1 > 0).mean(),
                        median=g.m.median(), p10=g.m.quantile(0.1), p90=g.m.quantile(0.9), median_pos_years=g.pos.median()))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "final_per_stock.csv", index=False)
    return o


def persistence():
    """按股票看前后两半（2018–2021 vs 2022–2025）的增益是否持续：秩相关，以及按前一半分五档时后一半的平均。"""
    d = pd.read_parquet(OUT / "final_rules.parquet")
    d = d[d.case == "711"]
    w = d.pivot_table(index=["structure", "code", "window"], columns="rule", values="pnl").reset_index()
    w["dn"] = (w["新规则"] - w.daily) * 1e4
    out = []
    for st, h in w.groupby("structure"):
        a = h[h.window.isin(["2018", "2019", "2020", "2021"])].groupby("code").dn.mean()
        b = h[h.window.isin(["2022", "2023", "2024", "2025"])].groupby("code").dn.mean()
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
        q = pd.qcut(j.a.rank(method="first"), 5, labels=False)
        g = j.groupby(q).b.mean()
        out.append(dict(structure=st, spearman=j.a.corr(j.b, method="spearman"), **{f"q{i + 1}": g[i] for i in range(5)}))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "final_persistence.csv", index=False)
    return o


def plot(dr):
    plt = G._style()
    fig, ax = plt.subplots(2, len(FEATS), figsize=(15, 6.6), sharey="row")
    for i, st in enumerate(("snowball", "call")):
        for j, (f, lab) in enumerate(FEATS):
            g = dr[(dr.structure == st) & (dr.feature == f)]
            x = ax[i, j]
            k = np.arange(len(g))
            x.bar(k - 0.2, g.saved, 0.38, color=G.C_DAILY, label="省下的手续费")
            x.bar(k + 0.2, g.expo, 0.38, color=G.C_OPT, label="暴露损益")
            x.plot(k, g.dpnl, "o-", color=G.INK, ms=4, lw=1.2, label="合计")
            x.axhline(0, color=G.INK2, lw=0.8)
            fmt = (lambda v: f"{v:.0%}") if f == "ret_y" else (lambda v: f"{v:.0f}") if f == "n_strong" else \
                (lambda v: f"{v:.1f}") if f == "adv" else (lambda v: f"{v:.3f}") if f == "tick_sd" else (lambda v: f"{v:.2f}")
            x.set_xticks(k, [f"{fmt(a)}~\n{fmt(b)}" for a, b in zip(g.lo, g.hi)], fontsize=6.5)
            x.set_title(f"{G.ST_LABEL[st]} · {lab}", loc="left", fontsize=8)
            if j == 0:
                x.set_ylabel("相对每日对冲（bp/年）")
            if i == 0 and j == 0:
                x.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "fig11_final_drivers.png")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    if "plot" in sys.argv:
        plot(pd.read_csv(OUT / "final_drivers.csv"))
        sys.exit()
    if "iv" in sys.argv:
        print(iv_table().round(2).to_string(index=False))
        sys.exit()
    if "stock" in sys.argv:
        print(per_stock().round(3).to_string(index=False))
        print(persistence().round(3).to_string(index=False))
        sys.exit()
    pd.set_option("display.width", 200)
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=4):
            rows += r
    d = pd.DataFrame(rows)
    feats = pd.read_parquet(OUT / "features.parquet")
    d = d.merge(feats[["code", "window", "structure", "vr5", "ret_y", "rv", "iv"]], on=["code", "window", "structure"])
    d["vol_ratio"] = d.rv / d.iv
    d.to_parquet(OUT / "final_drivers.parquet")
    out = []
    for st, h in d.groupby("structure"):
        for f, _ in FEATS:
            b = pd.qcut(h[f].rank(method="first"), 5, labels=False)
            g = h.groupby(b).agg(lo=(f, "min"), hi=(f, "max"), n=("dpnl", "size"), dpnl=("dpnl", "mean"), saved=("saved", "mean"),
                                 expo=("expo", "mean"), worst5=("dpnl", lambda s: np.percentile(s, 5)),
                                 neg_share=("dpnl", lambda s: (s < 0).mean()))
            out.append(g.reset_index(names="bucket").assign(structure=st, feature=f))
    dr = pd.concat(out, ignore_index=True)
    dr.to_csv(OUT / "final_drivers.csv", index=False)
    plot(dr)
    print(dr.round(3).to_string(index=False))
    print(d.groupby("structure")[["dpnl", "saved", "expo"]].mean().round(1))
    iv_table()
