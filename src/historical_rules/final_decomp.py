"""最终规则的暴露损益从哪来：暴露损益 = Σ 昨日净 delta × 今日 ΔS（每日对冲 ≡ 0），拆成
  方向 = 全年平均净 delta × 全年 ΔS（偏多 / 偏空 × 当年涨跌；样本只有存活股票，偏多会沾上存活偏差）；
  择时 = 其余（净 delta 随路径的变化与之后涨跌的关系：带宽让 gamma 跑、强收日的反转）。
同时把每天的 ΔS 换成去掉当年平均涨跌的版本重算（去趋势），看去掉漂移后还剩多少；
再把 ΔS 拆成市场部分（当年 beta × 711 只等权收益）和个股部分，看暴露损益来自大盘走势还是个股自己。
规则：卖出雪球 WW γ30 + 上限 5%（基准）、最终规则；卖出 call 最终规则。711 只，只有手续费。
gamma：卖出雪球 WW γ10 / 30 / 100 / 300（+ 上限 5%），各自加不加强收条件。

python -m src.final_decomp            # 最终规则，并画图 12
python -m src.final_decomp gamma      # 带宽扫描
python -m src.final_decomp plot
python -m src.final_decomp autocorr   # 等权市场收益的自相关 / 方差比
"""
from dataclasses import replace
from multiprocessing import Pool

import sys

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .final_rules import RULES, W30, strong_dir

OUT = G.OUT
MKT = OUT / "mkt_ew_ret.parquet"
_M = {}


def market_returns(codes):
    """711 只的等权日收益（市场因子）。"""
    r = pd.DataFrame({c: np.log(P._load(c)[0]).diff() for c in codes})
    m = r.mean(axis=1, skipna=True).rename("rm").to_frame()
    m.to_parquet(MKT)


def market_autocorr():
    """711 只等权市场收益的一阶自相关与 5 / 10 日方差比（全样本、逐年）：带宽的市场部分 ≈ gamma × (多日方差 − 日方差之和)。"""
    m = pd.read_parquet(MKT).rm.dropna()
    m = m[m.index >= "2018-01-01"]

    def vr(x, k):
        xk = x.rolling(k).sum().iloc[k - 1::k]
        return xk.var() / (k * x.var())

    rows = [dict(period="全样本", ac1=m.autocorr(1), vr5=vr(m, 5), vr10=vr(m, 10))]
    rows += [dict(period=str(y), ac1=h.autocorr(1), vr5=vr(h, 5), vr10=vr(h, 10)) for y, h in m.groupby(m.index.year)]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "mkt_autocorr.csv", index=False)
    return out


def _init(sweep=False):
    P._init()
    _M["rm"] = pd.read_parquet(MKT).rm
    _M["sweep"] = sweep


GAMMAS = (10, 30, 100, 300)
SWEEP = [r for g in GAMMAS for r in (replace(W30, name=f"WW γ{g} + 上限 5%", gamma_ra=g),
                                    replace(W30, name=f"WW γ{g} + 上限 5% + 条件", gamma_ra=g, state_col="dir", state_mode="force"))]


def process(code):
    close, amount = P._load(code)
    vol = blended_hv(close)
    dirs = strong_dir(code, close, amount)
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            p["dir"] = dirs[st].reindex(widx).values
            dS = np.r_[0.0, np.diff(p.S.values)]
            dS_dt = dS - np.r_[0.0, np.full(len(dS) - 1, dS[1:].mean())]          # 去掉当年平均每日涨跌
            rs, rm = p.ret.values[1:], _M["rm"].reindex(p.index).fillna(0.0).values[1:]
            bta = np.cov(rs, rm)[0, 1] / np.var(rm, ddof=1)                      # 当年 beta（事后，只用于拆分）
            dS_m = np.r_[0.0, p.S.values[:-1] * (np.exp(bta * rm) - 1)]            # ΔS 的市场部分
            a = run_rule(p, rules[0], C.COST_BASE)
            todo = (SWEEP if st == "snowball" else []) if _M.get("sweep") else ([W30] if st == "snowball" else []) + [rules[2]]
            for rule in todo:
                b = run_rule(p, rule, C.COST_BASE)
                nd = np.r_[0.0, b.net_delta.values[:-1] / p.S.values[:-1]]          # 份数口径的昨日净 delta
                expo = float((b.gross_pnl - a.gross_pnl).sum())
                beta = nd[1:].mean() * dS[1:].sum()
                out.append(dict(code=code, window=w, structure=st, rule=rule.name, saved=(a.cost.sum() - b.cost.sum()) * 1e4,
                                expo=expo * 1e4, beta=beta * 1e4, timing=(expo - beta) * 1e4,
                                expo_detrended=float((nd * dS_dt).sum()) * 1e4, expo_check=float((nd * dS).sum()) * 1e4,
                                expo_mkt=float((nd * dS_m).sum()) * 1e4, expo_idio=float((nd * (dS - dS_m)).sum()) * 1e4,
                                mean_nd=float(b.net_delta.mean()) * 1e2))        # S 已按期初归一，净 delta 即占名义本金
    return out


def plot():
    plt = G._style()
    d = pd.read_parquet(OUT / "final_decomp.parquet")
    panels = [("snowball", "ww_g30+上限5.0%", "卖出雪球 · 基准 WW γ30 + 上限 5%（不加条件）"),
              ("snowball", "新规则", "卖出雪球 · 最终规则"), ("call", "新规则", "卖出 call · 最终规则")]
    parts = [("saved", "省下的手续费", G.C_DAILY), ("expo_idio", "暴露损益 · 个股部分", G.C_OPT), ("expo_mkt", "暴露损益 · 市场部分", "#1baf7a")]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    lab = {w: ("近1年" if w == "last1y" else w) for w in G.YEARS}
    for x, (st, rule, title) in zip(ax, panels):
        y = d[(d.structure == st) & (d.rule == rule)].groupby("window")[[c for c, _, _ in parts]].mean().reindex(G.YEARS)
        k = np.arange(len(y))
        for i, (c, name, col) in enumerate(parts):
            x.bar(k + (i - 1) * 0.27, y[c], 0.25, color=col, label=name)
        x.axhline(0, color=G.INK2, lw=0.8)
        x.set_xticks(k, [lab[w] for w in y.index], fontsize=8)
        m = y.mean()
        x.set_title(f"{title}\n平均：手续费 {m.saved:+.0f} · 个股 {m.expo_idio:+.0f} · 市场 {m.expo_mkt:+.0f}（bp/年）", loc="left", fontsize=9)
    ax[0].set_ylabel("相对每日对冲（bp/年）")
    ax[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig12_final_decomp.png")
    plt.close(fig)


if __name__ == "__main__":
    if "plot" in sys.argv:
        plot()
        sys.exit()
    if "autocorr" in sys.argv:
        print(market_autocorr().round(3).to_string(index=False))
        sys.exit()
    pd.set_option("display.width", 200)
    sweep = "gamma" in sys.argv
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    if not MKT.exists():
        P._init()
        market_returns(codes)
    rows = []
    with Pool(12, initializer=_init, initargs=(sweep,)) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=4):
            rows += r
    d = pd.DataFrame(rows)
    if sweep:
        d.to_parquet(OUT / "final_decomp_gamma.parquet")
        d["t"] = d.saved + d.expo
        o = d.groupby("rule")[["saved", "expo_idio", "expo_mkt"]].mean()
        o["dpnl"] = d.groupby("rule").t.mean()                   # 合计 = 省下的手续费 + 暴露损益（市场 + 个股之外还有很小的资金成本差）
        yi = d.groupby(["rule", "window"]).expo_idio.mean().unstack()
        ym = d.groupby(["rule", "window"]).expo_mkt.mean().unstack()
        yt = d.groupby(["rule", "window"]).t.mean().unstack()
        o["idio_years_pos"], o["idio_worst"] = (yi > 0).sum(axis=1), yi.min(axis=1)
        o["mkt_worst"], o["total_worst"], o["total_years_pos"] = ym.min(axis=1), yt.min(axis=1), (yt > 0).sum(axis=1)
        o["sd_total"] = d.groupby("rule").t.std()
        o = o.reindex([r.name for r in SWEEP])
        o.reset_index().to_csv(OUT / "final_decomp_gamma.csv", index=False)
        print(o.round(1).to_string())
        sys.exit()
    d.to_parquet(OUT / "final_decomp.parquet")
    cols = ["saved", "expo", "beta", "timing", "expo_detrended", "expo_check", "expo_mkt", "expo_idio", "mean_nd"]
    t = d.groupby(["structure", "rule"])[cols].mean()
    y = d.groupby(["structure", "rule", "window"])[["expo", "beta", "timing", "expo_mkt", "expo_idio"]].mean().unstack("window")
    t.reset_index().to_csv(OUT / "final_decomp.csv", index=False)
    y.stack("window").reset_index().to_csv(OUT / "final_decomp_years.csv", index=False)
    print(t.round(1).to_string())
    print(y.round(1).T.to_string())
    plot()
