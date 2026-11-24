"""带教参考思路 1：t+1 到 t+7 的走势统计（711 只深市个股，2016-01 至 2026-10，逐年）。

对每个交易日 t，看之后 h 天（h = 1…7）的累计涨跌 F_h = r_{t+1} + … + r_{t+h}：
  - 延续还是回头：sign(r_t) · F_h / σ_t 的平均（> 0 延续、< 0 回头），以及 F_h 与 r_t 同号的比例；
    分原始收益和个股部分（减去 711 只等权大盘收益）。
  - 按 t 日是哪类日子分开：涨跌停日；大涨大跌（|涨跌| > 2σ，非涨跌停）；收盘位置 > 0.8（且成交额 ≥ 1 亿、|涨跌| ≤ 2σ，即强收日）；其他日子。
  - 风险：|F_h| / σ_t 的 95%、99% 分位（与 √h 比较）。
  - 方差比 VR(h) = Var(h 日收益) / (h × Var(1 日收益))，每只股票每年算一次取中位数；711 只等权大盘每年一次。
对冲的含义：今天的涨跌让对冲缺了 Γ·ΔS 的一截。short γ（卖出 call）不调的话，这截净 delta 与今天涨跌反号，
之后 h 天回头就赚、延续就亏；long γ（卖出雪球）反过来。

python -m src.tplus_stats
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .band_econ import _init, _M, MKT
from .call_check_size import _features

H = 7
OUTD = G.OUT / "tplus"
CATS = ["涨跌停", "大涨大跌 >2σ", "收盘位置 >0.8", "其他日子"]
QBINS = np.linspace(0, 20, 2001)                     # |F_h|/σ 的直方图（0.01σ 一格）


def _vr(x, h):
    x = x[np.isfinite(x)]
    if len(x) < 60:
        return np.nan
    s = np.convolve(x, np.ones(h), "valid")
    return float(np.var(s, ddof=1) / (h * np.var(x, ddof=1)))


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    r, z, al, ok, zb, sg = _features(code, close, amount)
    lim = P._limit_dir(code, r.fillna(0.0)) != 0
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1).values
    rv = r.values
    rm = _M["rm"].reindex(close.index).values
    xi = rv - rm
    n = len(rv)
    yr = close.index.year.values
    cat = np.select([lim, (np.abs(z) > 2) & ~lim, ok & (al > 0.8)], [0, 1, 2], 3)
    valid = np.isfinite(rv) & np.isfinite(sd) & (sd > 0) & (sg != 0) & (close.index >= "2016-01-01")
    rows, hist = [], {}
    cs_r = np.r_[0.0, np.nancumsum(np.nan_to_num(rv))]
    cs_x = np.r_[0.0, np.nancumsum(np.nan_to_num(xi))]
    for h in range(1, H + 1):
        t = np.arange(n - h)
        F = cs_r[t + h + 1] - cs_r[t + 1]                # r_{t+1} … r_{t+h}
        Fx = cs_x[t + h + 1] - cs_x[t + 1]
        m = valid[t]
        s = sg[t]
        a = s * F / sd[t]
        ax = s * Fx / sd[t]
        df = pd.DataFrame(dict(year=yr[t], cat=cat[t], a=a, ax=ax, cont=(np.sign(F) == s).astype(float),
                               contx=(np.sign(Fx) == s).astype(float), absF=np.abs(F) / sd[t]))[m & np.isfinite(a) & np.isfinite(ax)]
        g = df.groupby(["year", "cat"]).agg(n=("a", "size"), sa=("a", "sum"), sa2=("a", lambda v: (v ** 2).sum()), sax=("ax", "sum"),
                                            sax2=("ax", lambda v: (v ** 2).sum()), cont=("cont", "sum"), contx=("contx", "sum")).reset_index()
        g["h"] = h
        rows.append(g)
        for y, gy in df.groupby("year"):
            hist[(int(y), h)] = np.histogram(np.clip(gy.absF.values, 0, 19.999), QBINS)[0]
    vr = []
    for y in range(2016, 2027):
        x = rv[(yr == y)]
        vr.append(dict(code=code, year=y, **{f"vr{h}": _vr(x, h) for h in range(2, H + 1)}))
    return pd.concat(rows), hist, pd.DataFrame(vr)


def summarize(acc, hist):
    acc = acc.groupby(["year", "cat", "h"], as_index=False).sum()
    acc["cat"] = acc["cat"].map(dict(enumerate(CATS)))

    def fin(g):
        n = g.n.sum()
        ma, max_ = g.sa.sum() / n, g.sax.sum() / n
        return pd.Series(dict(n=n, cont_sigma=ma, se=np.sqrt(max(g.sa2.sum() / n - ma ** 2, 0) / n), cont_sigma_idio=max_,
                              se_idio=np.sqrt(max(g.sax2.sum() / n - max_ ** 2, 0) / n),
                              p_same=g.cont.sum() / n, p_same_idio=g.contx.sum() / n))

    per = []
    for lab, ys in (("2018 以后", range(2018, 2027)), ("2016–2017", (2016, 2017))):
        h = acc[acc.year.isin(ys)]
        t = h.groupby(["cat", "h"]).apply(fin).reset_index()
        t2 = h.groupby("h").apply(fin).reset_index().assign(cat="全部日子")
        per.append(pd.concat([t, t2]).assign(period=lab))
    overall = pd.concat(per)
    yearly = pd.concat([acc.groupby(["year", "h"]).apply(fin).reset_index().assign(cat="全部日子"),
                        acc.groupby(["year", "cat", "h"]).apply(fin).reset_index()])
    q = []
    for (y, h), c in hist.items():
        q.append(dict(year=y, h=h, counts=c))
    qd = pd.DataFrame(q)
    tails = []
    for lab, ys in (("2018 以后", range(2018, 2027)), ("全部年份", range(2016, 2027))):
        for h in range(1, H + 1):
            c = np.sum([r.counts for r in qd[(qd.h == h) & qd.year.isin(ys)].itertuples()], axis=0)
            cdf = np.cumsum(c) / c.sum()
            tails.append(dict(period=lab, h=h, q95=QBINS[1:][np.searchsorted(cdf, 0.95)], q99=QBINS[1:][np.searchsorted(cdf, 0.99)],
                              q999=QBINS[1:][np.searchsorted(cdf, 0.999)], sqrt_h=np.sqrt(h)))
    return overall, yearly, pd.DataFrame(tails)


if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True)
    codes = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    accs, hist, vrs = [], {}, []
    with Pool(12, initializer=_init) as pool:
        for res in pool.imap_unordered(process, codes, chunksize=8):
            if res is None:
                continue
            a, hh, v = res
            accs.append(a)
            vrs.append(v)
            for k, c in hh.items():
                hist[k] = hist.get(k, 0) + c
    acc = pd.concat(accs)
    overall, yearly, tails = summarize(acc, hist)
    overall.to_csv(OUTD / "tplus_overall.csv", index=False)
    yearly.to_csv(OUTD / "tplus_yearly.csv", index=False)
    tails.to_csv(OUTD / "tplus_tails.csv", index=False)
    vr = pd.concat(vrs)
    vr.to_csv(OUTD / "tplus_vr_stocks.csv", index=False)
    vrm = vr.groupby("year")[[f"vr{h}" for h in range(2, H + 1)]].median()
    rm = pd.read_parquet(MKT).rm.dropna()                      # 主进程里 _M 没有初始化
    mk = pd.DataFrame({y: {f"vr{h}": _vr(rm[rm.index.year == y].values, h) for h in range(2, H + 1)} for y in range(2016, 2027)}).T
    vrm.assign(what="个股中位数").reset_index().rename(columns={"index": "year"}).to_csv(OUTD / "tplus_vr_years.csv", index=False)
    mk.assign(what="711 只等权大盘").rename_axis("year").reset_index().to_csv(OUTD / "tplus_vr_market.csv", index=False)
    pd.set_option("display.width", 250)
    o = overall[overall.period == "2018 以后"]
    print(o.pivot_table(index="cat", columns="h", values="cont_sigma").round(3).to_string())
    print(o.pivot_table(index="cat", columns="h", values="cont_sigma_idio").round(3).to_string())
    print(o.pivot_table(index="cat", columns="h", values="p_same").round(3).to_string())
    print(o[o.h == 1][["cat", "n"]].to_string())
    print(tails.round(2).to_string())
    print("个股 VR 中位数\n", vrm.round(3).to_string())
    print("大盘 VR\n", mk.round(3).to_string())
