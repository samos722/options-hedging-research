"""第三阶段第 13 步：当天涨跌里有多少是跟着大盘、行业走的（2026-11-02，事先定，见 docs/第三阶段_研究日志.md）。

分解（全部 963 只深市股票，前复权日收益）：大盘 r_m = 当天等权平均（去掉本股）；行业 r_ind = 同一证监会行业等权平均（去掉本股，
至少 5 只别的股票，不够用门类，门类也不够记缺失）。行业按时点取：711 只用 industry_history（最早一条之前用最早一条），其余用 stock_info。
  g1 = sign(r_t) × r_m,t / σ        跟大盘一起动
  g2 = sign(r_t) × (r_ind,t − r_m,t) / σ   跟行业一起动（大盘之外）
因变量：对齐次日原始收益 sign(r_t)·r_t+1/σ；另报对齐次日个股部分 sign(r_t)·(r_t+1 − r_m,t+1)/σ。控制同第 4 步。

python -m src.p3_step13 build     # 生成 p3/comove.parquet（date, code, rm, rind）
python -m src.p3_step13 screen
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from . import limits
from .band_econ import _init
from .p3_limits_screen import _fit

OUTD = G.OUT / "p3"
MIN_PEERS = 5
FACT = [("g1", "跟大盘一起动"), ("g2", "跟行业一起动（大盘之外）")]


def _ret(code):
    close, _ = P._load(code)
    return np.log(close).diff().rename(code)


def _industry_frame(codes, dates):
    """date × code 的行业 / 门类（按时点）。"""
    h = pd.read_csv(C.DATA_DIR / "industry_history.csv", dtype={"code": str}, parse_dates=["date"], encoding="utf-8-sig")
    info = pd.read_csv(P.INFO_FILE, dtype={"code": str}, encoding="utf-8-sig").set_index("code")
    i2s = h.drop_duplicates("industry").set_index("industry").sector
    ind = pd.DataFrame(index=dates, columns=codes, dtype=object)
    sec = pd.DataFrame(index=dates, columns=codes, dtype=object)
    for c in codes:
        hc = h[h.code == c].sort_values("date")
        if len(hc):
            k = np.maximum(hc.date.searchsorted(dates, side="right") - 1, 0)
            ind[c] = hc.industry.values[k]
            sec[c] = hc.sector.values[k]
        elif c in info.index:
            ind[c] = info.at[c, "industry"]
            sec[c] = i2s.get(info.at[c, "industry"], None)
    return ind, sec


def _loo(R, grp):
    """按组（每天每只股票的组标签）算去掉本股的等权平均和别的股票个数。"""
    mean = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
    peers = pd.DataFrame(0, index=R.index, columns=R.columns)
    labels = pd.unique(grp.values.ravel())
    Rv, Gv = R.values, grp.values
    for g in labels:
        if g is None or (isinstance(g, float) and np.isnan(g)):
            continue
        m = (Gv == g)
        x = np.where(m & np.isfinite(Rv), Rv, 0.0)
        n = (m & np.isfinite(Rv)).sum(1, keepdims=True)
        s = x.sum(1, keepdims=True)
        own = np.isfinite(Rv) & m
        cnt = n - own
        val = (s - x) / np.where(cnt > 0, cnt, np.nan)
        mean.values[m] = val[m]
        peers.values[m] = cnt[m]
    return mean, peers


def build():
    codes = pd.read_csv(P.INFO_FILE, dtype={"code": str}, encoding="utf-8-sig").code.tolist()
    codes = [c for c in codes if (P.STOCK_DIR / f"{c}.csv").exists()]
    with Pool(12, initializer=_init) as pool:
        R = pd.concat(pool.map(_ret, codes, chunksize=16), axis=1)
    R = R[R.index >= "2015-06-01"]
    R = R.where(R.abs() < 0.25)                        # 复权缺口等异常值
    n = R.notna().sum(1)
    rm = (R.sum(1).values[:, None] - R.fillna(0.0).values) / np.maximum(n.values[:, None] - R.notna().values, 1)
    rm = pd.DataFrame(rm, index=R.index, columns=R.columns)
    ind, sec = _industry_frame(R.columns.tolist(), R.index)
    mi, ni = _loo(R, ind)
    ms, ns = _loo(R, sec)
    rind = mi.where(ni >= MIN_PEERS, ms.where(ns >= MIN_PEERS))
    src = pd.DataFrame(np.where(ni >= MIN_PEERS, 1, np.where(ns >= MIN_PEERS, 2, 0)), index=R.index, columns=R.columns)
    out = pd.DataFrame(dict(rm=rm.stack(dropna=False), rind=rind.stack(dropna=False), src=src.stack(dropna=False)))
    out.index.names = ["date", "code"]
    out = out.reset_index()
    out = out[np.isfinite(out.rm)]
    out.to_parquet(OUTD / "comove.parquet")
    print(out.shape, out.src.value_counts(normalize=True).round(3).to_dict())


_CM = None


def comove(code):
    global _CM
    if _CM is None:
        _CM = pd.read_parquet(OUTD / "comove.parquet")
        _CM = {c: g.set_index("date")[["rm", "rind"]] for c, g in _CM.groupby("code")}
    return _CM.get(code)


def features_panel(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    idx = close.index
    L = limits.limit_prices(code)
    lim = L.lim.reindex(idx).fillna(0).values if L is not None else np.zeros(len(idx))
    r = np.log(close).diff()
    rv = r.values
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1).values
    o = pd.read_csv(C.DATA_DIR / "stocks_ohlc" / f"{code}.csv", parse_dates=["date"]).set_index("date").reindex(idx)
    h, l, c = o.high.values, o.low.values, o.close.values
    cm = comove(code).reindex(idx)
    with np.errstate(invalid="ignore", divide="ignore"):
        clv = np.where(h > l, (c - l) / np.where(h > l, h - l, 1), np.nan)
        sg = np.sign(np.nan_to_num(rv))
        al = np.where(sg > 0, clv, 1 - clv)
        g1 = sg * cm.rm.values / sd
        g2 = sg * (cm.rind.values - cm.rm.values) / sd
    rn1 = np.r_[rv[1:], np.nan]
    rm1 = np.r_[cm.rm.values[1:], np.nan]
    adv = amount.rolling(20, min_periods=5).mean().shift(1).reindex(idx).values
    d = pd.DataFrame(dict(code=code, date=idx, lim=lim, sg=sg, al=al, z=rv / sd, y=rn1 / sd, yi=(rn1 - rm1) / sd, g1=g1, g2=g2, adv=adv))
    return d[(d.date >= "2016-02-01") & (d.lim == 0) & (d.sg != 0) & np.isfinite(d.al) & np.isfinite(d.z) & np.isfinite(d.y)
             & (d.z.abs() < 15) & (d.y.abs() < 15)]


def screen():
    codes = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    with Pool(12, initializer=_init) as pool:
        d = pd.concat([x for x in pool.map(features_panel, codes, chunksize=8) if x is not None], ignore_index=True)
    d = d[np.isfinite(d.g1) & np.isfinite(d.g2)].copy()
    m18 = d.date >= "2018-01-01"
    raw = {}
    for f, _ in FACT:
        x = d[f].replace([np.inf, -np.inf], np.nan)
        lo, hi = np.nanpercentile(x[m18], [1, 99])
        x = x.clip(lo, hi)
        raw[f] = x
        d[f] = (x - x[m18].mean()) / x[m18].std()
    d["ya"], d["yia"] = d.sg * d.y, d.sg * d.yi
    d.to_parquet(OUTD / "comove_panel.parquet")
    rows, yrs = [], []
    specs = [(f, name, [f]) for f, name in FACT] + [("g1+g2", "两个一起", ["g1", "g2"])]
    for f, name, cols in specs:
        for yv, ylab in (("ya", "次日原始"), ("yia", "次日个股部分")):
            for per, m in (("2018 以后", m18), ("2016–2017", ~m18), ("2018 以后 · 成交额 ≥ 1 亿", m18 & (d.adv >= 1e8))):
                b, t, n = _fit(d[m], cols, yv, True)
                for j, cc in enumerate(cols):
                    rows.append(dict(spec=f, factor=cc, name=name, y=ylab, period=per, coef=b[j], t=t[j], n=n))
            if len(cols) == 1:
                for yy in range(2018, 2027):
                    hy = d[d.date.dt.year == yy]
                    b, t, _ = _fit(hy, cols, yv, True)
                    yrs.append(dict(spec=f, y=ylab, year=yy, coef=b[0], t=t[0]))
    s = pd.DataFrame(rows)
    yy = pd.DataFrame(yrs)
    s.to_csv(OUTD / "comove_screen.csv", index=False, encoding="utf-8-sig")
    yy.to_csv(OUTD / "comove_screen_years.csv", index=False, encoding="utf-8-sig")
    # 通过标准：单因子、次日原始收益
    main_ = s[(s.spec == s.factor) & (s.y == "次日原始")]
    res = []
    for f, name in FACT:
        a = main_[(main_.factor == f) & (main_.period == "2018 以后")].iloc[0]
        e = main_[(main_.factor == f) & (main_.period == "2016–2017")].iloc[0]
        g = yy[(yy.spec == f) & (yy.y == "次日原始")]
        same = int((np.sign(g.coef) == np.sign(a.coef)).sum())
        res.append(dict(factor=f, name=name, coef=a.coef, t=a.t, years_same=same, n_years=len(g), coef_1617=e.coef, t_1617=e.t,
                        p=2 * stats.norm.sf(abs(a.t))))
    res = pd.DataFrame(res)
    k = len(res)
    cm = np.sum(1.0 / np.arange(1, k + 1))
    order = np.argsort(res.p.values)
    adj, prev = np.empty(k), 1.0
    for rank in range(k, 0, -1):
        i = order[rank - 1]
        prev = min(prev, res.p.values[i] * k * cm / rank)
        adj[i] = prev
    res["p_bhy"] = np.minimum(adj, 1)
    res["pass"] = (res.t.abs() >= 3) & (res.years_same >= 7) & (np.sign(res.coef) == np.sign(res.coef_1617)) & (res.coef.abs() >= 0.02)
    res.to_csv(OUTD / "comove_pass.csv", index=False, encoding="utf-8-sig")
    # 原始单位：最强 20% 的门槛、五分位均值
    q = []
    for f, _ in FACT:
        x = raw[f][m18]
        q.append(dict(factor=f, p80=np.nanpercentile(x, 80), p20=np.nanpercentile(x, 20), sd=x.std()))
        h = d[m18].assign(b=pd.qcut(raw[f][m18], 5, labels=False))
        print(f, "五分位：对齐次日原始 / 个股部分（σ）", h.groupby("b")[["ya", "yia"]].mean().round(4).to_dict())
    pd.DataFrame(q).to_csv(OUTD / "comove_thresholds.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(index=False))
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    {"build": build, "screen": screen}[sys.argv[1]]()
