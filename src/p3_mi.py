"""第 46 步：宏观 / 行业 / 新闻特征（2026-11-03，事先定，见 docs/第三阶段_研究日志.md）。都在 t 日收盘时已知。

M：大盘当天 z、大盘 5 日涨跌、大盘波动分位、QVIX 分位、QVIX 对数变化、EPU 分位、明天有宏观数据、最近 60 天延续强弱；
I：行业（去掉本股）当天 z、行业 5 日涨跌、本股相对行业的 z、行业涨停占比 − 跌停占比；
N：业绩预告 / 快报反应日（±1）、其他公告反应日（±1）、昨天龙虎榜净买占比、昨天龙虎榜机构买（+1）/ 卖（−1）、昨天溢价 / 折价大宗（±1）、未来 5 天解禁（−1）。

python -m src.p3_mi screen        # 初筛 → p3/mi_screen.csv
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import grid711 as G
from . import stock_pipeline as P
from .band_econ import _init
from .data import blended_hv
from .p3 import OUTD

M = ["m_z", "m_tr5", "mvol_pct", "qvix_pct", "qvix_chg", "epu_pct", "macro_tmr", "cont60"]
I = ["i_z", "i_tr5", "rel_z", "i_breadth"]
N = ["ann_e", "ann_a", "lhb_net", "lhb_inst", "blk", "rel5"]
EXTRA = M + I + N
DISCRETE = ("macro_tmr", "ann_e", "ann_a", "lhb_inst", "blk", "rel5")
_C = {}


def market():
    if "M" not in _C:
        from .p3_step23 import reaction_days
        rs = pd.read_parquet(OUTD / "risk_states.parquet").set_index("date")
        sd = (rs.mkt_vol20 / np.sqrt(C.DAYS)).shift(1)
        m = pd.DataFrame(index=rs.index)
        m["m_z"] = (rs.mkt_r / sd).clip(-6, 6)
        m["m_tr5"] = rs.mkt_r.rolling(5, min_periods=3).sum().clip(-0.2, 0.2)
        m["mvol_pct"] = rs.mvol_pct
        m["qvix_pct"] = rs.qvix_pct
        m["qvix_chg"] = np.log(rs.qvix).diff().clip(-0.5, 0.5)
        m["epu_pct"] = rs.epu_pct
        cal = pd.read_csv(C.DATA_DIR / "macro_calendar.csv", parse_dates=["date"], encoding="utf-8-sig")
        R = set(reaction_days(cal, rs.index).R)
        nxt = pd.Series(rs.index, index=rs.index).shift(-1)
        m["macro_tmr"] = nxt.isin(R).astype(float).values
        s = pd.read_parquet(OUTD / "cont_regime.parquet").s
        m["cont60"] = (s.reindex(m.index) * 10).clip(-3, 3)
        _C["M"] = m
    return _C["M"]


def _events():
    if "E" not in _C:
        e = pd.read_parquet(OUTD / "events_ts.parquet")
        e["k"] = np.where(e.cls.str.startswith(("E1", "E2")), "ann_e", "ann_a")
        _C["E"] = {c: g for c, g in e.groupby("code")}
        b = pd.read_parquet(OUTD / "events_new.parquet")
        b = b[b.cls.str.startswith("B")]
        _C["B"] = {c: g for c, g in b.groupby("code")}
        l = pd.read_csv(C.DATA_DIR / "lhb.csv", dtype={"代码": str}, encoding="utf-8-sig", usecols=["代码", "上榜日", "解读", "净买额占总成交比"], parse_dates=["上榜日"])
        l["inst"] = np.where(l.解读.str.contains("机构买入", na=False), 1.0, np.where(l.解读.str.contains("机构卖出", na=False), -1.0, 0.0))
        l = l.groupby(["代码", "上榜日"]).agg(net=("净买额占总成交比", "mean"), inst=("inst", "sum")).reset_index()
        _C["L"] = {c: g.set_index("上榜日") for c, g in l.groupby("代码")}
    return _C["E"], _C["B"], _C["L"]


def stock_feats(code, close, F):
    """返回与 close.index 对齐的 DataFrame（EXTRA 列）。F 要有 rel（第 4 步的解禁前 5 天，−1）。"""
    from .p3_step16 import _waves
    idx = close.index
    out = market().reindex(idx)
    r = np.log(close).diff()
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1)
    cm = pd.read_parquet(OUTD / "comove.parquet", filters=[("code", "==", code)], columns=["date", "rind"]).set_index("date").rind.reindex(idx)
    sdi = cm.rolling(60, min_periods=40).std().shift(1)
    out["i_z"] = (cm / sdi).clip(-6, 6)
    out["i_tr5"] = cm.rolling(5, min_periods=3).sum().clip(-0.2, 0.2)
    out["rel_z"] = ((r - cm) / sd).clip(-6, 6)
    w = _waves(code)
    out["i_breadth"] = (w.ind_up - w.ind_dn).reindex(idx) if w is not None else 0.0
    E, B, L = _events()
    for k in ("ann_e", "ann_a"):
        g = E.get(code)
        s = g[g.k == k].groupby("R").sign.sum() if g is not None else pd.Series(dtype=float)
        out[k] = np.sign(s.reindex(idx).fillna(0.0)).values
    g = B.get(code)
    out["blk"] = np.sign(g.groupby("R").sign.sum().reindex(idx).fillna(0.0)).values if g is not None else 0.0
    g = L.get(code)
    if g is not None:                                  # 龙虎榜收盘后公布：第 d 天上榜，第 d+1 天收盘才用
        gg = g.reindex(idx)
        out["lhb_net"] = (gg.net / 10).clip(-1, 1).shift(1).values
        out["lhb_inst"] = np.sign(gg.inst).shift(1).values
    else:
        out["lhb_net"], out["lhb_inst"] = 0.0, 0.0
    out["rel5"] = F["rel"].reindex(idx).values if "rel" in F else 0.0
    return out[EXTRA].astype(float).fillna(0.0)


def features(code, close, amount, F):
    """供 p3 框架调用：把 EXTRA 各列作为 Series 放进 F（前缀 mi_）。"""
    x = stock_feats(code, close, F)
    return {f"mi_{k}": x[k] for k in EXTRA}


def extra_np(p, F):
    return np.column_stack([F[f"mi_{k}"].reindex(p.index).fillna(0.0).values for k in EXTRA]).astype(np.float32)


# ── 初筛 ──
def _panel(code):
    from . import p3
    from . import p3_dl4 as D4
    close, amount = P._load(code)
    if len(close) < 300:
        return None
    F = p3.base_features(code, close, amount)
    F.update(D4.features(code, close, amount, F))
    x = stock_feats(code, close, F)
    r = np.log(close).diff()
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1)
    z = (r / sd).clip(-8, 8)
    d = x.assign(code=code, z1=z.shift(-1), sg=np.sign(r), lim=F["lim"].values)
    d = d[(d.index >= "2016-01-01") & (d.lim == 0) & d.z1.notna()]
    return d.reset_index().rename(columns={"index": "date"})


def screen():
    codes = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    from . import p3
    with Pool(12, initializer=p3._initw) as pool:
        d = pd.concat([x for x in pool.map(_panel, codes, chunksize=8) if x is not None], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"])
    d["y_cont"] = d.sg * d.z1
    rows = []
    import statsmodels.api as sm
    for f in EXTRA:
        for tgt in ("方向", "延续"):
            y = d.z1 if tgt == "方向" else d.y_cont
            x = d[f] if (tgt == "方向" or f in M) else d[f] * d.sg       # 市场层面的特征本身不分股票，延续看截面平均的 sign·z 对它回归
            sx = x.std()
            if not np.isfinite(sx) or sx == 0:
                continue
            g = pd.DataFrame(dict(date=d.date, y=y, x=x / sx))
            if f in M:                                 # 市场层面：截面平均对特征的时间序列回归
                ts = g.groupby("date").agg(y=("y", "mean"), x=("x", "mean"))
                res = sm.OLS(ts.y, sm.add_constant(ts.x)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
                b, t = res.params["x"], res.tvalues["x"]
                yr = ts.groupby(ts.index.year).apply(lambda h: np.polyfit(h.x, h.y, 1)[0] if h.x.std() > 0 else np.nan)
            else:                                      # 个股层面：Fama–MacBeth
                def slope(h):
                    v = h.x.var()
                    return ((h.x - h.x.mean()) * (h.y - h.y.mean())).mean() / v if v > 1e-12 and len(h) > 30 else np.nan
                sl = g.groupby("date").apply(slope).dropna()
                b, t = sl.mean(), sl.mean() / sl.std() * np.sqrt(len(sl))
                yr = sl.groupby(sl.index.year).mean()
            same = int((np.sign(yr.loc[2018:2025]) == np.sign(b)).sum())
            rows.append(dict(feature=f, group="M" if f in M else ("I" if f in I else "N"), target=tgt, coef_sigma=b, t=t, same_sign_18_25=same,
                             y2016=yr.get(2016, np.nan), y2017=yr.get(2017, np.nan), nonzero=float((d[f] != 0).mean())))
    t = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests
    p = 2 * (1 - __import__("scipy").stats.norm.cdf(t.t.abs()))
    t["p_bhy"] = multipletests(p, method="fdr_by")[1]
    t["pass"] = (t.t.abs() >= 3) & (t.same_sign_18_25 >= 7) & (np.sign(t.y2016) == np.sign(t.coef_sigma)) & (np.sign(t.y2017) == np.sign(t.coef_sigma)) \
        & (t.coef_sigma.abs() >= 0.02) & (t.p_bhy < 0.05)
    t.to_csv(OUTD / "mi_screen.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    {"screen": screen}[sys.argv[1]]()
