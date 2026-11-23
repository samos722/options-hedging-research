"""第三阶段第 22 步：带发布时间的公告（2026-11-02，事先定，见 docs/第三阶段_研究日志.md）。

发布时点：盘前 = publishTime 00:00:00、或早于 9:15、或附件上传日期早于 publishTime 日期；盘中 = 9:15–15:00；盘后 = 15:00 以后。
反应日 R：盘前 / 盘中 → 当天（是交易日，否则下一个交易日）；盘后 → 下一个交易日。R 收盘已知，从 R+1 起看。
事件同第 21 步：E1 业绩预告类型、E2 快报增速（按代码 + 日期 ±1 天匹配到深交所公告取时间）；E3 深交所公告标题分类（深市全部，取本研究的 960 只）。

python -m src.p3_step22 events
python -m src.p3_step22 study
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import grid711 as G
from . import limits
from . import stock_pipeline as P
from .band_econ import _init
from .clv_holdout import holdout_codes
from .data import blended_hv
from .p3 import OUTD
from .p3_step13 import comove
from .p3_step21 import GOOD1, BAD1, _tstat


def _tdays():
    return pd.read_parquet(OUTD / "risk_states.parquet").date.pipe(pd.DatetimeIndex).sort_values()


def timing(a):
    pt = pd.to_datetime(a.publishTime, errors="coerce")
    att = pd.to_datetime(a.attach_date, errors="coerce")
    pdate = pt.dt.normalize()
    sec = pt.dt.hour * 3600 + pt.dt.minute * 60 + pt.dt.second
    cls = np.where(sec == 0, np.where(att < pdate, "盘前（前一天上传）", "盘前（只有日期）"),
                   np.where(sec < 9 * 3600 + 15 * 60, "盘前", np.where(sec <= 15 * 3600, "盘中", "盘后")))
    return pdate, pd.Series(cls, index=a.index)


def events():
    a = pd.read_csv(C.DATA_DIR / "szse_announcements.csv", dtype={"code": str}, encoding="utf-8-sig").drop_duplicates("annId")
    a["code"] = a.code.str.zfill(6)
    a["pdate"], a["timing"] = timing(a)
    td = _tdays()
    after = a.timing.values == "盘后"
    pos = np.where(after, td.searchsorted(a.pdate.values, side="right"), td.searchsorted(a.pdate.values, side="left"))
    a = a[pos < len(td)].copy()
    a["R"] = td[pos[pos < len(td)]]
    print("发布时点", a.drop_duplicates("annId").timing.value_counts().to_dict())
    rows = []
    # E1、E2：东方财富的类型 / 增速，匹配深交所公告的时间
    f = pd.read_csv(C.DATA_DIR / "earnings_forecast.csv", dtype={"股票代码": str}, encoding="utf-8-sig")
    f = f[f["预测指标"] == "归属于上市公司股东的净利润"].copy()
    f["sign"] = np.where(f["预告类型"].isin(GOOD1), 1, np.where(f["预告类型"].isin(BAD1), -1, 0))
    x = pd.read_csv(C.DATA_DIR / "earnings_express.csv", dtype={"股票代码": str}, encoding="utf-8-sig")
    g = pd.to_numeric(x["净利润-同比增长"], errors="coerce")
    x["sign"] = np.where(g >= 20, 1, np.where(g <= -20, -1, 0))
    for cls, src, kw in (("E1 业绩预告", f, "业绩预告"), ("E2 业绩快报", x, "业绩快报")):
        src = src[src.sign != 0].copy()
        src["d"] = pd.to_datetime(src["公告日期"], errors="coerce")
        src["code"] = src["股票代码"].str.zfill(6)
        cand = a[a.title.astype(str).str.contains(kw)][["code", "pdate", "R", "timing"]]
        m = src.merge(cand, on="code")
        m["gap"] = (m.pdate - m.d).dt.days
        m = m[m.gap.abs() <= 1]
        m = m.sort_values("gap", key=lambda s: s.abs()).drop_duplicates(["code", "d", "sign"])
        print(cls, "匹配上", len(m), "/", len(src))
        rows.append(pd.DataFrame(dict(code=m.code, R=m.R, cls=cls, sign=m.sign, timing=m.timing)))
    t = a.title.astype(str)
    good = (t.str.contains("回购") & ~t.str.contains("注销")) | t.str.contains("增持")
    bad = t.str.contains("减持|问询函|关注函|立案")
    s = np.where(good & ~bad, 1, np.where(bad & ~good, -1, 0))
    e3 = pd.DataFrame(dict(code=a.code, R=a.R, cls="E3 公告", sign=s, timing=a.timing))
    rows.append(e3[e3.sign != 0])
    ev = pd.concat(rows, ignore_index=True)
    ev = ev.groupby(["code", "R", "cls"], as_index=False).agg(sign=("sign", lambda v: int(np.sign(v.sum()))), timing=("timing", "first"))
    ev = ev[ev.sign != 0]
    ev.to_parquet(OUTD / "events_ts.parquet")
    print(ev.groupby(["cls", "timing"]).size().unstack().to_string())


_EV = None


def _one(code):
    global _EV
    if _EV is None:
        e = pd.read_parquet(OUTD / "events_ts.parquet")
        _EV = {c: g for c, g in e.groupby("code")}
    e = _EV.get(code)
    if e is None:
        return None
    close, _ = P._load(code)
    if len(close) < 300:
        return None
    idx = close.index
    r = np.log(close).diff().values
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).values
    cm = comove(code)
    rm = cm.rm.reindex(idx).values if cm is not None else np.zeros(len(idx))
    L = limits.limit_prices(code)
    lim = L.lim.reindex(idx).fillna(0).values if L is not None else np.zeros(len(idx))
    ex = np.nan_to_num(r - rm)
    pos = idx.searchsorted(pd.DatetimeIndex(e.R.values), side="left")
    out = []
    for p_, (_, row) in zip(pos, e.iterrows()):
        if p_ + 10 >= len(idx) or idx[p_] != row.R or not np.isfinite(sd[p_]) or sd[p_] <= 0:
            continue
        s = row.sign
        cum = lambda a_, b_: s * ex[p_ + a_:p_ + b_ + 1].sum() / sd[p_]
        out.append(dict(code=code, cls=row.cls, timing=row.timing, sign=s, t0=idx[p_], react=s * ex[p_] / sd[p_], lim0=lim[p_] * s,
                        c1=cum(1, 1), c5=cum(1, 5), c10=cum(1, 10)))
    return pd.DataFrame(out)


def study():
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    codes = main + [c for c in holdout_codes() if c not in set(main)]
    with Pool(12, initializer=_init) as pool:
        d = pd.concat([x for x in pool.map(_one, codes, chunksize=8) if x is not None and len(x)], ignore_index=True)
    d = d[(d.t0 >= "2016-02-01") & (d.react.abs() < 15)]
    d["tclass"] = np.where(d.timing.str.startswith("盘前"), "盘前", d.timing)
    d.to_parquet(OUTD / "event_ts_panel.parquet")
    rows = []
    for (cls, tc), h0 in pd.concat([d, d.assign(tclass="全部")]).groupby(["cls", "tclass"]):
        for dl, h in (("好", h0[h0.sign > 0]), ("坏", h0[h0.sign < 0]), ("全部", h0)):
            m18, m17 = h[h.t0 >= "2018-01-01"], h[h.t0 < "2018-01-01"]
            if len(m18) < 50:
                continue
            yrs = m18.groupby(m18.t0.dt.year).c5.mean()
            rows.append(dict(cls=cls, timing=tc, dir=dl, n=len(m18), react=m18.react.mean(), c1=m18.c1.mean(), t_c1=_tstat(m18, "c1"),
                             c5=m18.c5.mean(), t_c5=_tstat(m18, "c5"), c10=m18.c10.mean(), years_same=int((np.sign(yrs) == np.sign(m18.c5.mean())).sum()),
                             n_years=len(yrs), c5_1617=m17.c5.mean() if len(m17) else np.nan))
    s = pd.DataFrame(rows)
    s["pass"] = (s.t_c5.abs() >= 3) & (s.years_same >= 7) & (np.sign(s.c5) == np.sign(s.c5_1617)) & (s.c5.abs() >= 0.1)
    s.to_csv(OUTD / "event_ts_study.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    {"events": events, "study": study}[sys.argv[1]]()
