"""涨跌停延续的条件细分（行业、新闻、规模）：对收盘封板、非系统性的涨跌停事件，推迟到下一个尾盘的那笔损益
（limit_exec.parquet 的 gain_close，能成交的一侧）按以下条件分组：
  · 行业同向涨跌停占比（当天同一行业其他股票封同向涨跌停的比例，不含自己）——行业题材 vs 个股独立事件
  · 财报披露日附近（实际披露日前后 3 个自然日内）——新闻驱动
  · 当前总市值、过去 20 日成交额分档——规模与流动性
逐年给出均值，看是否稳定。
"""
import numpy as np
import pandas as pd

from .config import DATA_DIR
from .fetch_stocks import STOCK_DIR, INFO_FILE
from .stock_pipeline import OUT, _limit_dir


def _limit_panel():
    rows = []
    for f in sorted(STOCK_DIR.glob("*.csv")):
        d = pd.read_csv(f, parse_dates=["date"]).set_index("date")
        d = d[d.close > 0]
        r = np.log(d.close).diff().dropna()
        adv = d.amount.rolling(20, min_periods=5).mean().shift(1).reindex(r.index)
        rows.append(pd.DataFrame({"code": f.stem, "date": r.index, "lim": _limit_dir(f.stem, r), "adv": adv.values}))
    return pd.concat(rows, ignore_index=True)


def build():
    info = pd.read_csv(INFO_FILE, dtype={"code": str})[["code", "industry", "mktcap"]]
    panel = _limit_panel().merge(info, on="code", how="left")
    panel["industry"] = panel.industry.fillna("未知")
    g = panel.groupby(["date", "industry"])
    n = g.code.transform("size")
    up = g.lim.transform(lambda s: (s == 1).sum())
    dn = g.lim.transform(lambda s: (s == -1).sum())
    # 不含自己
    panel["ind_same"] = np.where(panel.lim == 1, (up - 1) / (n - 1).clip(lower=1),
                                 np.where(panel.lim == -1, (dn - 1) / (n - 1).clip(lower=1), np.nan))
    panel["ind_n"] = n
    e = pd.read_parquet(OUT / "limit_exec.parquet")
    e = e[(e.breadth <= 0.10) & (e.seal != "未封住")]
    e = e.merge(panel[["code", "date", "ind_same", "ind_n", "adv", "mktcap", "industry"]], on=["code", "date"], how="left")
    ed = pd.read_csv(DATA_DIR / "earnings_dates.csv", dtype={"code": str}, parse_dates=["actual"]).dropna(subset=["actual"])
    near = []
    for code, g2 in e.groupby("code"):
        a = np.sort(ed.loc[ed.code == code, "actual"].values)
        if len(a) == 0:
            near.append(pd.Series(False, index=g2.index))
            continue
        pos = np.searchsorted(a, g2.date.values)
        dist = np.full(len(g2), 999.0)
        for k in (pos - 1, pos):
            ok = (k >= 0) & (k < len(a))
            dd = np.abs((g2.date.values[ok] - a[k[ok]]).astype("timedelta64[D]").astype(float))
            dist[ok] = np.minimum(dist[ok], dd)
        near.append(pd.Series(dist <= 3, index=g2.index))
    e["earn_near"] = pd.concat(near)
    e["ind_b"] = pd.cut(e.ind_same, [-0.01, 0.0, 0.05, 0.15, 1], labels=["行业里只有它", "≤5%", "5–15%", ">15%"])
    e["size_b"] = pd.qcut(e.mktcap, 3, labels=["小市值", "中", "大市值"])
    e["adv_b"] = pd.qcut(e.adv, 3, labels=["成交额低", "中", "成交额高"])
    e.to_parquet(OUT / "limit_context.parquet")
    return e


def report(e=None):
    e = pd.read_parquet(OUT / "limit_context.parquet") if e is None else e

    def agg(d):
        return pd.Series(dict(n=len(d), mean=d.gain_close.mean(), p5=d.gain_close.quantile(0.05),
                              neg=(d.gain_close < 0).mean()))
    rows = []
    for col in ("ind_b", "earn_near", "size_b", "adv_b"):
        t = e.groupby(["structure", "side", "lim", col]).apply(agg).reset_index().rename(columns={col: "bucket"})
        y = e.groupby(["structure", "side", "lim", col, "year"]).gain_close.mean().unstack("year")
        t = t.merge(y.apply(lambda s: (s > 0).mean(), axis=1).rename("years_pos").reset_index().rename(
            columns={col: "bucket"}), on=["structure", "side", "lim", "bucket"])
        rows.append(t.assign(cond=col))
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "limit_context.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    e = build() if "build" in sys.argv else None
    out = report(e)
    k = out[(out.structure == "snowball") & (out.side == -1)]
    print(k.round(2).to_string(index=False))
