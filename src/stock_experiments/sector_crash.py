"""行业层面的 short γ 条件：同行业 ≥ x% 的股票跌停、本股下跌但没跌停时，次日常反弹 → 推迟"卖出"（守上限）。
与"本股未封板大跌 ≥ 7%"（bigmove）比较、叠加。480 只股票，只有手续费，只用加上限的规则。
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, summarize, option_path, trailing_vr, windows
from .data import blended_hv
from .experiments import IN_SAMPLE, OUT_SAMPLE
from .fetch_stocks import INFO_FILE
from . import stock_pipeline as P
from . import limit_rule as L

SECTOR = P.OUT / "sector_breadth.parquet"
BASES = [Rule(f"ww_g{g}+上限{lim:.1%}", kind="ww", gamma_ra=g, risk_limit=lim)
         for g, lim in ((30, 0.05), (100, 0.05), (300, 0.10))]
RULES = [Rule("daily")]
for b in BASES:
    RULES += [b, replace(b, name=b.name + "+大跌推迟7%", bigmove_freeze=0.07),
              replace(b, name=b.name + "+行业跌停≥15%推迟", sector_crash_freeze=0.15),
              replace(b, name=b.name + "+行业跌停≥10%推迟", sector_crash_freeze=0.10),
              replace(b, name=b.name + "+大跌7%+行业15%", bigmove_freeze=0.07, sector_crash_freeze=0.15)]


def build_sector():
    from .limit_context import _limit_panel
    info = pd.read_csv(INFO_FILE, dtype={"code": str})[["code", "industry"]]
    p = _limit_panel().merge(info, on="code", how="left")
    p["industry"] = p.industry.fillna("未知")
    g = p.groupby(["date", "industry"])
    n = g.code.transform("size")
    p["sector_dn"] = (g.lim.transform(lambda s: (s == -1).sum()) - (p.lim == -1)) / (n - 1).clip(lower=1)
    p["sector_up"] = (g.lim.transform(lambda s: (s == 1).sum()) - (p.lim == 1)) / (n - 1).clip(lower=1)
    p[["code", "date", "sector_dn", "sector_up"]].to_parquet(SECTOR)


def _init():
    L._init()
    s = pd.read_parquet(SECTOR)
    P._G["sector"] = {c: g.set_index("date").sector_dn for c, g in s.groupby("code")}


def process(code):
    try:
        close, amount = P._load(code)
    except Exception:
        return None
    if len(close) < 300:
        return None
    vol, vr = blended_hv(close), trailing_vr(close)
    r = np.log(close).diff().dropna()
    gem = code.startswith(("300", "301", "302"))
    sec = P._G["sector"].get(code)
    out = []
    for w, widx in windows(close.index).items():
        if len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st in ("snowball", "call"):
            for side in (1, -1):
                p = L._add_limit_cols(option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"]), code)
                p["bigmove_mult"] = np.where(gem & (p.index >= "2020-08-24"), 2.0, 1.0)
                p["sector_dn"] = sec.reindex(p.index).fillna(0).values if sec is not None else 0.0
                base = run_rule(p, Rule("daily"), C.COST_BASE)
                bs = summarize(p, base)
                for rule in RULES:
                    res = base if rule.name == "daily" else run_rule(p, rule, C.COST_BASE, vr)
                    s = summarize(p, res)
                    out.append((code, w, st, side, rule.name, s["pnl"], s["cost"], bs["cost"], bs["pnl"]))
    return out


def run(processes=12):
    if not SECTOR.exists():
        build_sector()
    info = pd.read_csv(P.INFO_FILE, dtype={"code": str})
    codes = [c for c in info.code if (P.STOCK_DIR / f"{c}.csv").exists()][::2]
    rows = []
    with Pool(processes, initializer=_init) as pool:
        for res in pool.imap_unordered(process, codes, chunksize=2):
            if res:
                rows += res
    d = pd.DataFrame(rows, columns=["code", "window", "structure", "side", "rule", "pnl", "cost", "daily_cost",
                                    "daily_pnl"])
    d.to_parquet(P.OUT / "sector_crash.parquet")
    return d


def _cv(x):
    x = np.sort(np.asarray(x))
    return x[:max(1, int(np.ceil(len(x) * 0.05)))].mean()


def report():
    d = pd.read_parquet(P.OUT / "sector_crash.parquet")
    d["x"] = (d.pnl - d.daily_pnl) * 1e4
    key = ["structure", "side", "window", "code"]
    base = d[~d.rule.str.contains("推迟|大跌7%")].set_index(key + ["rule"]).x
    rows = []
    for rule in d.rule[d.rule.str.contains("推迟|大跌7%")].unique():
        b = rule.split("+大跌")[0].split("+行业")[0]
        v = rule[len(b) + 1:]
        c = d[d.rule == rule].set_index(key).x
        a = base.xs(b, level="rule").reindex(c.index)
        g = pd.DataFrame({"c": c, "a": a}).reset_index()
        g["sample"] = np.where(g.window.isin(IN_SAMPLE), "in", np.where(g.window.isin(OUT_SAMPLE), "out", "-"))
        for (st, side, smp), h in g[g["sample"] != "-"].groupby(["structure", "side", "sample"]):
            rows.append(dict(structure=st, side=side, sample=smp, base=b, variant=v, d_mean=(h.c - h.a).mean(),
                             d_cvar5=_cv(h.c) - _cv(h.a)))
        for (st, side, w), h in g.groupby(["structure", "side", "window"]):
            rows.append(dict(structure=st, side=side, sample=w, base=b, variant=v, d_mean=(h.c - h.a).mean(),
                             d_cvar5=_cv(h.c) - _cv(h.a)))
    out = pd.DataFrame(rows)
    out.to_csv(P.OUT / "sector_crash_pairs.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    if "run" in sys.argv:
        run()
    o = report()
    k = o[o["sample"].isin(["in", "out"]) & (((o.structure == "call") & (o.side == -1)) |
                                             ((o.structure == "snowball") & (o.side == 1)))]
    print(k.pivot_table(index=["structure", "side", "base", "variant"], columns="sample",
                        values=["d_mean", "d_cvar5"]).round(1).to_string())
    y = o[~o["sample"].isin(["in", "out"]) & (o.structure == "call") & (o.side == -1)]
    print(y.groupby(["base", "variant"]).agg(pos=("d_mean", lambda s: (s > 0).mean()), cv_min=("d_cvar5", "min"),
                                             cv_pos=("d_cvar5", lambda s: (s >= 0).mean())).round(2).to_string())
