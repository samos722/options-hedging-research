"""雪球 KO 区域收紧净 delta 上限：卖出雪球一侧的尾部集中在上涨、多次敲出的年份（tail_attrib.csv）。
检验未敲入且 S/S0 ≥ 95% 时把上限收紧到 2.5% / 1% / 0（该区域每日对冲）。480 只股票，只有手续费，只跑雪球。
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, summarize, option_path, trailing_vr, windows
from .data import blended_hv
from .experiments import IN_SAMPLE, OUT_SAMPLE
from . import stock_pipeline as P

RULES = [Rule("daily")]
for g, lim in ((30, 0.05), (100, 0.05), (300, 0.05), (300, 0.10)):
    RULES.append(Rule(f"ww_g{g}+上限{lim:.1%}", kind="ww", gamma_ra=g, risk_limit=lim))
    for kz in (0.025, 0.01, 0.0):
        RULES.append(Rule(f"ww_g{g}+上限{lim:.1%}+KO区上限{kz:.1%}", kind="ww", gamma_ra=g, risk_limit=lim, ko_zone_cap=kz))


def process(code):
    try:
        close, amount = P._load(code)
    except Exception:
        return None
    if len(close) < 300:
        return None
    vol, vr = blended_hv(close), trailing_vr(close)
    r = np.log(close).diff().dropna()
    out = []
    for w, widx in windows(close.index).items():
        if len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st in ("snowball",):
            for side in (1, -1):
                p = option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"])
                p["limit_dir"] = P._limit_dir(code, p.ret)
                base = run_rule(p, Rule("daily"), C.COST_BASE)
                bs = summarize(p, base)
                for rule in RULES:
                    res = base if rule.name == "daily" else run_rule(p, rule, C.COST_BASE, vr)
                    s = summarize(p, res)
                    out.append((code, w, st, side, rule.name, s["pnl"], s["cost"], bs["cost"], bs["pnl"]))
    return out


def run(processes=12):
    info = pd.read_csv(P.INFO_FILE, dtype={"code": str})
    codes = [c for c in info.code if (P.STOCK_DIR / f"{c}.csv").exists()][::2]
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for res in pool.imap_unordered(process, codes, chunksize=2):
            if res:
                rows += res
    d = pd.DataFrame(rows, columns=["code", "window", "structure", "side", "rule", "pnl", "cost", "daily_cost",
                                    "daily_pnl"])
    d.to_parquet(P.OUT / "ko_zone.parquet")
    return d


def _cv(x):
    x = np.sort(np.asarray(x))
    return x[:max(1, int(np.ceil(len(x) * 0.05)))].mean()


def report():
    d = pd.read_parquet(P.OUT / "ko_zone.parquet")
    d["x"] = (d.pnl - d.daily_pnl) * 1e4
    d["s"] = (d.daily_cost - d.cost) * 1e4
    d["sample"] = np.where(d.window.isin(IN_SAMPLE), "in", np.where(d.window.isin(OUT_SAMPLE), "out", "-"))
    rows = []
    for (st, rule, smp), g in d[d["sample"] != "-"].groupby(["structure", "rule", "sample"]):
        sides = {s: h for s, h in g.groupby("side")}
        rows.append(dict(structure=st, rule=rule, sample=smp, saved=g.s.mean(),
                         cvar5_long_opt=_cv(sides[1].x), cvar5_short_opt=_cv(sides[-1].x),
                         cvar5_worst=min(_cv(h.x) for h in sides.values())))
    ob = pd.DataFrame(rows)
    yr = []
    for (st, rule, w), g in d.groupby(["structure", "rule", "window"]):
        yr.append(dict(structure=st, rule=rule, window=w, cvar5_worst=min(_cv(h.x) for _, h in g.groupby("side")),
                       saved=g.s.mean()))
    yr = pd.DataFrame(yr)
    ob.to_csv(P.OUT / "ko_zone_summary.csv", index=False)
    yr.to_csv(P.OUT / "ko_zone_yearly.csv", index=False)
    return ob, yr


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    if "run" in sys.argv:
        run()
    ob, yr = report()
    print(ob.pivot_table(index=["structure", "rule"], columns="sample",
                         values=["saved", "cvar5_worst", "cvar5_long_opt", "cvar5_short_opt"]).round(1).to_string())
