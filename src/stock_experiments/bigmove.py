"""未封板的大涨大跌次日常反转（涨跌停则延续）→ 对 short γ 一侧有利的推迟：
大涨（≥7%，创业板 2020-08-24 后 ≥14%）但没封涨停的日子，推迟"买入"；大跌但没封跌停的日子，推迟"卖出"。
这两笔恰好是 short γ 的调仓方向（卖出 call / 买入雪球一侧）。守上限。480 只股票，只有手续费。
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
from . import limit_rule as L

BASES = [Rule("ww_g30", kind="ww", gamma_ra=30), Rule("ww_g100", kind="ww", gamma_ra=100)]
BASES += [Rule(f"ww_g{g}+上限{lim:.1%}", kind="ww", gamma_ra=g, risk_limit=lim)
          for g, lim in ((30, 0.05), (100, 0.05), (300, 0.10))]
BASES = [b for b in BASES if b.risk_limit is not None]       # 只测守上限的版本（不守上限时尾部过大）
RULES = [Rule("daily")]
for b in BASES:
    RULES += [b] + [replace(b, name=f"{b.name}+大涨大跌推迟{th:.0%}", bigmove_freeze=th) for th in (0.05, 0.07)]
    RULES += [replace(b, name=f"{b.name}+大涨大跌推迟7%放量大跌除外", bigmove_freeze=0.07, bigmove_drop_maxturn=0.9)]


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
    raw = pd.read_csv(P.STOCK_DIR / f"{code}.csv", parse_dates=["date"]).set_index("date")
    turn = pd.to_numeric(raw.turnover, errors="coerce").replace(0, np.nan)
    turn_s = np.log(turn / turn.rolling(20, min_periods=5).mean())
    out = []
    for w, widx in windows(close.index).items():
        if len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st in ("snowball", "call"):
            for side in (1, -1):
                p = L._add_limit_cols(option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"]), code)
                p["bigmove_mult"] = np.where(gem & (p.index >= "2020-08-24"), 2.0, 1.0)
                p["turn_s"] = turn_s.reindex(p.index).values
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
    with Pool(processes, initializer=L._init) as pool:
        for res in pool.imap_unordered(process, codes, chunksize=2):
            if res:
                rows += res
    d = pd.DataFrame(rows, columns=["code", "window", "structure", "side", "rule", "pnl", "cost", "daily_cost",
                                    "daily_pnl"])
    d.to_parquet(P.OUT / "bigmove.parquet")
    return d


def _cv(x):
    x = np.sort(np.asarray(x))
    return x[:max(1, int(np.ceil(len(x) * 0.05)))].mean()


def report():
    d = pd.read_parquet(P.OUT / "bigmove.parquet")
    d["x"] = (d.pnl - d.daily_pnl) * 1e4
    key = ["structure", "side", "window", "code"]
    base = d[~d.rule.str.contains("大涨大跌")].set_index(key + ["rule"]).x
    rows = []
    for rule in d.rule[d.rule.str.contains("大涨大跌")].unique():
        b, _, v = rule.partition("+大涨大跌推迟")
        c = d[d.rule == rule].set_index(key).x
        a = base.xs(b, level="rule").reindex(c.index)
        g = pd.DataFrame({"c": c, "a": a}).reset_index()
        g["sample"] = np.where(g.window.isin(IN_SAMPLE), "in", np.where(g.window.isin(OUT_SAMPLE), "out", "-"))
        for (st, side, smp), h in g[g["sample"] != "-"].groupby(["structure", "side", "sample"]):
            rows.append(dict(structure=st, side=side, sample=smp, base=b, th=v, d_mean=(h.c - h.a).mean(),
                             d_cvar5=_cv(h.c) - _cv(h.a)))
        for (st, side, w), h in g.groupby(["structure", "side", "window"]):
            rows.append(dict(structure=st, side=side, sample=w, base=b, th=v, d_mean=(h.c - h.a).mean(),
                             d_cvar5=_cv(h.c) - _cv(h.a)))
    out = pd.DataFrame(rows)
    out.to_csv(P.OUT / "bigmove_pairs.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    if "run" in sys.argv:
        run()
    o = report()
    k = o[o["sample"].isin(["in", "out"])]
    print(k.pivot_table(index=["structure", "side", "base", "th"], columns="sample", values=["d_mean", "d_cvar5"])
          .round(1).to_string())
    y = o[~o["sample"].isin(["in", "out"])]
    print(y.groupby(["structure", "side", "base", "th"]).agg(pos=("d_mean", lambda s: (s > 0).mean()),
                                                             cv_min=("d_cvar5", "min")).round(2).to_string())
