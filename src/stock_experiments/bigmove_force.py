"""大波动强制对冲：效果是否来自涨跌停日（回测不加涨跌停成交约束，但涨跌停后的延续仍在价格里）。
|涨跌| > k·σ 时收盘调到目标，k = 2 / 2.5 / 3；版本 A 包含涨跌停日，版本 B 只看非涨跌停日。
叠加在 WW γ30 / γ100 + 上限 5% 上，与基准配对比较。711 只，只有手续费，双方、雪球与 call。

python -m src.bigmove_force run
python -m src.bigmove_force
"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G

OUT = G.OUT
BASES = [Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05),
         Rule("ww_g100+上限5.0%", kind="ww", gamma_ra=100, risk_limit=0.05)]
RULES = list(BASES)
for b in BASES:
    for k in (2.0, 2.5, 3.0):
        RULES.append(replace(b, name=f"{b.name}|{k:g}σ|含涨跌停", news_sigma=k))
        RULES.append(replace(b, name=f"{b.name}|{k:g}σ|不含涨跌停", news_sigma=k, news_skip_limit=True))


def process(code):
    close, _ = P._load(code)
    vol = blended_hv(close)
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st in ("snowball", "call"):
            for side in (-1, 1):
                p = option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"])
                p["is_limit"] = P._limit_dir(code, p.ret) != 0
                for rule in RULES:
                    res = run_rule(p, rule, C.COST_BASE)
                    out.append((code, w, st, side, rule.name, res.pnl.sum(), res.cost.sum()))
    return out


def run(processes=12):
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=2):
            rows += r
    pd.DataFrame(rows, columns=["code", "window", "structure", "side", "rule", "pnl", "cost"]).to_parquet(OUT / "bigmove_force.parquet")


def report():
    d = pd.read_parquet(OUT / "bigmove_force.parquet")
    d["base"] = d.rule.str.split("|").str[0]
    key = ["code", "window", "structure", "side"]
    b = d[~d.rule.str.contains(r"\|")].set_index(key + ["base"])[["pnl"]]
    v = d[d.rule.str.contains(r"\|")].join(b, on=key + ["base"], rsuffix="_b")
    v["diff"] = (v.pnl - v.pnl_b) * 1e4
    rows = []
    for (st, side, rule), h in v.groupby(["structure", "side", "rule"]):
        y = h.groupby("window")["diff"].mean().reindex(G.YEARS)
        base, k, lim = rule.split("|")
        bb = d[(d.structure == st) & (d.side == side) & (d.rule == base)]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(bb[bb.window == w].pnl * 1e4) for w in G.YEARS]
        rows.append(dict(structure=st, side=side, base=base, k=k, limit_days=lim, diff=h["diff"].mean(),
                         years_pos=int((y > 0).sum()), t_years=y.mean() / (y.std(ddof=1) / 3), worst_year=y.min(),
                         tail_worst=min(tails)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bigmove_force_summary.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    if "run" in sys.argv:
        run()
    print(report().round(1).to_string(index=False))
