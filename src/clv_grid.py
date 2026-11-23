"""第十二步：加了收盘位置条件之后，参数网格重做一遍——基准规则的哪组参数最好、邻近参数是否一样好（逐年）。
条件：成交额 ≥ 1 亿；卖出 call 另加 |涨跌| ≤ 2σ（与第三版一致）；模式 both（每日对冲用 freeze）。
网格：每日；WW γ ∈ {10, 30, 100, 300} × 上限 ∈ {2.5%, 5%, 7.5%, 10%, 不设}；固定带宽 {1%, 2%, 3%}。711 只，只有手续费。

python -m src.clv_grid run
python -m src.clv_grid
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
from .clv_guard import dirs_for, report

OUT = G.OUT
BASES = [Rule("daily")]
for g in (10, 30, 100, 300):
    for L in (0.025, 0.05, 0.075, 0.10, None):
        BASES.append(Rule(f"ww_g{g}" + (f"+上限{L:.1%}" if L else ""), kind="ww", gamma_ra=g, risk_limit=L))
BASES += [Rule(f"band_{b:.0%}_edge", kind="band", band=b) for b in (0.01, 0.02, 0.03)]
RULES = {st: BASES + [replace(b, name=f"{b.name}|clv", state_col=col, state_mode="freeze" if b.kind == "daily" else "both")
                      for b in BASES] for st, col in (("snowball", "dir_z∞"), ("call", "dir_z2"))}


def process(code):
    close, amount = P._load(code)
    vol = blended_hv(close)
    base = dirs_for(code, close)
    adv_ok = (amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index) >= 1e8).values
    dirs = {k: pd.Series(np.where(adv_ok, v.values, 0), index=close.index) for k, v in base.items()}
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            for c, s in dirs.items():
                p[c] = s.reindex(widx).values
            for rule in rules:
                res = run_rule(p, rule, C.COST_BASE)
                out.append((code, w, st, -1, rule.name, res.pnl.sum(), res.cost.sum(), res.gross_pnl.sum(), int(res.traded.sum())))
    return out


def run(processes=12):
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=2):
            rows += r
    pd.DataFrame(rows, columns=["code", "window", "structure", "side", "rule", "pnl", "cost", "gross", "n_trades"]) \
        .to_parquet(OUT / "clv_grid.parquet")


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    if "run" in sys.argv:
        run()
    o = report("clv_grid")
    for st, h in o.groupby("structure"):
        h = h.copy()
        h["base"] = h.rule.str.replace("|clv", "", regex=False)
        h["clv"] = h.rule.str.endswith("|clv")
        t = h.pivot_table(index="base", columns="clv", values=["dpnl", "worst_year", "tail_worst"])
        t.columns = [f"{a}_{'clv' if b else 'base'}" for a, b in t.columns]
        t = t.sort_values("worst_year_clv", ascending=False)
        print(f"\n== {st}（卖方，相对每日对冲，bp/年）"); print(t.round(1).to_string())
