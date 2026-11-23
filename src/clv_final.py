"""第四步：收盘位置（CLV）条件叠加到几条基准规则上，全部相对每日对冲比较，看能否过第一版的选规则标准
（9 年每年都比每日对冲好、最差一年总 P&L 的 CVaR5 变差不超过 50bp）。711 只，只有手续费，不处理涨跌停。

python -m src.clv_final run
python -m src.clv_final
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
from .state_sweep import COLS

OUT = G.OUT
BASES = [Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05),
         Rule("ww_g100+上限5.0%", kind="ww", gamma_ra=100, risk_limit=0.05),
         Rule("ww_g30+上限5.0%+调到中心", kind="ww", gamma_ra=30, risk_limit=0.05, to_center=True),
         Rule("ww_g300", kind="ww", gamma_ra=300), Rule("band_1%_edge", kind="band", band=0.01)]
CLV = {"0.4_0.8": "dir_0.4_0.8", "0.5_0.6": "dir_0.5_0.6"}
RULES = [Rule("daily")] + BASES + [replace(b, name=f"{b.name}|clv{k}", state_col=c, state_mode="both")
                                   for b in BASES for k, c in CLV.items()]


def process(code):
    close, _ = P._load(code)
    vol = blended_hv(close)
    o = pd.read_csv(C.DATA_DIR / "stocks_ohlc" / f"{code}.csv", parse_dates=["date"]).set_index("date")
    r = np.log(close).diff()
    hl = (o.high - o.low).reindex(close.index)
    clv = ((o.close - o.low).reindex(close.index) / hl).where(hl > 0)
    clv_al = np.where(r > 0, clv, 1 - clv)
    sgn = np.sign(r).fillna(0.0).values
    ok = (P._limit_dir(code, r.fillna(0.0)) == 0) & ~np.isnan(clv_al)
    dirs = {}
    for c in CLV.values():
        lo, hi = COLS[c]
        dirs[c] = pd.Series(np.where(ok, np.select([clv_al <= lo, clv_al > hi], [1, -1], 0), 0) * sgn, index=close.index)
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st in ("snowball", "call"):
            for side in (-1, 1):
                p = option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"])
                for c, s in dirs.items():
                    p[c] = s.reindex(widx).values
                for rule in RULES:
                    res = run_rule(p, rule, C.COST_BASE)
                    out.append((code, w, st, side, rule.name, res.pnl.sum(), res.cost.sum(), res.gross_pnl.sum(),
                                int(res.traded.sum())))
    return out


def run(processes=12):
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=2):
            rows += r
    pd.DataFrame(rows, columns=["code", "window", "structure", "side", "rule", "pnl", "cost", "gross", "n_trades"]) \
        .to_parquet(OUT / "clv_final.parquet")


def report():
    d = pd.read_parquet(OUT / "clv_final.parquet")
    key = ["code", "window", "structure", "side"]
    b = d[d.rule == "daily"].set_index(key)[["pnl", "cost", "gross"]]
    v = d.join(b, on=key, rsuffix="_d")
    v["dpnl"] = (v.pnl - v.pnl_d) * 1e4
    v["saved"] = (v.cost_d - v.cost) * 1e4
    v["expo"] = (v.gross - v.gross_d) * 1e4
    rows = []
    for (st, side, rule), h in v[v.rule != "daily"].groupby(["structure", "side", "rule"]):
        y = h.groupby("window").dpnl.mean().reindex(G.YEARS)
        dd = v[(v.structure == st) & (v.side == side) & (v.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS]
        rows.append(dict(structure=st, side=side, rule=rule, dpnl=h.dpnl.mean(), years_pos=int((y > 0).sum()),
                         worst_year=y.min(), saved=h.saved.mean(), expo=h.expo.mean(), expo_sd=h.expo.std(),
                         tail_worst=min(tails), trades=h.n_trades.mean(), **{f"y{w}": y[w] for w in G.YEARS}))
    out = pd.DataFrame(rows)
    out["passes"] = (out.worst_year > 0) & (out.tail_worst >= -50)
    out.to_csv(OUT / "clv_final_summary.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    if "run" in sys.argv:
        run()
    o = report()
    for (st, side), h in o.groupby(["structure", "side"]):
        print(f"\n== {st} side={side:+d}（相对每日对冲，bp/年）")
        print(h.drop(columns=["structure", "side"]).sort_values("worst_year", ascending=False).round(1).to_string(index=False))
