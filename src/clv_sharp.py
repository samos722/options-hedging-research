"""第九步：强收的反转在哪些状态下更强（面板统计）→ 只测两个与前面独立发现一致的细化，主样本和另外 249 只都看：
  V0 原条件（弱收 ≤ 0.4 延续，强收 > 0.8 反转）
  V1 强收只在 20 日实现 vol / 定价 vol ≥ 0.7 时算（低实现 vol 时强收不反转，且低实现 vol 本身偏延续）
  V2 强收只在前 5 天与今天同向（> 0.5σ）时算（延续一段之后的强收反转更强）
  V3 V1 且 V2
规则：卖出 call 每日对冲 + 有利的强收日不调（≤ 2σ、成交额 ≥ 1 亿）；卖出雪球 WW γ30 + 上限 5% + 条件（成交额 ≥ 1 亿）。

python -m src.clv_sharp run
python -m src.clv_sharp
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
from .clv_holdout import holdout_codes

OUT = G.OUT
VERS = ("V0", "V1", "V2", "V3")
W30 = Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05)
RULES = {"call": [Rule("daily")] + [Rule(f"daily|{v}", state_col=f"dir_{v}_z2", state_mode="freeze") for v in VERS],
         "snowball": [Rule("daily"), W30] + [replace(W30, name=f"{W30.name}|{v}", state_col=f"dir_{v}_z∞", state_mode="both")
                                             for v in VERS]}


def dirs(code, close, amount):
    o = pd.read_csv(C.DATA_DIR / "stocks_ohlc" / f"{code}.csv", parse_dates=["date"]).set_index("date")
    r = np.log(close).diff()
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1)
    hl = (o.high - o.low).reindex(close.index)
    clv = ((o.close - o.low).reindex(close.index) / hl).where(hl > 0)
    al = np.where(r > 0, clv, 1 - clv)
    sgn = np.sign(r).fillna(0.0).values
    ok = (P._limit_dir(code, r.fillna(0.0)) == 0) & ~np.isnan(al)
    ok &= (amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index) >= 1e8).values
    rvr = (r.rolling(20).std() / sd).values
    m5 = (np.sign(r) * r.shift(1).rolling(5).sum() / sd).values
    small = ((r / sd).abs() <= 2).values
    weak, strong = al <= 0.4, al > 0.8
    masks = {"V0": strong, "V1": strong & (rvr >= 0.7), "V2": strong & (m5 > 0.5), "V3": strong & (rvr >= 0.7) & (m5 > 0.5)}
    out = {}
    for v, st in masks.items():
        base = np.where(ok, np.select([weak, st], [1, -1], 0), 0) * sgn
        out[f"dir_{v}_z∞"] = pd.Series(base, index=close.index)
        out[f"dir_{v}_z2"] = pd.Series(np.where(small, base, 0), index=close.index)
    return out


def process(args):
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    dd = dirs(code, close, amount)
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS or len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            for c, s in dd.items():
                p[c] = s.reindex(widx).values
            for rule in rules:
                res = run_rule(p, rule, C.COST_BASE)
                out.append((sample, code, w, st, -1, rule.name, res.pnl.sum(), res.cost.sum(), res.gross_pnl.sum(), 0))
    return out


def run(processes=12):
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    pd.DataFrame(rows, columns=["sample", "code", "window", "structure", "side", "rule", "pnl", "cost", "gross", "n_trades"]) \
        .to_parquet(OUT / "clv_sharp.parquet")


def report():
    d = pd.read_parquet(OUT / "clv_sharp.parquet")
    key = ["sample", "code", "window", "structure"]
    b = d[d.rule == "daily"].set_index(key).pnl
    v = d.join(b, on=key, rsuffix="_d")
    v["dpnl"] = (v.pnl - v.pnl_d) * 1e4
    rows = []
    for (smp, st, rule), h in v[v.rule != "daily"].groupby(["sample", "structure", "rule"]):
        y = h.groupby("window").dpnl.mean().reindex(G.YEARS)
        dd = v[(v["sample"] == smp) & (v.structure == st) & (v.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS if (h.window == w).any()]
        rows.append(dict(sample=smp, structure=st, rule=rule, dpnl=h.dpnl.mean(), years_pos=int((y > 0).sum()),
                         n_years=int(y.notna().sum()), worst_year=y.min(), tail_worst=min(tails), **{f"y{w}": y[w] for w in G.YEARS}))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "clv_sharp_summary.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    if "run" in sys.argv:
        run()
    o = report()
    print(o.round(1).to_string(index=False))
