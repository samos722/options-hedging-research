"""第十一步：个股自己的强收 vs 随大盘的强收。面板统计显示：个股强收那天若中证 1000 也同向强收（约占强收日的 61%），
次日几乎不反转；反转全部来自大盘没有同向强收的那些日子。所以测：
  V0 原条件
  V4 强收只在"中证 1000 当天没有同向强收"时算（同向 = 指数涨跌方向与个股相同，指数强收 = 指数自身的收盘位置 > 0.8）
  V5 V4，且弱收只在"中证 1000 当天也同向弱收"时算（弱收的延续主要来自市场）
规则同第三版（卖出 call：每日 + 有利的强收日不调，≤ 2σ、成交额 ≥ 1 亿；卖出雪球：WW γ30 + 上限 5% + 条件，成交额 ≥ 1 亿）。
主样本 711 只 + 另外 249 只。

python -m src.clv_mkt run
python -m src.clv_mkt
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
VERS = ("V0", "V4", "V5")
W30 = Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05)
RULES = {"call": [Rule("daily")] + [Rule(f"daily|{v}", state_col=f"dir_{v}_z2", state_mode="freeze") for v in VERS],
         "snowball": [Rule("daily"), W30] + [replace(W30, name=f"{W30.name}|{v}", state_col=f"dir_{v}_z∞", state_mode="both")
                                             for v in VERS]}


def market():
    ix = pd.read_csv(C.DATA_DIR / "prices" / "sh000852.csv", parse_dates=["date"]).set_index("date")
    ir = np.log(ix.close).diff()
    clv = ((ix.close - ix.low) / (ix.high - ix.low)).where(ix.high > ix.low)
    al = pd.Series(np.where(ir > 0, clv, 1 - clv), index=ix.index)
    return pd.DataFrame(dict(sgn=np.sign(ir), strong=al > 0.8, weak=al <= 0.4), index=ix.index)


def dirs(code, close, amount, mk):
    o = pd.read_csv(C.DATA_DIR / "stocks_ohlc" / f"{code}.csv", parse_dates=["date"]).set_index("date")
    r = np.log(close).diff()
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1)
    hl = (o.high - o.low).reindex(close.index)
    clv = ((o.close - o.low).reindex(close.index) / hl).where(hl > 0)
    al = np.where(r > 0, clv, 1 - clv)
    sgn = np.sign(r).fillna(0.0).values
    m = mk.reindex(close.index)
    same = (m.sgn.values == sgn)
    mkt_strong = same & m.strong.fillna(False).values.astype(bool)
    mkt_weak = same & m.weak.fillna(False).values.astype(bool)
    ok = (P._limit_dir(code, r.fillna(0.0)) == 0) & ~np.isnan(al)
    ok &= (amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index) >= 1e8).values
    small = ((r / sd).abs() <= 2).values
    weak, strong = al <= 0.4, al > 0.8
    defs = {"V0": (weak, strong), "V4": (weak, strong & ~mkt_strong), "V5": (weak & mkt_weak, strong & ~mkt_strong)}
    out = {}
    for v, (w_, s_) in defs.items():
        base = np.where(ok, np.select([w_, s_], [1, -1], 0), 0) * sgn
        out[f"dir_{v}_z∞"] = pd.Series(base, index=close.index)
        out[f"dir_{v}_z2"] = pd.Series(np.where(small, base, 0), index=close.index)
    return out


_MK = {}


def _init():
    P._init()
    _MK["m"] = market()


def process(args):
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    dd = dirs(code, close, amount, _MK["m"])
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
                out.append((sample, code, w, st, rule.name, res.pnl.sum()))
    return out


def run(processes=12):
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(processes, initializer=_init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    pd.DataFrame(rows, columns=["sample", "code", "window", "structure", "rule", "pnl"]).to_parquet(OUT / "clv_mkt.parquet")


def report():
    d = pd.read_parquet(OUT / "clv_mkt.parquet")
    key = ["sample", "code", "window", "structure"]
    v = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    v["dpnl"] = (v.pnl - v.pnl_d) * 1e4
    rows = []
    for (smp, st, rule), h in v[v.rule != "daily"].groupby(["sample", "structure", "rule"]):
        y = h.groupby("window").dpnl.mean().reindex(G.YEARS)
        dd = v[(v["sample"] == smp) & (v.structure == st) & (v.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS if (h.window == w).any()]
        rows.append(dict(sample=smp, structure=st, rule=rule, dpnl=h.dpnl.mean(), years_pos=int((y > 0).sum()),
                         n_years=int(y.notna().sum()), worst_year=y.min(), tail_worst=min(tails), **{f"y{w}": y[w] for w in G.YEARS}))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "clv_mkt_summary.csv", index=False)
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    if "run" in sys.argv:
        run()
    print(report().round(1).to_string(index=False))
