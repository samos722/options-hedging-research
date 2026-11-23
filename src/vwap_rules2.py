"""第十五步：VWAP 压力条件——阈值往下扫（0 / 0.1 / 0.25 / 0.42σ），以及收盘前能否看到：
近 1 年用 30 分钟线算"14:30 版"：价格 = 14:30 收盘、VWAP = 14:30 为止的成交额 / 成交量、方向 = 14:30 价相对昨收。
卖出雪球 WW γ30 + 上限 5%（force）；卖出 call 每日对冲（freeze，另加 |涨跌| ≤ 2σ）。成交额 ≥ 1 亿、非涨跌停。
主样本 711 只 + 另外 249 只；14:30 版只有 711 只（有 30 分钟线）。

python -m src.vwap_rules2
"""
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
from .fetch_raw_daily import RAW_DIR
from .clv_realism import M30

OUT = G.OUT
TH = (0.0, 0.1, 0.25, 0.42)
W30 = Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05)
RULES = {"snowball": [Rule("daily"), W30] + [replace(W30, name=f"{W30.name}|VWAP>{t:g}σ", state_col=f"dir_{t:g}", state_mode="force") for t in TH],
         "call": [Rule("daily")] + [Rule(f"daily|VWAP>{t:g}σ", state_col=f"dir_{t:g}_z2", state_mode="freeze") for t in TH]}


def dev_1430(code):
    d = pd.read_csv(M30 / f"{code}.csv", parse_dates=["day"])
    d["date"] = d.day.dt.normalize()
    d["hm"] = d.day.dt.strftime("%H:%M")
    rows = []
    for dt, g in d.groupby("date"):
        pre = g[g.hm <= "14:30"]
        if pre.empty or "15:00" not in set(g.hm) or pre.volume.sum() <= 0:
            continue
        rows.append(dict(date=dt, C=g.close.iloc[-1], P=pre.close.iloc[-1], vw=pre.amount.sum() / pre.volume.sum()))
    x = pd.DataFrame(rows).sort_values("date").set_index("date")
    x["prev"] = x.C.shift(1)
    sgn = np.sign(x.P - x.prev)
    return sgn, sgn * np.log(x.P / x.vw)


def dirs(code, close, amount, use_1430=False):
    raw = pd.read_csv(RAW_DIR / f"{code}.csv", parse_dates=["date"]).set_index("date")
    r = np.log(close).diff()
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1)
    if use_1430:
        sgn, dev_raw = dev_1430(code)
        sgn, dev = sgn.reindex(close.index).fillna(0.0), (dev_raw.reindex(close.index) / sd)
    else:
        sgn = np.sign(r).fillna(0.0)
        vw = (raw.amount / raw.volume).where((raw.volume > 0) & (raw.amount > 0))
        dev = sgn * np.log(raw.close / vw).reindex(close.index) / sd
    dev = dev.replace([np.inf, -np.inf], np.nan)
    ok = (P._limit_dir(code, r.fillna(0.0)) == 0)
    ok &= (amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index) >= 1e8).values
    small = ((r / sd).abs() <= 2).values
    out = {}
    for t in TH:
        base = np.where(ok & (dev > t).values, -sgn.values, 0.0)
        out[f"dir_{t:g}"] = pd.Series(base, index=close.index)
        out[f"dir_{t:g}_z2"] = pd.Series(np.where(small, base, 0.0), index=close.index)
    return out


def process(args):
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300 or not (RAW_DIR / f"{code}.csv").exists():
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    dd = dirs(code, close, amount)
    d30 = dirs(code, close, amount, True) if (sample == "711" and (M30 / f"{code}.csv").exists()) else None
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS or len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            cases = [(sample, dd)] + ([("711·近1年·14:30 信息", d30), ("711·近1年·收盘信息", dd)] if (w == "last1y" and d30 is not None) else [])
            for case, dz in cases:
                q = p.copy()
                for c, s in dz.items():
                    q[c] = s.reindex(widx).fillna(0.0).values
                for rule in rules:
                    out.append((case, code, w, st, rule.name, run_rule(q, rule, C.COST_BASE).pnl.sum()))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 230)
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["case", "code", "window", "structure", "rule", "pnl"])
    key = ["case", "code", "window", "structure"]
    d = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (case, st, rule), h in d[d.rule != "daily"].groupby(["case", "structure", "rule"]):
        y = h.groupby("window").vs_daily.mean().reindex(G.YEARS)
        dd = d[(d.case == case) & (d.structure == st) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS if (h.window == w).any()]
        out.append(dict(case=case, structure=st, rule=rule, dpnl=h.vs_daily.mean(), years_pos=int((y > 0).sum()),
                        n_years=int(y.notna().sum()), worst_year=y.min(), tail_worst=min(tails), **{f"y{w}": y[w] for w in G.YEARS}))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "vwap_rules2_summary.csv", index=False)
    print(o[["case", "structure", "rule", "dpnl", "years_pos", "n_years", "worst_year", "tail_worst"]].round(1).to_string(index=False))
