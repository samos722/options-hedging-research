"""稳健性：加上涨跌停成交约束（涨停买不进、跌停卖不出，顺延到能成交的那天），所有规则（含每日对冲）一视同仁。
不测任何涨跌停规则，只检查第三版两条新规则的优势是否依赖"涨跌停日也能按收盘价成交"这个假设——
卖出 call 新规则会把买入推迟一天，推迟到的那天如果涨停，实际上买不进。711 只，只有手续费。

python -m src.clv_limitcheck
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
from .clv_guard import dirs_for

OUT = G.OUT
W30 = Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05)
RULES = {"call": [Rule("daily"), Rule("ww_g30+上限5.0%+调到中心", kind="ww", gamma_ra=30, risk_limit=0.05, to_center=True),
                  Rule("new", state_col="dir_z2", state_mode="freeze")],
         "snowball": [Rule("daily"), Rule("ww_g100+上限5.0%", kind="ww", gamma_ra=100, risk_limit=0.05), W30,
                      replace(W30, name="new", state_col="dir_z∞", state_mode="both")]}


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
            for lim in (False, True):
                q = p.copy()
                if lim:
                    q["limit_dir"] = P._limit_dir(code, q.ret)
                for rule in rules:
                    res = run_rule(q, rule, C.COST_BASE)
                    out.append((code, w, st, "有约束" if lim else "无约束", rule.name, res.pnl.sum()))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["code", "window", "structure", "limit", "rule", "pnl"])
    key = ["code", "window", "structure", "limit"]
    d = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (st, lim, rule), h in d[d.rule != "daily"].groupby(["structure", "limit", "rule"]):
        y = h.groupby("window").vs_daily.mean().reindex(G.YEARS)
        dd = d[(d.structure == st) & (d.limit == lim) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS]
        out.append(dict(structure=st, limit=lim, rule=rule, dpnl=h.vs_daily.mean(), years_pos=int((y > 0).sum()),
                        worst_year=y.min(), tail_worst=min(tails), **{f"y{w}": y[w] for w in G.YEARS}))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "clv_limitcheck_summary.csv", index=False)
    print(o.round(1).to_string(index=False))
