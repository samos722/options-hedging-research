"""研究方法第五节第 4 步：触发后调回哪里——带边、带内，还是带中心。

第 2、3 步：带宽的暴露几乎全来自"调回带边后留下的那一截净 delta"，它押的是市场接下来继续同方向（long γ）或反转（short γ）。
所以只改一个参数：触发后调到 目标 + f × 半宽（f = 1 带边，0.75 / 0.5 / 0.25，0 带中心），看省下的手续费和暴露怎么一起变。
WW γ10 / 30 / 100 / 300，都加 5% 净 delta 上限；卖出雪球、卖出 call；711 只 × 9 个窗口（1 月起息），只有手续费。
对照：f = 1 应与第一版网格的 WW γ + 上限 5% 一致，f = 0 应与"调到中心"一致（robust.csv）。

python -m src.band_frac [jul]      # jul：起息日改在 7 月（7 个窗口），复核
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
from .greeks_trades import SIDE
from .final_shift import windows_jul

OUT = G.OUT
GAMMAS = (10, 30, 100, 300)
FRACS = (1.0, 0.75, 0.5, 0.25, 0.0)
RULES = [Rule(f"WW γ{g} + 上限 5% · f={f:g}", kind="ww", gamma_ra=g, risk_limit=0.05, edge_frac=f) for g in GAMMAS for f in FRACS]


def process(args):
    code, jul = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    out = []
    wins = windows_jul(close.index) if jul else {w: i for w, i in windows(close.index).items() if w in G.YEARS}
    for w, widx in wins.items():
        if len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for structure in ("snowball", "call"):
            p = option_path(structure, SIDE, close.loc[widx], vol.loc[widx], P._G["tables"])
            a = run_rule(p, Rule("daily"), C.COST_BASE)
            out.append((code, w, structure, "daily", a.pnl.sum() * 1e4, a.cost.sum() * 1e4, 0))
            for rule in RULES:
                b = run_rule(p, rule, C.COST_BASE)
                out.append((code, w, structure, rule.name, b.pnl.sum() * 1e4, b.cost.sum() * 1e4, int(b.traded.sum())))
    return out


def summarize(d):
    w = d.pivot_table(index=["structure", "code", "window"], columns="rule", values=["pnl", "cost"])
    rows = []
    for st in ("snowball", "call"):
        h = w.loc[st]
        for g in GAMMAS:
            for f in FRACS:
                name = f"WW γ{g} + 上限 5% · f={f:g}"
                dp = h[("pnl", name)] - h[("pnl", "daily")]
                sv = h[("cost", "daily")] - h[("cost", name)]
                y = dp.groupby(level="window").mean()
                tails = [G.cvar5(x[("pnl", name)]) - G.cvar5(x[("pnl", "daily")]) for _, x in h.groupby(level="window")]
                rows.append(dict(structure=st, gamma=g, frac=f, dpnl=dp.mean(), saved=sv.mean(), expo=dp.mean() - sv.mean(),
                                 years_pos=int((y > 0).sum()), worst_year=y.min(), tail_worst=min(tails),
                                 sd_chg=(h[("pnl", name)].groupby(level="window").std() - h[("pnl", "daily")].groupby(level="window").std()).mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 250)
    jul = "jul" in sys.argv[1:]
    tag = "_jul" if jul else ""
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, [(c, jul) for c in codes], chunksize=4):
            rows += r
    d = pd.DataFrame(rows, columns=["code", "window", "structure", "rule", "pnl", "cost", "n_trades"])
    d.to_csv(OUT / f"band_frac{tag}.csv", index=False)
    o = summarize(d)
    o.to_csv(OUT / f"band_frac{tag}_summary.csv", index=False)
    print(o.round(1).to_string(index=False))
