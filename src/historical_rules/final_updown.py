"""强收日按当天涨跌方向分开：强收的反转在上涨日更强（次日去市场 −13bp vs 下跌日 −8bp）；卖出 call 最大的回撤（2024 年 1–2 月）
来自下跌日不追卖出。测：条件只用在上涨日 / 只用在下跌日 / 两边都用（最终）。
另测周五不用条件（周五的强收次日去市场只有 −4.6bp，9 年中 6 年为负，周一到周四 −8 ~ −13bp；不调还要扛过周末）。两条最终规则，主样本 711 只 + 另外 249 只。只有手续费。

python -m src.final_updown
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .clv_holdout import holdout_codes
from .final_rules import RULES, strong_dir

OUT = G.OUT
VARS = {"两边（最终）": None, "只在上涨日": 1, "只在下跌日": -1, "周五不用条件": "fri"}


def process(args):
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff()
    rr = r.dropna()
    dirs = strong_dir(code, close, amount)
    sgn = np.sign(r.fillna(0.0)).values
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS or len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            out.append((sample, code, w, st, "daily", run_rule(p, rules[0], C.COST_BASE).pnl.sum()))
            for lab, side in VARS.items():
                if side == "fri":
                    dv = np.where(close.index.weekday == 4, 0.0, dirs[st].values)
                else:
                    dv = dirs[st].values if side is None else np.where(sgn == side, dirs[st].values, 0.0)
                p["dir"] = pd.Series(dv, index=close.index).reindex(widx).values
                out.append((sample, code, w, st, lab, run_rule(p, rules[2], C.COST_BASE).pnl.sum()))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["sample", "code", "window", "structure", "rule", "pnl"])
    d.to_parquet(OUT / "final_updown.parquet")
    key = ["sample", "code", "window", "structure"]
    d = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (smp, st, rule), h in d[d.rule != "daily"].groupby(["sample", "structure", "rule"]):
        y = h.groupby("window").vs_daily.mean().reindex(G.YEARS)
        dd = d[(d["sample"] == smp) & (d.structure == st) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS if (h.window == w).any()]
        out.append(dict(sample=smp, structure=st, rule=rule, dpnl=h.vs_daily.mean(), years_pos=int((y > 0).sum()),
                        n_years=int(y.notna().sum()), worst_year=y.min(), tail_worst=min(tails), **{f"y{w}": y[w] for w in G.YEARS}))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "final_updown.csv", index=False)
    print(o[["sample", "structure", "rule", "dpnl", "years_pos", "n_years", "worst_year", "tail_worst"]].round(1).to_string(index=False))
