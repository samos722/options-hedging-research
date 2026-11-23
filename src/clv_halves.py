"""卖出雪球的条件拆成两半：只用"强收 → 调到目标"（force）、只用"弱收 → 保留"（freeze）、两者都用（both）。
若一半就够，规则可以更简单。成交额 ≥ 1 亿；基准 WW γ30 / γ10 + 上限 5%。主样本 711 只 + 另外 249 只。

python -m src.clv_halves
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
from .clv_holdout import holdout_codes

OUT = G.OUT
BASES = [Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05), Rule("ww_g10+上限5.0%", kind="ww", gamma_ra=10, risk_limit=0.05)]
RULES = [Rule("daily")] + BASES + [replace(b, name=f"{b.name}|{m}", state_col="dir", state_mode=m) for b in BASES
                                   for m in ("force", "freeze", "both")]


def process(args):
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    base = dirs_for(code, close)["dir_z∞"]
    adv_ok = (amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index) >= 1e8).values
    dirc = pd.Series(np.where(adv_ok, base.values, 0), index=close.index)
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS or len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        p = option_path("snowball", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        p["dir"] = dirc.reindex(widx).values
        for rule in RULES:
            out.append((sample, code, w, rule.name, run_rule(p, rule, C.COST_BASE).pnl.sum()))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 230)
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["sample", "code", "window", "rule", "pnl"])
    key = ["sample", "code", "window"]
    d = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (smp, rule), h in d[d.rule != "daily"].groupby(["sample", "rule"]):
        y = h.groupby("window").vs_daily.mean().reindex(G.YEARS)
        dd = d[(d["sample"] == smp) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS if (h.window == w).any()]
        out.append(dict(sample=smp, rule=rule, dpnl=h.vs_daily.mean(), years_pos=int((y > 0).sum()), n_years=int(y.notna().sum()),
                        worst_year=y.min(), tail_worst=min(tails)))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "clv_halves_summary.csv", index=False)
    print(o.round(1).to_string(index=False))
