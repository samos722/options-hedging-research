"""手续费水平的敏感性：买入 / 卖出（bp）= 0.5 / 5.5（大机构：佣金约 0.5bp + 印花税 5bp）、1 / 6、2 / 7（基准）、3 / 8、5 / 10。
WW 带宽也按各自的费率定宽。两条最终规则（卖出雪球另加 WW γ100 + 条件）、第一版、每日对冲；主样本 711 只 + 另外 249 只。

python -m src.final_fees
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .clv_holdout import holdout_codes
from .final_rules import RULES, W30, strong_dir

OUT = G.OUT
FEES = [(0.5, 5.5), (1, 6), (2, 7), (3, 8), (5, 10)]
W100C = replace(W30, name="WW γ100 + 上限 5% + 条件", gamma_ra=100, state_col="dir", state_mode="force")


def process(args):
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    dirs = strong_dir(code, close, amount)
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS or len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            p["dir"] = dirs[st].reindex(widx).values
            for fb, fs in FEES:
                C.FEE_BUY, C.FEE_SELL = fb * 1e-4, fs * 1e-4
                for rule in rules + ([W100C] if st == "snowball" else []):
                    res = run_rule(p, rule, C.COST_BASE)
                    out.append((sample, code, w, st, f"{fb:g}/{fs:g}", rule.name, res.pnl.sum(), res.cost.sum()))
    C.FEE_BUY, C.FEE_SELL = 0.0002, 0.0007
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["sample", "code", "window", "structure", "fees", "rule", "pnl", "cost"])
    d.to_parquet(OUT / "final_fees.parquet")
    key = ["sample", "code", "window", "structure", "fees"]
    d = d.join(d[d.rule == "daily"].set_index(key)[["pnl", "cost"]], on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (smp, st, fees, rule), h in d.groupby(["sample", "structure", "fees", "rule"]):
        if rule == "daily":
            out.append(dict(sample=smp, structure=st, fees=fees, rule=rule, daily_cost=h.cost.mean() * 1e4))
            continue
        y = h.groupby("window").vs_daily.mean().reindex(G.YEARS)
        dd = d[(d["sample"] == smp) & (d.structure == st) & (d.fees == fees) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS if (h.window == w).any()]
        out.append(dict(sample=smp, structure=st, fees=fees, rule=rule, dpnl=h.vs_daily.mean(), saved=(h.cost_d - h.cost).mean() * 1e4,
                        years_pos=int((y > 0).sum()), n_years=int(y.notna().sum()), worst_year=y.min(), tail_worst=min(tails)))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "final_fees.csv", index=False)
    print(o.round(1).to_string(index=False))
