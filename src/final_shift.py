"""起息日换到年中：合约从每年 7 月第一个交易日起息、持有一年（2018-07 → 2019-06，…，2024-07 → 2025-06，共 7 个窗口），
重跑最终规则、第一版、每日对冲（卖出雪球另跑不加条件的 WW γ30 + 上限 5%，以及窄一些的 WW γ100 + 上限 5% + 条件）。逐年结果若只是自然年起点的巧合，换起点后会变。主样本 711 只 + 另外 249 只。只有手续费。

python -m src.final_shift             # 7 月起息
python -m src.final_shift calendar    # 同一组规则在自然年窗口上（对照）
"""
from dataclasses import replace
from multiprocessing import Pool

import sys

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
WINS = [f"{y}-07" for y in range(2018, 2025)]
W100C = replace(W30, name="WW γ100 + 上限 5% + 条件", gamma_ra=100, state_col="dir", state_mode="force")


def windows_jul(index, min_days=200):
    out = {}
    for w in WINS:
        a = pd.Timestamp(w + "-01")
        m = (index >= a) & (index < a + pd.DateOffset(years=1))
        if m.sum() > min_days:
            out[w] = index[m]
    return out


def process(args):
    code, sample, cal = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    dirs = strong_dir(code, close, amount)
    out = []
    wins = {w: i for w, i in windows(close.index).items() if w in G.YEARS} if cal else windows_jul(close.index)
    for w, widx in wins.items():
        if r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            p["dir"] = dirs[st].reindex(widx).values
            for rule in rules + ([W30, W100C] if st == "snowball" else []):
                out.append((sample, code, w, st, rule.name, run_rule(p, rule, C.COST_BASE).pnl.sum()))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    cal = "calendar" in sys.argv
    jobs = [(c, "711", cal) for c in main] + [(c, "另外249", cal) for c in holdout_codes()]
    wl, tag = (G.YEARS, "_calendar") if cal else (WINS, "")
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["sample", "code", "window", "structure", "rule", "pnl"])
    d.to_parquet(OUT / f"final_shift{tag}.parquet")
    key = ["sample", "code", "window", "structure"]
    d = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (smp, st, rule), h in d[d.rule != "daily"].groupby(["sample", "structure", "rule"]):
        y = h.groupby("window").vs_daily.mean().reindex(wl)
        dd = d[(d["sample"] == smp) & (d.structure == st) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in wl if (h.window == w).any()]
        out.append(dict(sample=smp, structure=st, rule=rule, dpnl=h.vs_daily.mean(), years_pos=int((y > 0).sum()),
                        n_years=int(y.notna().sum()), worst_year=y.min(), tail_worst=min(tails), **{f"y{w}": y[w] for w in wl}))
    o = pd.DataFrame(out)
    o.to_csv(OUT / f"final_shift{tag}.csv", index=False)
    print(o.round(1).to_string(index=False))
