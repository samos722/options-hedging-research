"""卖出雪球 VWAP 版（WW γ30 + 上限 5%，收盘相对 VWAP 偏离 > 0.25σ 时逆向成交调到目标）在 7 月起息窗口上的复核，
与收盘位置版（最终规则）、第一版对照。主样本 711 只 + 另外 249 只。只有手续费。

python -m src.vwap_shift
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, option_path
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .clv_holdout import holdout_codes
from .fetch_raw_daily import RAW_DIR
from .final_rules import RULES, W30, strong_dir
from .final_shift import WINS, windows_jul
from .vwap_rules2 import dirs as vwap_dirs

OUT = G.OUT
VWR = replace(W30, name="VWAP 版", state_col="dir_v", state_mode="force")


def process(args):
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300 or not (RAW_DIR / f"{code}.csv").exists():
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    d = strong_dir(code, close, amount)["snowball"]
    dv = vwap_dirs(code, close, amount)["dir_0.25"]
    out = []
    for w, widx in windows_jul(close.index).items():
        if r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        p = option_path("snowball", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        p["dir"], p["dir_v"] = d.reindex(widx).values, dv.reindex(widx).values
        for rule in RULES["snowball"] + [VWR]:
            out.append((sample, code, w, rule.name, run_rule(p, rule, C.COST_BASE).pnl.sum()))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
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
        y = h.groupby("window").vs_daily.mean().reindex(WINS)
        dd = d[(d["sample"] == smp) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in WINS if (h.window == w).any()]
        out.append(dict(sample=smp, rule=rule, dpnl=h.vs_daily.mean(), years_pos=int((y > 0).sum()), n_years=int(y.notna().sum()),
                        worst_year=y.min(), tail_worst=min(tails)))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "vwap_shift.csv", index=False)
    print(o.round(1).to_string(index=False))
