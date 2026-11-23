"""卖出雪球稳妥版的两个参数一次改一个，看是平台还是尖峰：VWAP 阈值 0.1 / 0.25（稳妥版）/ 0.42σ（创业板上限 2.5%）；
创业板上限 2% / 2.5% / 3% / 5%（VWAP 阈值 0.25σ）。创业板一律 WW γ100，主板 WW γ30 + 上限 5%。
1 月 / 7 月起息 × 711 / 另外 249 只，全样本。只有手续费。

python -m src.combo_ofat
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
from .fetch_raw_daily import RAW_DIR
from .final_combo import MAIN
from .final_rules import RULES, W30
from .final_shift import windows_jul
from .vwap_rules2 import dirs as vwap_dirs

OUT = G.OUT
VARS = [("VWAP 阈值", 0.1, 0.025), ("VWAP 阈值", 0.25, 0.025), ("VWAP 阈值", 0.42, 0.025),
        ("创业板上限", 0.25, 0.02), ("创业板上限", 0.25, 0.03), ("创业板上限", 0.25, 0.05)]


def cnx(L):
    return replace(W30, gamma_ra=100, risk_limit=L, state_col="dir", state_mode="force")


def process(args):
    code, sample = args
    close, amount = P._load(code)
    if len(close) < 300 or not (RAW_DIR / f"{code}.csv").exists():
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    vd = vwap_dirs(code, close, amount)
    gem = code[:2] == "30"
    out = []
    for kind, wins in (("1 月起息", {w: i for w, i in windows(close.index).items() if w in G.YEARS}), ("7 月起息", windows_jul(close.index))):
        for w, widx in wins.items():
            if len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
            p = option_path("snowball", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            out.append((sample, kind, code, w, "daily", run_rule(p, RULES["snowball"][0], C.COST_BASE).pnl.sum()))
            for prm, th, L in VARS:
                p["dir"] = vd[f"dir_{th:g}"].reindex(widx).values
                out.append((sample, kind, code, w, f"{prm}|{th:g}|{L:g}", run_rule(p, cnx(L) if gem else MAIN, C.COST_BASE).pnl.sum()))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711") for c in main] + [(c, "另外249") for c in holdout_codes()]
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows, columns=["sample", "kind", "code", "window", "rule", "pnl"])
    d["pnl"] *= 1e4
    w = d.pivot_table(index=["sample", "kind", "code", "window"], columns="rule", values="pnl").reset_index()
    out = []
    for (smp, kind), h in w.groupby(["sample", "kind"]):
        for prm, th, L in VARS:
            c = f"{prm}|{th:g}|{L:g}"
            y = h.groupby("window").apply(lambda x: (x[c] - x.daily).mean())
            tails = [G.cvar5(x[c]) - G.cvar5(x.daily) for _, x in h.groupby("window")]
            out.append(dict(sample=smp, kind=kind, param=prm, th=th, cap=L, dpnl=(h[c] - h.daily).mean(), years_pos=int((y > 0).sum()),
                            n_years=int(y.notna().sum()), worst_year=y.min(), tail_worst=min(tails)))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "combo_ofat.csv", index=False)
    print(o.round(1).to_string(index=False))
