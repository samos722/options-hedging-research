"""卖出 call：条带 + 强收条件（2026-11-01，用户问"条带 + 最终规则不行吗"）。

每种条带都比两个版本：只有条带；条带 + 强收条件（收盘位置 > 0.8 的日子若要顺着当天涨跌成交，这笔先不做，同最终规则）。
都守 5% 净 delta 上限。对照：每日对冲、最终规则（每日对冲 + 强收条件）。
条带：WW γ30（调回目标，即第一版）、WW γ100 / γ300 / γ1000（调到带边）、固定带宽 1% / 2%（调回目标）。
三种设定：711 只 1 月起息（2018 以后 9 个窗口）、711 只 7 月起息、另外 249 只。口径同 call_compare（前复权、按手取整、收盘涨跌停不能成交、计入期权费利息）。

python -m src.call_band_combo
"""
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, option_path
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .band_econ import _init
from .final_rules import RULES, strong_dir
from .call_compare import _windows, OUT
from .clv_holdout import holdout_codes

FIN = RULES["call"][2]
COND = dict(state_col="dir", state_mode="freeze")
BANDS = [("WW γ30（第一版）", RULES["call"][1])] + \
        [(f"WW γ{g}", Rule(f"ww{g}c", kind="ww", gamma_ra=g, risk_limit=0.05)) for g in (100, 300, 1000)] + \
        [(f"固定带宽 {b}%", Rule(f"b{b}c", kind="band", band=b / 100, to_center=True, risk_limit=0.05)) for b in (1, 2)]
VARIANTS = [("最终规则", "—", FIN)] + [(n, "只有条带", r) for n, r in BANDS] + [(n, "条带 + 强收条件", replace(r, **COND)) for n, r in BANDS]
W18 = [str(y) for y in range(2018, 2026)] + ["last1y"]
OUTD = OUT / "checks"


def process(args):
    code, sample, kind = args
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    rr = np.log(close).diff().dropna()
    dv_all = strong_dir(code, close, amount)["call"]
    out = []
    for w, widx in _windows(close, sample, kind).items():
        if sample == "711" and kind == "1 月起息" and w not in W18:
            continue
        if len(widx) < 200 or rr.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        p = option_path("call", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        p["dir"] = dv_all.reindex(widx).fillna(0.0).values
        pi = np.r_[0.0, C.R / C.DAYS * p.value.values[:-1]]
        a = run_rule(p, Rule("daily"), C.COST_BASE)
        pa = a.pnl.values + pi
        for name, ver, rule in VARIANTS:
            b = run_rule(p, rule, C.COST_BASE)
            pb = b.pnl.values + pi
            out.append(dict(sample=sample, kind=kind, code=code, window=w, band=name, version=ver, pnl=pb.sum() * 1e4, pnl_daily=pa.sum() * 1e4,
                            dpnl=(b.pnl.sum() - a.pnl.sum()) * 1e4, cost=b.cost.sum() * 1e4, n_trades=int(b.traded.sum()),
                            err=float(pb.std(ddof=1)) * np.sqrt(len(pb)) * 1e4, err_d=float(pa.std(ddof=1)) * np.sqrt(len(pa)) * 1e4))
    return out


def cvar(x, q=0.05):
    x = np.sort(np.asarray(x))
    return x[: max(1, int(round(len(x) * q)))].mean()


if __name__ == "__main__":
    from scipy import stats
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + [(c, "另外249", "1 月起息") for c in holdout_codes()]
    with Pool(12, initializer=_init) as pool:
        d = pd.DataFrame([r for rr in pool.imap_unordered(process, jobs, chunksize=4) for r in rr])
    d.to_csv(OUTD / "band_combo_contracts.csv", index=False)
    wm = []
    for (smp, kd, bn, ver, w), h in d.groupby(["sample", "kind", "band", "version", "window"]):
        wm.append(dict(sample=smp, kind=kd, band=bn, version=ver, window=w, dpnl=h.dpnl.mean(), cost=h.cost.mean(), n_trades=h.n_trades.mean(),
                       d_cvar5=cvar(h.pnl) - cvar(h.pnl_daily), d_cvar1=cvar(h.pnl, 0.01) - cvar(h.pnl_daily, 0.01),
                       err_ratio=h.err.mean() / h.err_d.mean() - 1))
    wm = pd.DataFrame(wm)
    wm.to_csv(OUTD / "band_combo_windows.csv", index=False)
    rows = []
    for (smp, kd, bn, ver), h in wm.groupby(["sample", "kind", "band", "version"]):
        h = h.set_index("window")
        fin = wm[(wm["sample"] == smp) & (wm.kind == kd) & (wm.band == "最终规则")].set_index("window").reindex(h.index)
        n = len(h)
        q = stats.t.ppf(0.975, n - 1)
        se = h.dpnl.std(ddof=1) / np.sqrt(n)
        diff = h.dpnl - fin.dpnl
        sd2 = diff.std(ddof=1) / np.sqrt(n)
        rows.append(dict(sample=smp, kind=kd, band=bn, version=ver, n_win=n, dpnl=h.dpnl.mean(), lo=h.dpnl.mean() - q * se, hi=h.dpnl.mean() + q * se,
                         win_pos=int((h.dpnl > 0).sum()), worst=h.dpnl.min(), vs_final=diff.mean(), vs_final_lo=diff.mean() - q * sd2,
                         vs_final_hi=diff.mean() + q * sd2, vs_final_pos=int((diff > 1e-9).sum()), d_cvar5=h.d_cvar5.mean(), d_cvar1=h.d_cvar1.mean(),
                         cost=h.cost.mean(), n_trades=h.n_trades.mean(), err_ratio=h.err_ratio.mean()))
    s = pd.DataFrame(rows)
    s["pass"] = (s.lo > 0) & (s.win_pos >= s.n_win - 1) & (s.d_cvar5 >= 0)
    s.to_csv(OUTD / "band_combo_summary.csv", index=False)
    pd.set_option("display.width", 260)
    for smp, kd in (("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息")):
        print("==", smp, kd)
        print(s[(s["sample"] == smp) & (s.kind == kd)][["band", "version", "dpnl", "lo", "hi", "win_pos", "n_win", "worst", "vs_final", "vs_final_lo",
                                                         "vs_final_hi", "d_cvar5", "d_cvar1", "cost", "n_trades", "pass"]].round(1).to_string(index=False))
