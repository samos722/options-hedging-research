"""波动率估计方法的敏感性：同一批规则在不同 vol 估计下，帕累托前沿与推荐是否改变。
抽 240 只股票，只用实际手续费。"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, summarize, option_path, trailing_vr, windows
from .data import blended_hv
from . import stock_pipeline as P
from .delisted import RULES

VOLS = {
    "基准混合": dict(kind="blend", w={20: 0.15, 60: 0.25, 120: 0.30, 250: 0.30}),
    "偏短期": dict(kind="blend", w={20: 0.40, 60: 0.30, 120: 0.20, 250: 0.10}),
    "偏长期": dict(kind="blend", w={20: 0.05, 60: 0.15, 120: 0.30, 250: 0.50}),
    "EWMA0.94": dict(kind="ewma", lam=0.94),
}


def make_vol(close, spec):
    if spec["kind"] == "blend":
        return blended_hv(close, spec["w"])
    r = np.log(close).diff()
    v = (r ** 2).ewm(alpha=1 - spec["lam"], min_periods=20).mean()
    return np.sqrt(v * C.DAYS).rename("vol")


def process(code):
    try:
        close, amount = P._load(code)
    except Exception:
        return None
    if len(close) < 300:
        return None
    vr = trailing_vr(close)
    r = np.log(close).diff().dropna()
    out = []
    for vname, spec in VOLS.items():
        vol = make_vol(close, spec)
        for w, widx in windows(close.index).items():
            if len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
                continue
            widx = widx[vol.reindex(widx).notna().values]
            for st in ("snowball", "call"):
                for side in (1, -1):
                    p = option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"])
                    p["limit_dir"] = P._limit_dir(code, p.ret)
                    base = run_rule(p, Rule("daily"), C.COST_BASE)
                    bs = summarize(p, base)
                    for rule in RULES:
                        res = base if rule.name == "daily" else run_rule(p, rule, C.COST_BASE, vr)
                        s = summarize(p, res)
                        out.append((code, vname, w, st, side, rule.name, s["pnl"], s["cost"], bs["cost"], bs["pnl"],
                                    s["p99_abs_net_delta"]))
    return out


def run(processes=12):
    info = pd.read_csv(P.INFO_FILE, dtype={"code": str})
    codes = [c for c in info.code if (P.STOCK_DIR / f"{c}.csv").exists()][1::4]
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for res in pool.imap_unordered(process, codes):
            if res:
                rows += res
    df = pd.DataFrame(rows, columns=["code", "vol_method", "window", "structure", "side", "rule", "pnl", "cost",
                                     "daily_cost", "daily_pnl", "p99_net"])
    df.to_parquet(P.OUT / "vol_sens.parquet")
    print("done", len(df))


if __name__ == "__main__":
    run()


def report():
    """各 vol 方法下：每日对冲成本、核心规则的（节省, CVaR5）、前沿重合度、拐点。"""
    from .pareto import pareto_mask, knee
    from .experiments import IN_SAMPLE, OUT_SAMPLE
    d = pd.read_parquet(P.OUT / "vol_sens.parquet")
    d = d[d.window.isin(IN_SAMPLE + OUT_SAMPLE)]

    def cv(x):
        x = np.sort(np.asarray(x))
        return x[:max(1, int(np.ceil(len(x) * 0.05)))].mean()
    o = d.groupby(["vol_method", "structure", "rule"]).apply(lambda g: pd.Series(dict(
        daily_cost=g.daily_cost.mean() * 1e4, saved=((g.daily_cost - g.cost) * 1e4).mean(),
        cvar5=cv((g.pnl - g.daily_pnl) * 1e4)))).reset_index()
    rows = []
    for st in ("snowball", "call"):
        base = o[(o.structure == st) & (o.vol_method == "基准混合")].set_index("rule")
        fb = set(base[pareto_mask(base)].index)
        for vm in VOLS:
            g = o[(o.structure == st) & (o.vol_method == vm)].set_index("rule")
            f = g[pareto_mask(g)]
            rows.append(dict(structure=st, vol_method=vm, daily_cost=g.daily_cost.iloc[0],
                             front_overlap_with_base=len(set(f.index) & fb) / len(fb),
                             knee=knee(f.reset_index())))
    s = pd.DataFrame(rows)
    o.to_csv(P.OUT / "vol_sens_objectives.csv", index=False)
    s.to_csv(P.OUT / "vol_sens_summary.csv", index=False)
    return o, s
