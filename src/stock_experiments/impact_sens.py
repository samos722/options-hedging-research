"""冲击成本参数敏感性：冲击项 ∝ η·√N，对基准（N=1 亿、η=0.7）乘 m ∈ {0.25, 0.5, 1, 2, 4}。
m=0.25 ≈ 每份 625 万元，m=4 ≈ 每份 16 亿元（或等价地调 η）。抽 1/4 的股票。"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, summarize, option_path, trailing_vr, windows
from .data import blended_hv
from .fetch_stocks import INFO_FILE, STOCK_DIR
from . import stock_pipeline as P

MULTS = (0.25, 0.5, 1.0, 2.0, 4.0)
RULES = [Rule("daily"), Rule("ww_g30", kind="ww", gamma_ra=30), Rule("ww_g100", kind="ww", gamma_ra=100),
         Rule("ww_g300", kind="ww", gamma_ra=300),
         Rule("ww_g100+上限7.5%", kind="ww", gamma_ra=100, risk_limit=0.075),
         Rule("ww_g30+上限15.0%", kind="ww", gamma_ra=30, risk_limit=0.15),
         Rule("ww_g300+上限5.0%", kind="ww", gamma_ra=300, risk_limit=0.05),
         Rule("band_3%_edge", kind="band", band=0.03), Rule("band_5%_edge", kind="band", band=0.05),
         Rule("band_8%_edge", kind="band", band=0.08)]


def process(code):
    try:
        close, amount = P._load(code)
    except Exception:
        return None
    if len(close) < 300:
        return None
    vol, vr = blended_hv(close), trailing_vr(close)
    r = np.log(close).diff().dropna()
    base_eta = C.IMPACT["eta"]
    out = []
    for w, widx in windows(close.index).items():
        if len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st in ("snowball", "call"):
            for side in (1, -1):
                p = option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"])
                p["limit_dir"] = P._limit_dir(code, p.ret)
                p["adv"] = amount.rolling(20, min_periods=5).mean().shift(1).reindex(p.index).bfill().values
                for m in MULTS:
                    C.IMPACT["eta"] = base_eta * m
                    base = run_rule(p, Rule("daily"), C.IMPACT_LAM)
                    bs = summarize(p, base)
                    for rule in RULES:
                        res = base if rule.name == "daily" else run_rule(p, rule, C.IMPACT_LAM, vr)
                        s = summarize(p, res)
                        diff = res.gross_pnl - base.gross_pnl
                        out.append((code, w, st, side, m, rule.name, s["pnl"], s["cost"], bs["cost"], bs["pnl"],
                                    diff.std() * np.sqrt(C.DAYS)))
                C.IMPACT["eta"] = base_eta
    return out


def main(processes=12):
    info = pd.read_csv(INFO_FILE, dtype={"code": str})
    codes = [c for c in info.code if (STOCK_DIR / f"{c}.csv").exists()][::4]
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for n, res in enumerate(pool.imap_unordered(process, codes)):
            if res:
                rows += res
            if n % 60 == 0:
                print(f"  {n}/{len(codes)}", flush=True)
    df = pd.DataFrame(rows, columns=["code", "window", "structure", "side", "mult", "rule", "pnl", "cost",
                                     "daily_cost", "daily_pnl", "te"])
    df.to_parquet(P.OUT / "impact_sens.parquet")
    print("done", len(df))


def report():
    """各冲击倍数下：每日对冲成本、帕累托拐点、CVaR5 限额 X 下节省最多的规则（样本内外合并，双方合并）。"""
    from .pareto import pareto_mask, knee
    from .experiments import IN_SAMPLE, OUT_SAMPLE
    d = pd.read_parquet(P.OUT / "impact_sens.parquet")
    d = d[d.window.isin(IN_SAMPLE + OUT_SAMPLE)]

    def cv(x):
        x = np.sort(np.asarray(x))
        return x[:max(1, int(np.ceil(len(x) * 0.05)))].mean()
    rows = []
    for (st, m), g in d.groupby(["structure", "mult"]):
        ob = g.groupby("rule").apply(lambda x: pd.Series(dict(
            saved=((x.daily_cost - x.cost) * 1e4).mean(), cvar5=cv((x.pnl - x.daily_pnl) * 1e4))))
        f = ob[pareto_mask(ob)]
        kn = knee(f.reset_index())
        for X in (100, 200, 300):
            ok = ob[ob.cvar5 >= -X]
            b = ok.saved.idxmax()
            rows.append(dict(structure=st, mult=m, daily_cost=g.daily_cost.mean() * 1e4, knee=kn,
                             knee_saved=ob.loc[kn, "saved"], knee_cvar=ob.loc[kn, "cvar5"], X=X, best_at_X=b,
                             saved_at_X=ob.loc[b, "saved"]))
    s = pd.DataFrame(rows)
    s.to_csv(P.OUT / "impact_sensitivity_summary.csv", index=False)
    return s


if __name__ == "__main__":
    import sys
    if "report" not in sys.argv:
        main()
    print(report().round(1).to_string(index=False))
