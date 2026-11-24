"""最终规则留下的净 delta 有多大：每份合约-年的平均 |净 delta|、99% 分位、最大值（占名义本金），
以及卖出 call 新规则连续几天不调（连续强收日）的分布。对照：每日对冲、第一版。711 只。

python -m src.final_exposure
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .final_rules import RULES, strong_dir

OUT = G.OUT


def process(code):
    close, amount = P._load(code)
    vol = blended_hv(close)
    dirs = strong_dir(code, close, amount)
    out, runs = [], []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            p["dir"] = dirs[st].reindex(widx).values
            for rule in rules:
                res = run_rule(p, rule, C.COST_BASE)
                nd = res.net_delta.abs().values
                out.append((code, w, st, rule.name, nd.mean(), np.quantile(nd, 0.99), nd.max()))
                if st == "call" and rule.name == "新规则":
                    skip = (~res.traded.values) & (np.abs(p.q_target.diff().fillna(0).values) > 1e-9)
                    k = 0
                    for v in skip:
                        if v:
                            k += 1
                        elif k:
                            runs.append(k)
                            k = 0
                    if k:
                        runs.append(k)
    return out, runs


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows, runs = [], []
    with Pool(12, initializer=P._init) as pool:
        for o, r in pool.imap_unordered(process, codes, chunksize=4):
            rows += o
            runs += r
    d = pd.DataFrame(rows, columns=["code", "window", "structure", "rule", "mean_abs", "p99_abs", "max_abs"])
    t = d.groupby(["structure", "rule"]).agg(mean_abs=("mean_abs", "mean"), p99=("p99_abs", "median"), max_median=("max_abs", "median"),
                                             max_p95=("max_abs", lambda s: s.quantile(0.95)), max_max=("max_abs", "max"))
    t = t * 100
    t.reset_index().to_csv(OUT / "final_exposure.csv", index=False)
    print("净 delta（占名义本金 %）：合约-年平均的 |净 delta|、合约-年 99% 分位的中位数、合约-年最大值的中位数 / 95% 分位 / 最大"); print(t.round(2).to_string())
    r = pd.Series(runs)
    dist = r.value_counts(normalize=True).sort_index()
    pd.DataFrame(dict(run_days=dist.index, share=dist.values)).to_csv(OUT / "final_skip_runs.csv", index=False)
    n_cy = len(d[(d.structure == "call") & (d.rule == "新规则")])
    pd.DataFrame([dict(item="skip_days_per_cy", value=r.sum() / n_cy), dict(item="max_run", value=int(r.max()))]).to_csv(OUT / "final_skip_stats.csv", index=False)
    print("\n卖出 call 新规则：连续不调的天数分布", dist.head(6).round(3).to_dict(), "最长", int(r.max()), "；每份合约-年不调的天数", round(r.sum() / len(d[(d.structure == "call") & (d.rule == "新规则")]), 1))
