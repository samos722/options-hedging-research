"""打乱检验：把每只股票每个窗口内的日收益随机重排（保留涨跌幅分布、去掉先后顺序 → 没有趋势 / 反转），
重建价格路径后重跑。暴露损益若来自真实的趋势，打乱后应接近 0；若打乱后仍在，就是机械性的。

python -m src.grid711_shuffle     # 711 只 × 9 窗口 × 真实 + 2 次打乱，12 进程约 9 分钟
"""
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G

RULES = {"snowball": ["every_10d", "every_5d", "ww_g100+上限5.0%", "ww_g30+上限10.0%"],
         "call": ["every_10d", "ww_g30+上限5.0%"]}
RMAP = {r.name: r for r in G.RULES + G.RULES_SB}
N_SHUF = 2


def one(code):
    close, _ = P._load(code)
    rng = np.random.default_rng(int(code))
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        for k in range(N_SHUF + 1):                   # k = 0：真实路径
            c = close.copy()
            if k:
                seg = np.log(close.loc[widx]).diff().values[1:]
                c.loc[widx[1:]] = close.loc[widx[0]] * np.exp(np.cumsum(rng.permutation(seg)))
                c = c.loc[:widx[-1]]
            vol = blended_hv(c)
            idx = widx[vol.reindex(widx).notna().values]
            for st, names in RULES.items():
                for side in (-1, 1):
                    p = option_path(st, side, c.loc[idx], vol.loc[idx], P._G["tables"])
                    a = run_rule(p, Rule("daily"), C.COST_BASE)
                    for nm in names:
                        b = run_rule(p, RMAP[nm], C.COST_BASE)
                        out.append((code, w, "真实" if k == 0 else "打乱", k, st, side, nm,
                                    (a.cost.sum() - b.cost.sum()) * 1e4, (b.gross_pnl.sum() - a.gross_pnl.sum()) * 1e4))
    return out


if __name__ == "__main__":
    codes = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(one, codes, chunksize=4):
            rows += r
    d = pd.DataFrame(rows, columns=["code", "window", "path", "k", "structure", "side", "rule", "saved", "expo"])
    d.to_parquet(G.OUT / "shuffle_test.parquet")
    pd.set_option("display.width", 250)
    m = d.groupby(["structure", "side", "rule", "path"]).agg(saved=("saved", "mean"), expo=("expo", "mean"),
                                                             expo_med=("expo", "median"), expo_sd=("expo", "std"))
    print(m.round(1).to_string())
    y = d.groupby(["structure", "side", "rule", "path", "window"]).expo.mean().unstack("window")[G.YEARS]
    print(y.round(0).to_string())
