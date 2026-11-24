"""ST 股（涨跌幅 5%）的涨跌停日在 _limit_dir 里没有单列。用不复权价估计有多少：收盘 = 前收 × 1.05（或 0.95）四舍五入到分、
且收在当天最高（最低），前后 60 个交易日内没有超过 5.5% 的涨跌（只在 5% 限制下交易）。711 只，2017-10 起。
再把这些日子的状态记 0（与其他涨跌停日一样），重跑两条最终规则，看相对每日对冲的平均变多少。

python -m src.check_st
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


def st_days(code):
    x = pd.read_csv(C.DATA_DIR / "stocks_raw" / f"{code}.csv", parse_dates=["date"]).set_index("date")
    x = x[x.index >= "2017-10-01"]
    pc = x.close.shift(1)
    hit = ((x.close == (pc * 1.05).round(2)) & (x.close == x.high)) | ((x.close == (pc * 0.95).round(2)) & (x.close == x.low))
    quiet = ~((x.close / pc - 1).abs() > 0.055).rolling(121, center=True, min_periods=1).max().astype(bool)
    return (hit & quiet), len(x)


def process(code):
    """把估计的 ST 涨跌停日也当作涨跌停（状态记 0），重跑两条最终规则。"""
    close, amount = P._load(code)
    vol = blended_hv(close)
    dirs = strong_dir(code, close, amount)
    m = st_days(code)[0].reindex(close.index).fillna(False).values
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st, rules in RULES.items():
            p = option_path(st, -1, close.loc[widx], vol.loc[widx], P._G["tables"])
            base = run_rule(p, rules[0], C.COST_BASE).pnl.sum()
            for tag, dv in (("原样", dirs[st].values), ("ST 涨跌停日记 0", np.where(m, 0.0, dirs[st].values))):
                p["dir"] = pd.Series(dv, index=close.index).reindex(widx).values
                out.append((code, w, st, tag, (run_rule(p, rules[2], C.COST_BASE).pnl.sum() - base) * 1e4))
    return out


if __name__ == "__main__":
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    cnt = [st_days(c) for c in codes]
    tot, n = sum(k for _, k in cnt), sum(int(h.sum()) for h, _ in cnt)
    rows = []
    with Pool(12, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=4):
            rows += r
    d = pd.DataFrame(rows, columns=["code", "window", "structure", "case", "vs_daily"])
    t = d.groupby(["structure", "case"]).vs_daily.mean().unstack()
    out = pd.DataFrame(dict(item=["stock_days", "st_limit_days", "share", "stocks_with_3plus",
                                  "call_orig", "call_excl", "snowball_orig", "snowball_excl"],
                            value=[tot, n, n / tot, sum(int(h.sum()) >= 3 for h, _ in cnt),
                                   t.loc["call", "原样"], t.loc["call", "ST 涨跌停日记 0"], t.loc["snowball", "原样"], t.loc["snowball", "ST 涨跌停日记 0"]]))
    out.to_csv(OUT / "check_st.csv", index=False)
    print(out.to_string(index=False))
