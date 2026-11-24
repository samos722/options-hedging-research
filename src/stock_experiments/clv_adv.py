"""第六步：收盘位置条件只在成交额够大的股票-日上用（20 日均成交额，昨日为止，事先可知）。
强收后的反转在成交额大的股票上更强，小成交额上几乎没有；卖出雪球加条件后的增益随成交额单调上升（< 1 亿为负）。
门槛 = 0 / 1 亿 / 3 亿 / 10 亿，|涨跌| 保护 = 不限 / ≤ 2σ。相对每日对冲比较。711 只，只有手续费，不处理涨跌停。

python -m src.clv_adv run
python -m src.clv_adv
"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule, run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G
from .clv_guard import dirs_for, report

OUT = G.OUT
BASES = [Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05),
         Rule("ww_g100+上限5.0%", kind="ww", gamma_ra=100, risk_limit=0.05),
         Rule("ww_g30+上限5.0%+调到中心", kind="ww", gamma_ra=30, risk_limit=0.05, to_center=True)]
THR = {"adv0": 0, "adv1亿": 1e8, "adv3亿": 3e8, "adv10亿": 1e9}
ZS = ("z∞", "z2")
RULES = [Rule("daily")] + BASES + [replace(b, name=f"{b.name}|clv|{z}|{a}", state_col=f"dir_{z}_{a}", state_mode="both")
                                   for b in BASES for z in ZS for a in THR]


def process(code):
    close, amount = P._load(code)
    vol = blended_hv(close)
    base = dirs_for(code, close)
    adv = amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index)
    dirs = {f"dir_{z}_{a}": pd.Series(np.where(adv.values >= t, base[f"dir_{z}"].values, 0), index=close.index)
            for z in ZS for a, t in THR.items()}
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        for st in ("snowball", "call"):
            for side in (-1, 1):
                p = option_path(st, side, close.loc[widx], vol.loc[widx], P._G["tables"])
                for c, s in dirs.items():
                    p[c] = s.reindex(widx).values
                for rule in RULES:
                    res = run_rule(p, rule, C.COST_BASE)
                    out.append((code, w, st, side, rule.name, res.pnl.sum(), res.cost.sum(), res.gross_pnl.sum(),
                                int(res.traded.sum())))
    return out


def run(processes=12):
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=2):
            rows += r
    pd.DataFrame(rows, columns=["code", "window", "structure", "side", "rule", "pnl", "cost", "gross", "n_trades"]) \
        .to_parquet(OUT / "clv_adv.parquet")


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    if "run" in sys.argv:
        run()
    o = report("clv_adv")
    for (st, side), h in o.groupby(["structure", "side"]):
        if side != -1:
            continue
        print(f"\n== {st} side={side:+d}（相对每日对冲，bp/年）")
        print(h.drop(columns=["structure", "side"]).sort_values("worst_year", ascending=False).round(1).to_string(index=False))
