"""第八步：换一批股票检验——963 只里不在 711 平衡面板中的股票（多为 2016 年后上市，条件的设计没有用到它们）。
每只股票只用它有完整窗口的年份（交易日 ≥ 200、起点前至少 60 天）。规则：第一版的选择、新规则、对照。只有手续费，不处理涨跌停。

python -m src.clv_holdout run
python -m src.clv_holdout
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
W30 = Rule("ww_g30+上限5.0%", kind="ww", gamma_ra=30, risk_limit=0.05)
W100 = Rule("ww_g100+上限5.0%", kind="ww", gamma_ra=100, risk_limit=0.05)
CTR = Rule("ww_g30+上限5.0%+调到中心", kind="ww", gamma_ra=30, risk_limit=0.05, to_center=True)
RULES = [Rule("daily"), W30, W100, CTR,
         replace(W30, name="ww_g30+上限5.0%|clv|z∞|adv0", state_col="dir_z∞_adv0", state_mode="both"),
         replace(W30, name="ww_g30+上限5.0%|clv|z∞|adv1亿", state_col="dir_z∞_adv1亿", state_mode="both"),
         replace(CTR, name="ww_g30+上限5.0%+调到中心|clv|z2|adv0", state_col="dir_z2_adv0", state_mode="both"),
         Rule("daily|clv|z2|adv1亿|freeze", state_col="dir_z2_adv1亿", state_mode="freeze"),
         Rule("daily|clv|z2|adv0|freeze", state_col="dir_z2_adv0", state_mode="freeze")]


def holdout_codes():
    info = pd.read_csv(P.INFO_FILE, dtype={"code": str})
    used = set(pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code)
    return [c for c in info.code if c not in used and (P.STOCK_DIR / f"{c}.csv").exists()]


def process(code):
    close, amount = P._load(code)
    if len(close) < 300:
        return []
    vol = blended_hv(close)
    r = np.log(close).diff().dropna()
    base = dirs_for(code, close)
    adv = amount.rolling(20, min_periods=10).mean().shift(1).reindex(close.index)
    dirs = {f"dir_{z}_{a}": pd.Series(np.where(adv.values >= t, base[f"dir_{z}"].values, 0), index=close.index)
            for z in ("z∞", "z2") for a, t in (("adv0", 0), ("adv1亿", 1e8))}
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS or len(widx) < 200 or r.index.searchsorted(widx[0]) < 60:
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
    codes = holdout_codes()
    print(len(codes), "只", flush=True)
    rows = []
    with Pool(processes, initializer=P._init) as pool:
        for r in pool.imap_unordered(process, codes, chunksize=2):
            rows += r
    pd.DataFrame(rows, columns=["code", "window", "structure", "side", "rule", "pnl", "cost", "gross", "n_trades"]) \
        .to_parquet(OUT / "clv_holdout.parquet")


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 200)
    if "run" in sys.argv:
        run()
    d = pd.read_parquet(OUT / "clv_holdout.parquet")
    print("股票数", d.code.nunique(), "；每年合约数：", d[(d.rule == "daily") & (d.structure == "call") & (d.side == -1)]
          .groupby("window").size().reindex(G.YEARS).to_dict())
    o = report("clv_holdout")
    for (st, side), h in o.groupby(["structure", "side"]):
        if side != -1:
            continue
        print(f"\n== 换一批股票：{st} side={side:+d}（相对每日对冲，bp/年）")
        print(h.drop(columns=["structure", "side"]).sort_values("worst_year", ascending=False).round(1).to_string(index=False))
