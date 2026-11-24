# -*- coding: utf-8 -*-
"""简化版报告：每日对冲的绝对 PnL 拆开——权利金、到期赔付、股票对冲盈亏（含资金成本）、交易成本，按每种账（同第 272 步的抽账）平均。
每份合约：期权腿 = Σ opt（opt[0] = 0，之后 = −(V_t − V_{t−1})，到期那天 = −(赔付 − 前一天 BS 价)），所以 期权腿 = 权利金 − 赔付；
权利金 = 起息日 BS 价（加权历史波动，final_call172 的做法）；对冲腿 = p + c − 期权腿。自查：p0 跟 contract_<part>.npz 一样。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.simple_book_abs → outputs/report_simple/abs_decomp.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src import final_design272 as G
from src import final_etf236 as X
from src import final_intraday178 as E
from src.pricing import bs_call_greeks

OUT = ROOT / "outputs" / "report_simple"


def main():
    torch.set_num_threads(3)
    rows = []
    for part in X.PARTS:
        z0 = np.load(G.OUT / f"contract_{part}.npz")
        Nc = len(z0["p0"])
        prem, optleg, p0, c0 = (np.zeros(Nc) for _ in range(4))
        off = 0
        for name in E.SETS["call"][part]:
            D = E.load("call", name, part)
            keep = (D["meta"]["sample"].astype(str) == "711").values
            m = int(keep.sum())
            sl = slice(off, off + m)
            B = D["B"]
            vol0 = B["F"][:, 0, 2].double().numpy() if torch.is_tensor(B["F"]) else np.asarray(B["F"])[:, 0, 2]
            prem[sl] = np.asarray(bs_call_greeks(np.ones(len(vol0)), 1.0, vol0)[0])[keep] * 1e4
            optleg[sl] = (B["opt"] * B["mask"]).sum(1).double().numpy()[keep] * 1e4
            with torch.no_grad():
                o = E.pnl(D, "daily", {}, intra=False)
            p0[sl] = o["p"].double().numpy()[keep] * 1e4
            c0[sl] = o["c"].double().numpy()[keep] * 1e4
            off += m
            del D
        assert off == Nc
        print(part, "自查 p0 最大差 bp", float(np.abs(p0 - z0["p0"] * 1e4).max()), flush=True)
        hedge = p0 + c0 - optleg
        meta, _, _, _ = X.load(part)
        P, wins = G._picks(part, meta)
        for des, lst in P.items():
            if des == "随机 60":
                continue
            pl = np.concatenate([q for _, q in lst])
            rows.append(dict(part=part, design=des, premium=prem[pl].mean(), payoff=(prem - optleg)[pl].mean(), hedge=hedge[pl].mean(),
                             cost=c0[pl].mean(), total=p0[pl].mean()))
    R = pd.DataFrame(rows)
    R["check"] = R.premium - R.payoff + R.hedge - R.cost - R.total
    R.to_csv(OUT / "abs_decomp.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(R.round(1).to_string())


if __name__ == "__main__":
    main()
