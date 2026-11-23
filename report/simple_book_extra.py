# -*- coding: utf-8 -*-
"""简化版报告：补跑第 272 步没有的规则（用户 11-21："为什么画到 15 天就截止了……20 天、30 天"），同样的引擎、参数、合约顺序（同 src/final_wk257.run）：
每 2 / 3 / 5 / 7 / 20 / 30 / 60 天（错开，各相位都跑）、每 30 / 60 天 + 末日 0.10、期初对冲后不动（方向敞口，只作参照）。
每份合约、每个相位存：d（比每日对冲，bp）、x（去掉大行情那几天的 d）、成本、手续费、冲击、成交次数。
自查：每 20 天、每 30 天 + 0.10 的 d、x 跟 p3/final_wk257/runs_g_<part>.npz 比。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/simple_book_extra.py <part>   → outputs/report_simple/extra_<part>.npz
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src import final_design272 as G
from src import final_intraday178 as E
from src.final_hol253 import date_mat
from src.final_opt255 import _lab, EV, M4
from src.final_wk257 import last_days
from src.p3 import OUTD

OUT = ROOT / "outputs" / "report_simple"
CELLS = [(2, None), (3, None), (5, None), (7, None), (20, None), (30, None), (60, None), (30, 0.10), (60, 0.10), (None, None)]


def run(part):
    torch.set_num_threads(3)
    t0 = time.time()
    L = last_days()
    z0 = np.load(G.OUT / f"contract_{part}.npz")
    Nc = len(z0["p0"])
    res = {}
    for n, h in CELLS:
        K = 1 if n is None else n
        for c in ("d", "x", "cost", "fee", "imp", "ntr"):
            res[f"{c}|{_lab(n, h)}"] = np.zeros((Nc, K))
    off = 0
    for name in E.SETS["call"][part]:
        D = E.load("call", name, part)
        keep = (D["meta"]["sample"].astype(str) == "711").values
        m = int(keep.sum())
        sl = slice(off, off + m)
        dm = date_mat(D, part, keep)
        live = D["B"]["mask"].numpy() > 0
        mk = torch.from_numpy(np.isin(dm, L) & live)
        drop = ((dm >= EV[0]) & (dm <= EV[1])) if part == "late" else (np.isin(dm, M4) if part == "early" else np.zeros(dm.shape, bool))
        with torch.no_grad():
            g0 = E.pnl(D, "daily", {}, intra=False, ret_daily=True)["pd"].double().numpy()
        for n, h in CELLS:
            lab = _lab(n, h)
            for ph in range(1 if n is None else n):
                prm = dict(n=10 ** 7, phase=0) if n is None else dict(n=n, phase=ph)
                with torch.no_grad():
                    o = E.pnl(D, "every_r", prm, intra=False, idle=0, ret_daily=True, **({} if h is None else dict(band_close=(mk, h))))
                dd = (o["pd"].double().numpy() - g0) * 1e4
                res[f"d|{lab}"][sl, ph] = dd.sum(1)[keep]
                res[f"x|{lab}"][sl, ph] = np.where(drop, 0.0, dd).sum(1)[keep]
                res[f"cost|{lab}"][sl, ph] = o["c"].double().numpy()[keep] * 1e4
                res[f"fee|{lab}"][sl, ph] = o["c_fee"].double().numpy()[keep] * 1e4
                res[f"imp|{lab}"][sl, ph] = o["c_imp"].double().numpy()[keep] * 1e4
                res[f"ntr|{lab}"][sl, ph] = o["ntr"].double().numpy()[keep]
        off += m
        print(part, name, round(time.time() - t0), "s", flush=True)
        del D
    assert off == Nc
    zg = np.load(OUTD / "final_wk257" / f"runs_g_{part}.npz")
    chk = {}
    for n, h in ((20, None), (30, 0.10)):
        lab = _lab(n, h)
        for c in ("d", "x"):
            ref = np.stack([zg[f"{c}|{lab}|{p}"] for p in range(n)], 1)
            chk[f"{c}|{lab}"] = float(np.abs(res[f"{c}|{lab}"] - ref).max())
    np.savez_compressed(OUT / f"extra_{part}.npz", **{k: v.astype(np.float32) for k, v in res.items()})
    print(part, "自查：跟第 260 步 runs_g 的最大差（bp）", chk, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
