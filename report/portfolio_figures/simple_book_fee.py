# -*- coding: utf-8 -*-
"""简化版报告用：把第 272 步那几条规则的交易成本拆成手续费、冲击两块（第 272 步只存了合计）。
跟 src/final_design272.contract() 同样的规则、参数、合约顺序重跑引擎（只取成本），"每天查 0.05 带"同 src/final_tol237.run_stag()。
自查：成本合计、d 跟 p3/final_design272/contract_<part>.npz 存的逐份比。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m report.simple_book_fee <part>
    → outputs/report_simple/fee_<part>.npz（键：fee|<规则>、imp|<规则>，形状 = 合约数 × 相位数；fee0、imp0 = 每日对冲；都是 bp / 份）
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src import final_design272 as G
from src import final_intraday178 as E
from src.final_hol253 import date_mat
from src.final_opt255 import _lab
from src.final_tplus201 import _phase
from src.final_wk257 import last_days

OUT = ROOT / "outputs" / "report_simple"


def run(part):
    torch.set_num_threads(3)
    t0 = time.time()
    L = last_days()
    z0 = dict(np.load(G.OUT / f"contract_{part}.npz"))
    Nc = len(z0["p0"])
    labs = [(_lab(n, h), n, h) for n, h in G.RULES]
    res = {"fee0": np.zeros(Nc), "imp0": np.zeros(Nc)}
    for lab, n, h in labs:
        K = 1 if n is None else n
        res[f"fee|{lab}"], res[f"imp|{lab}"] = np.zeros((Nc, K)), np.zeros((Nc, K))
    res["fee|band"], res["imp|band"] = np.zeros((Nc, 1)), np.zeros((Nc, 1))
    chk = {}
    off = 0
    for name in E.SETS["call"][part]:
        D = E.load("call", name, part)
        keep = (D["meta"]["sample"].astype(str) == "711").values
        m = int(keep.sum())
        sl = slice(off, off + m)
        live = D["B"]["mask"].numpy() > 0
        dm = date_mat(D, part, keep)
        mk = torch.from_numpy(np.isin(dm, L) & live)
        with torch.no_grad():
            o = E.pnl(D, "daily", {}, intra=False)
        p0 = o["p"].double().numpy()[keep]
        res["fee0"][sl] = o["c_fee"].double().numpy()[keep] * 1e4
        res["imp0"][sl] = o["c_imp"].double().numpy()[keep] * 1e4
        chk["p0"] = max(chk.get("p0", 0.0), float(np.abs(p0 - z0["p0"][sl]).max()))
        chk["c0"] = max(chk.get("c0", 0.0), float(np.abs(o["c"].double().numpy()[keep] - z0["c0"][sl]).max() * 1e4))
        chk["c0=fee+imp"] = max(chk.get("c0=fee+imp", 0.0), float(np.abs((o["c"] - o["c_fee"] - o["c_imp"]).double().numpy()[keep]).max() * 1e4))
        for lab, n, h in labs:
            K = 1 if n is None else n
            for ph in range(K):
                prm = dict(n=10 ** 7, phase=0) if n is None else dict(n=n, phase=ph)
                with torch.no_grad():
                    o = E.pnl(D, "every_r", prm, intra=False, idle=0, **({} if h is None else dict(band_close=(mk, h))))
                res[f"fee|{lab}"][sl, ph] = o["c_fee"].double().numpy()[keep] * 1e4
                res[f"imp|{lab}"][sl, ph] = o["c_imp"].double().numpy()[keep] * 1e4
                c = o["c"].double().numpy()[keep] * 1e4
                d = (o["p"].double().numpy()[keep] - p0) * 1e4
                chk["cost"] = max(chk.get("cost", 0.0), float(np.abs(c - z0[f"cost|{lab}"][sl, ph]).max()))
                chk["d"] = max(chk.get("d", 0.0), float(np.abs(d - z0[f"d|{lab}"][sl, ph]).max()))
                chk["c=fee+imp"] = max(chk.get("c=fee+imp", 0.0), float(np.abs(c - res[f"fee|{lab}"][sl, ph] - res[f"imp|{lab}"][sl, ph]).max()))
        N_ = D["B"]["S"].shape[0]                                              # 每天查 0.05 带：同 final_tol237.run_stag（N = 30、H = 0.05）
        ph = _phase(30, name, N_)
        first = (30 - ph) % 30
        first[first == 0] = 30
        fc = np.zeros(live.shape, dtype=bool)
        fc[np.arange(N_), np.minimum(first, live.shape[1] - 1)] = True
        fc &= live
        with torch.no_grad():
            o = E.pnl(D, "dtol", dict(h=0.05), intra=False, idle=30, force_close=torch.from_numpy(fc))
        res["fee|band"][sl, 0] = o["c_fee"].double().numpy()[keep] * 1e4
        res["imp|band"][sl, 0] = o["c_imp"].double().numpy()[keep] * 1e4
        c = o["c"].double().numpy()[keep] * 1e4
        chk["cost_band"] = max(chk.get("cost_band", 0.0), float(np.abs(c - z0["cost|band"][sl, 0]).max()))
        chk["d_band"] = max(chk.get("d_band", 0.0), float(np.abs((o["p"].double().numpy()[keep] - p0) * 1e4 - z0["d|band"][sl, 0]).max()))
        off += m
        print(part, name, round(time.time() - t0), "s", {k: round(v, 5) for k, v in chk.items()}, flush=True)
        del D
    assert off == Nc
    np.savez_compressed(OUT / f"fee_{part}.npz", **{k: v.astype(np.float32) for k, v in res.items()})
    print(part, "自查（最大差，bp；p0 是收益率）", {k: round(v, 6) for k, v in chk.items()}, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
