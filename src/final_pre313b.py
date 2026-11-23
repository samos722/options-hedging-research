# -*- coding: utf-8 -*-
"""第 313b 步（研究日志"第 313b、319 步登记"）：2011 年 4—12 月起息的 1 年期平值 call——第二段留出集，只给下一条"最后的规则"用一次。照 final_pre313（第 313a 步）。
照 final_pre289（第 289 步建合约）和 final_book292.prep（第 292 步建整本账模拟器的输入），只换起息月、名字、大行情、输出目录，不改原文件。
这里只建合约、做自查、算每日对冲的成本（额度）；不跑任何候选规则。
    S289_DATA_DIR=/Users/yrx/GitHub/my_repo/cms/data_ext S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_pre313b build [进程数]
    （同上）-m src.final_pre313b prep
    （同上）-m src.final_pre313b budget
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_pre289 as P9
from .p3 import OUTD

OUT = OUTD / "final_pre313b"
MONTHS = [f"2011-{m:02d}" for m in range(4, 13)]
NAME = "callH11_real"
PART = "h11"
KIND = "2011"
EV = ()                                # 事先不定大行情（第 313b 步登记）


def _patch():
    P9.MONTHS = MONTHS
    P9.NAME = NAME
    P9.PART = PART
    P9.KIND = KIND
    P9.EV = EV


def _init():
    from . import final_call172 as F172
    _patch()
    F172._init_real()


def _one(args):
    _patch()
    return P9._one(args)


def build(procs=8):
    from multiprocessing import Pool
    from . import p3_dl9 as D9
    P9._ext()
    _patch()
    jobs = [(c, "711", KIND, "real", -1, None) for c in P9._codes()]
    t0 = time.time()
    with Pool(int(procs), initializer=_init) as pool:
        recs = [r for rr in pool.imap_unordered(_one, jobs, chunksize=4) for r in rr]
    recs.sort(key=lambda r: (str(r["code"]), str(r["window"])))
    D9._save(recs, NAME)
    w = pd.Series([str(r["window"]) for r in recs])
    print(NAME, len(recs), "份", round(time.time() - t0), "秒；每月份数", w.value_counts().sort_index().to_dict(), flush=True)


def prep():
    """同 final_book292.prep，合约换成 callH12_real、日历换成 2011-06～2014-12。"""
    from . import final_intraday178 as E
    from .final_wk257 import last_days
    P9._ext()
    _patch()
    OUT.mkdir(parents=True, exist_ok=True)
    L = last_days()
    D = P9.load()
    B = D["B"]
    dm, worst = P9.date_mat(D)
    assert worst < 1e-4, worst
    live = B["mask"].numpy() > 0
    z = {k: B[k].numpy().astype(np.float64 if k in ("S", "delta") else np.float32) for k in ("S", "delta", "sd", "adv", "lim", "roll", "mask")}
    z["mk"] = np.isin(dm, L) & live
    drop = np.zeros(dm.shape, bool)
    for a, b in EV:
        drop |= (dm >= a) & (dm <= b)
    z["drop"] = drop
    z["window"] = D["meta"].window.astype(str).values
    with torch.no_grad():
        o0 = E.pnl(D, "daily", {}, intra=False, ret_daily=True)
    z["p0"] = o0["p"].double().numpy()
    z["c0"] = o0["c"].double().numpy()
    np.savez_compressed(OUT / f"arr_{PART}.npz", **z)
    cal = pd.read_csv(C.DATA_DIR / "prices" / "sh000300.csv", parse_dates=["date"]).date
    cal = cal[(cal >= "2011-01-01") & (cal <= "2014-12-31")].reset_index(drop=True)
    cal_int = cal.dt.strftime("%Y%m%d").astype(int).values
    codes = D["meta"].code.astype(str).str.zfill(6).values
    uc = np.unique(codes)
    Rc = np.zeros((len(uc), len(cal_int)), np.float32)
    first = np.full(len(uc), len(cal_int), np.int32)
    for j, c in enumerate(uc):
        sp = pd.read_csv(C.DATA_DIR / "stocks" / f"{c}.csv", parse_dates=["date"], usecols=["date", "close"]).set_index("date").close
        sp = sp[sp > 0]
        px = sp.reindex(cal).ffill()
        Rc[j] = px.pct_change().fillna(0.0).values
        ok = np.where(px.notna().values)[0]
        if len(ok):
            first[j] = ok[0] + 1
    cidx = np.searchsorted(uc, codes)
    assert dm[live].max() <= cal_int[-1] and dm[live].min() >= cal_int[0]
    np.savez_compressed(OUT / f"cal_{PART}.npz", dm=dm.astype(np.int32), cidx=cidx, Rc=Rc, first=first, cal=cal_int)
    print("合约", len(codes), "股票", len(uc), "日历", cal_int[0], cal_int[-1], "date_mat 最大差", worst,
          "最后交易日格数", int(z["mk"].sum()), "大行情格数", int(drop.sum()), flush=True)


def budget():
    """额度 = 这一段随机 50 只的账每日对冲一年的成本（同第 308 步：每本账 c0 的平均 × 1e4，再对所有账平均）。只用每日对冲。"""
    A = dict(np.load(OUT / f"arr_{PART}.npz", allow_pickle=True))
    w = A["window"].astype(str)
    wins = sorted(set(w))
    perm = P9._perm(w, wins)
    c0 = A["c0"]
    C0 = np.array([(c0[np.where(w == wv)[0][perm[wv][:, :50]]] * 1e4).mean(1) for wv in wins])
    print("每月合约数", {wv: int((w == wv).sum()) for wv in wins})
    print("额度（50 只每日对冲一年的成本，bp / 份）", round(float(C0.mean()), 3), "按月", np.round(C0.mean(1), 1).tolist())
    pd.DataFrame(dict(part=[PART], budget=[float(C0.mean())])).to_csv(OUT / "budget.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"build": lambda: build(*sys.argv[2:3]), "prep": prep, "budget": budget}[cmd]()
