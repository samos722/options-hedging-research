"""第 106 步：call 局部波动 delta 换行权价（K = 0.9 / 1.1，一年期；见 docs/第三阶段_研究日志.md）。

python -m src.p3_step106 build K [进程数]   # K = 90 / 110 → data/tables/call_lvK{K}.npz
python -m src.p3_step106 run K [进程数]
python -m src.p3_step106 sum K
"""
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import pricing as PR
from . import p3_lv as L
from . import p3_step74 as S74
from . import p3_step91 as S91
from . import report_call as RC
from . import report_snowball as RS
from .backtest import Rule
from .p3 import OUTD, COND_F
from .p3_base import zak


def _setk(k):
    C.CALL_K = k
    PR.bs_call_greeks.__defaults__ = (k, C.R, C.Q)


def _slice(args):
    v, k = args
    _setk(k)
    return (v,) + L.call_slice(v)[1:]


def build(K, procs=6):
    k = K / 100
    vols = np.array(C.VOL_GRID)
    with Pool(procs) as pool:
        res = {v: (a, b) for v, a, b in pool.map(_slice, [(v, k) for v in vols])}
    path = C.TABLE_DIR / f"call_lvK{K}.npz"
    np.savez_compressed(path, vols=vols, days=np.arange(int(C.CALL_T * C.DAYS)), xs=L.XS,
                        value=np.stack([res[v][0] for v in vols]), delta=np.stack([res[v][1] for v in vols]))
    print("saved", path, flush=True)


def _mode(K):
    m = f"106_{K}"
    S91.MODES[m] = dict(tables={S91.BS: None, S91.LV: f"call_lvK{K}"},
                        rules=[("每日对冲", "基准", Rule("daily")),
                               ("B 去掉信号 + 最多 7 天", "Zakamouline 带", replace(zak(1000, risk_limit=RC.CAP, **COND_F), name="zak_m7", max_days=7))],
                        tag=f"step106_K{K}", main_only=True)
    return m


def _init(K):
    _setk(K / 100)
    S91._init(_mode(K))


def run(K, procs=6):
    m = _mode(K)
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + [(c, "另外249", "1 月起息") for c in RS.holdout_codes()]
    rows = []
    with Pool(procs, initializer=_init, initargs=(K,)) as pool:
        for i, r in enumerate(pool.imap_unordered(S91.process, jobs, chunksize=2)):
            rows += r
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d.to_parquet(OUTD / f"{S91.MODES[m]['tag']}_contracts.parquet")
    print("contracts", len(d))


if __name__ == "__main__":
    cmd, K = sys.argv[1], int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    {"build": lambda: build(K, n), "run": lambda: run(K, n), "sum": lambda: S74.summ(f"step106_K{K}")}[cmd]()
