"""第 116 步：局部波动定价、估值的雪球，用局部波动 delta 还是 BS delta 对冲（见 docs/第三阶段_研究日志.md）。

python -m src.p3_step116 run [进程数]
python -m src.p3_step116 sum
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import p3_lv as L
from . import p3_step74 as S74
from . import p3_step107 as S107
from . import report_snowball as RS
from . import stock_pipeline as P
from .p3 import OUTD

LVD, BSD = "局部波动 delta（局部波动定价）", "BS delta（局部波动定价）"
_T = {}


def _init():
    from . import p3
    p3._initw()
    _T["bs"] = P._G["tables"]["snowball"]
    P._G["tables"]["snowball"] = L.LVTable()
    S107._init_done = True


def _bs_targets(p, e):
    q = p.q_target.values.copy()
    x, d, ki, vol, cp, s0 = (p[c].values for c in ("x", "d", "ki", "vol", "coupon", "s0"))
    for t in range(min(e, len(p))):
        tag = "post" if ki[t] else "pre"
        q[t] = float(np.clip(_T["bs"].lookup(f"{tag}_delta", vol[t], int(min(d[t], 251)), x[t], cp[t]), -C.DELTA_CAP, C.DELTA_CAP)) / s0[t]
    return q


def process(args):
    S107.TAG = "step116"
    S107.TARGETS = [LVD, BSD]
    S107._TG_FN = lambda p, e, q_tab: {LVD: q_tab, BSD: _bs_targets(p, e)}
    return S107.process(args)


def run(procs=10):
    main = pd.read_csv(C.OUT_DIR / "stocks" / "grid711" / "codes.csv", dtype={"code": str}).code.tolist()
    jobs = [(c, "711", "1 月起息") for c in main] + [(c, "711", "7 月起息") for c in main] + \
           [(c, "另外249", "1 月起息") for c in RS.holdout_codes()] + [(c, "711", "新样本") for c in main]
    rows = []
    with Pool(procs, initializer=_init) as pool:
        for r in pool.imap_unordered(process, jobs, chunksize=2):
            rows += r
    d = pd.DataFrame(rows)
    for c in ("pnl", "cost", "fee", "impact", "err", "nd_mean", "nd_abs"):
        d[c] = d[c] * 1e4
    d["target"] = d.target.replace({BSD: "BS"})          # 让 S74.summ 以 BS delta 为基准
    d.to_parquet(OUTD / "step116_contracts.parquet")
    print("contracts", len(d))


if __name__ == "__main__":
    {"run": lambda: run(int(sys.argv[2]) if len(sys.argv) > 2 else 10), "sum": lambda: S74.summ("step116")}[sys.argv[1]]()
