"""第 53 步：53a（在没有漂移的模拟数据上学到的带 + 速度）放进引擎，在真实数据上评价（2026-11-04，事先定，见 docs/第三阶段_研究日志.md）。
网络只改 48c 的两侧带宽和速度，其余照 48c（含 R 的条件：强收 / 炸板、涨跌停推迟）。跟 R、48c 比。

python -m src.p3 run src.p3_step53 step53 && python -m src.p3_step53 sum
python -m src.p3_spa build_x _s53 src.p3_step53 && python -m src.p3_step53 oos
"""
import sys
from dataclasses import replace

import numpy as np
import pandas as pd

from .p3 import OUTD
from . import p3_dl4 as D4
from . import p3_dl7 as D7
from .p3_dl4 import features  # noqa: F401  （features 供框架调用）
from .p3_step41 import BASE, summ as _summ
from . import p3_step48 as S48
from . import p3_step50 as S50

C48 = S48.name(1000)
N53 = "53a 带 + 速度网络（在没有漂移的模拟数据上训练）"
NAMES = {"53a": N53}
_W = {}


def prep(p, F):
    D4.rec_prep(p, F)
    if "W" not in _W:
        _W["W"] = dict(np.load(OUTD / "dl7_53a.npz"))
    o = D7.o_np(D4.sb_features(p, F), _W["W"])
    p["dl_ms"] = np.exp(np.clip(o[:, 0], -D7.O_BAND, D7.O_BAND))
    p["dl_mb"] = np.exp(np.clip(o[:, 1], -D7.O_BAND, D7.O_BAND))
    a6 = np.clip(p.adj_t.values, 0.05, 0.999)
    p["dl_a"] = 1 / (1 + np.exp(-(np.log(a6 / (1 - a6)) + np.clip(o[:, 2], -D7.O_RATE, D7.O_RATE))))


def specs():
    return [(BASE, "snowball", D4.REC_RULE, D4.rec_prep), (C48, "snowball", S48.rule(1000), D4.rec_prep),
            (N53, "snowball", replace(S48.rule(1000), name="dl7_53a", hwm_col="dl_ms", hwm_col_buy="dl_mb", adj_col="dl_a"), prep)]


def oos():
    S50.NAMES.clear()
    S50.NAMES.update(NAMES)
    S50.oos(tag="_s53")


if __name__ == "__main__":
    {"sum": lambda: (_summ("step53"), _summ("step53", base=C48, out="step53_summary_vs48c")), "oos": oos}[sys.argv[1]]()
