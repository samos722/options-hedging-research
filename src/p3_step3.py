"""第三阶段第 5 步：炸板、VWAP 偏离、解禁前 5 天，叠加到现任规则上（2026-11-02）。做法见 docs/第三阶段_研究日志.md。

python -m src.p3 run src.p3_step3 step3 && python -m src.p3 sum step3
"""
from dataclasses import replace

import numpy as np
import pandas as pd

from . import config as C
from .backtest import Rule
from .data import blended_hv
from .final_rules import RULES
from .p3 import COND_F
from .p3_base import zak
from . import p3_zhaban as ZB
from .p3_flow_screen import _rel

VW = 0.25


def features(code, close, amount, F):
    out = ZB.features(code, close, amount, F)
    idx = close.index
    raw = pd.read_csv(C.DATA_DIR / "stocks_raw" / f"{code}.csv", parse_dates=["date"]).set_index("date").reindex(idx)
    r = np.log(close).diff()
    sd = (blended_hv(close) / np.sqrt(C.DAYS)).shift(1)
    sg = np.sign(r.fillna(0.0).values)
    with np.errstate(invalid="ignore", divide="ignore"):
        vwap = raw.amount.values / raw.volume.values
        vdev = sg * (raw.close.values - vwap) / vwap / sd.values
    ok = (F["lim"].values == 0) & (F["adv"].values >= 1e8) & (sg != 0)
    small = (np.abs(r / sd) <= 2).values
    v = np.nan_to_num(vdev, nan=0.0) > VW
    out["dir_vw_snowball"] = pd.Series(np.where(ok & v, -sg, 0.0), index=idx)
    out["dir_vw_call"] = pd.Series(np.where(ok & v & small, -sg, 0.0), index=idx)
    rel = np.zeros(len(idx))
    rr = _rel()
    if code in rr.index:
        for k in idx.searchsorted(pd.DatetimeIndex(rr[code])):
            if 0 <= k < len(idx):
                rel[max(0, k - 5):k] = -1.0
    out["rel"] = pd.Series(rel, index=idx)
    return out


def _f(F, k):
    return F[k].fillna(0.0).values


def first(*arrs):
    out = np.zeros_like(arrs[0])
    for a in arrs:
        out = np.where(out != 0, out, a)
    return out


def call_zb(p, F):
    p["dir"] = first(p["dir"].values, -_f(F, "touch"))


def call_vw_union(p, F):
    p["dir"] = first(p["dir"].values, _f(F, "dir_vw_call"))


def call_vw_only(p, F):
    p["dir"] = _f(F, "dir_vw_call")


def call_rel(p, F):
    p["dir"] = first(p["dir"].values, _f(F, "rel"))


def call_all(p, F):
    p["dir"] = first(p["dir"].values, -_f(F, "touch"), _f(F, "dir_vw_call"), _f(F, "rel"))


def sb_zb(p, F):
    p["dir"] = first(p["dir"].values, -_f(F, "touch"))


def sb_vw_union(p, F):
    p["dir"] = first(p["dir"].values, _f(F, "dir_vw_snowball"))


def sb_vw_only(p, F):
    p["dir"] = _f(F, "dir_vw_snowball")


def sb_rel(p, F):
    p["dir"] = first(p["dir"].values, _f(F, "rel"))
    p["fz"] = first(p["fz"].values, _f(F, "rel"))


def sb_all(p, F):
    p["dir"] = first(p["dir"].values, -_f(F, "touch"), _f(F, "dir_vw_snowball"), _f(F, "rel"))
    p["fz"] = first(p["fz"].values, _f(F, "rel"))


def specs():
    fc = RULES["call"][2]
    fs = replace(RULES["snowball"][2], freeze_col="fz")
    z = zak(300, risk_limit=0.05, **COND_F)
    return [("现任 + 炸板", "call", fc, call_zb), ("现任 + VWAP 并集", "call", fc, call_vw_union), ("VWAP 替换收盘位置", "call", fc, call_vw_only),
            ("现任 + 解禁前不买", "call", fc, call_rel), ("现任 + 三者", "call", fc, call_all),
            ("Zakamouline γ300 + 强收", "call", z, None), ("Zakamouline γ300 + 强收 + 三者", "call", z, call_all),
            ("现任 + 炸板", "snowball", fs, sb_zb), ("现任 + VWAP 并集", "snowball", fs, sb_vw_union), ("VWAP 替换收盘位置", "snowball", fs, sb_vw_only),
            ("现任 + 解禁前", "snowball", fs, sb_rel), ("现任 + 三者", "snowball", fs, sb_all)]
