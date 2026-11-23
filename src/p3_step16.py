"""第三阶段第 16 步：call 之前因尾部或显著性没过的"不追"条件，只用在当月两融标的上（2026-11-02，事先定，见 docs/第三阶段_研究日志.md）。
16a：+ 近期涨跌停（前 5 天有收盘涨跌停、今天没有，成交额 ≥1 亿、|涨跌| ≤2σ）；
16b：+ 行业涨跌停潮（同行业 ≥10% 同向涨跌停、本股没有）+ 系统性涨跌停（全市场 ≥10% 同向涨跌停、本股没有）；
16c：两者。都加在 call 推荐规则上，只在当月融资标的上用。涨跌停按改正过 ST 的 limits（全部 960 只），行业按 stock_info（同宏观条件研究）。

python -m src.p3_step16 build
python -m src.p3 run src.p3_step16 step16 && python -m src.p3 sumrec step16
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import grid711 as G
from . import limits
from . import stock_pipeline as P
from .band_econ import _init
from .clv_holdout import holdout_codes
from .p3 import COND_F
from .p3_base import zak
from .p3_step3 import first
from . import p3_step12 as S12

OUTD = G.OUT / "p3"
_W = None


def _lim(code):
    L = limits.limit_prices(code)
    if L is None:
        return None
    return L.lim.rename(code)


def build():
    main = pd.read_csv(G.OUT / "codes.csv", dtype={"code": str}).code.tolist()
    codes = main + [c for c in holdout_codes() if c not in set(main)]
    with Pool(12, initializer=_init) as pool:
        Lm = pd.concat([x for x in pool.map(_lim, codes, chunksize=16) if x is not None], axis=1)
    Lm = Lm[Lm.index >= "2015-06-01"]
    rets = {}
    for c in Lm.columns:
        close, _ = P._load(c)
        rets[c] = np.sign(np.log(close).diff()).reindex(Lm.index)
    R = pd.DataFrame(rets)
    alive = R.notna()
    n = alive.sum(1)
    up = ((Lm > 0) & alive).sum(1) / n
    dn = ((Lm < 0) & alive).sum(1) / n
    info = pd.read_csv(P.INFO_FILE, dtype={"code": str}, encoding="utf-8-sig").set_index("code").industry
    rows = []
    for ind, cols in pd.Series(Lm.columns, index=Lm.columns).groupby(info.reindex(Lm.columns).values):
        cols = list(cols)
        a = alive[cols]
        u = ((Lm[cols] > 0) & a).astype(float)
        d = ((Lm[cols] < 0) & a).astype(float)
        nn = a.sum(1).values[:, None] - a.values
        su = (u.sum(1).values[:, None] - u.values) / np.where(nn >= 3, nn, np.nan)
        sd = (d.sum(1).values[:, None] - d.values) / np.where(nn >= 3, nn, np.nan)
        for j, c in enumerate(cols):
            rows.append(pd.DataFrame(dict(date=Lm.index, code=c, ind_up=su[:, j], ind_dn=sd[:, j])))
    W = pd.concat(rows, ignore_index=True)
    W = W.merge(pd.DataFrame(dict(date=Lm.index, mkt_up=up.values, mkt_dn=dn.values)), on="date")
    W.to_parquet(OUTD / "limit_waves.parquet")
    print(W.shape, "系统性涨停日", int((up >= 0.1).sum()), "系统性跌停日", int((dn >= 0.1).sum()))


def _waves(code):
    global _W
    if _W is None:
        w = pd.read_parquet(OUTD / "limit_waves.parquet")
        _W = {c: g.set_index("date") for c, g in w.groupby("code")}
    return _W.get(code)


def features(code, close, amount, F):
    out = S12.features(code, close, amount, F)
    idx = close.index
    L = S12._lists()
    months = {(k.year, k.month): k for k in L}
    elig = np.array([code in L[months[(t.year, t.month)]] if (t.year, t.month) in months else False for t in idx])
    out["rl_g2_elig"] = pd.Series(np.where(elig, out["rl_g2"].fillna(0.0).values, 0.0), index=idx)
    w = _waves(code).reindex(idx)
    sg, lim = F["sg"].values, F["lim"].values
    same_mkt = np.where(sg > 0, w.mkt_up.values, w.mkt_dn.values)
    same_ind = np.where(sg > 0, w.ind_up.values, w.ind_dn.values)
    wave = (lim == 0) & (sg != 0) & ((np.nan_to_num(same_ind) >= 0.10) | (np.nan_to_num(same_mkt) >= 0.10))
    out["wave_elig"] = pd.Series(np.where(elig & wave, -sg, 0.0), index=idx)
    return out


def mk(*cols):
    def prep(p, F):
        p["dir"] = first(p["dir"].values, F["dir_vw_call"].fillna(0.0).values, F["zb_g1_elig"].fillna(0.0).values,
                         *[F[c].fillna(0.0).values for c in cols])
    return prep


def specs():
    z = zak(1000, risk_limit=0.05, **COND_F)
    return [("Zakamouline γ1000 + 强收 + VWAP 并集 + 炸板（仅两融标的）", "call", z, mk()),
            ("推荐 call + 近期涨跌停（仅两融标的）", "call", z, mk("rl_g2_elig")),
            ("推荐 call + 行业涨跌停潮 + 系统性涨跌停（仅两融标的）", "call", z, mk("wave_elig")),
            ("推荐 call + 近期涨跌停 + 涨跌停潮（仅两融标的）", "call", z, mk("rl_g2_elig", "wave_elig"))]


if __name__ == "__main__":
    {"build": build}[sys.argv[1]]()
