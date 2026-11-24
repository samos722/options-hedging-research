"""第 47 步在引擎里评价（2026-11-03，事先定，见 docs/第三阶段_研究日志.md）。
call：现任、39b、47c_a–d（不交易带 + 宏观 / 行业 / 新闻）；雪球：R、41b、47s_a–d（拆单比例 + 同样的新特征）。

python -m src.p3_dl5 train
python -m src.p3 run src.p3_step47 step47 && python -m src.p3_step47 sum
python -m src.p3_spa build_x _s47 src.p3_step47 && python -m src.p3_step47 oos
"""
import sys
from dataclasses import replace

import numpy as np

from .p3 import OUTD, INCUMBENT
from . import p3_dl4 as D4
from . import p3_dl5 as D5
from . import p3_mi as MI
from .p3_dl2 import dl2_features
from .p3_step35 import ab_fold
from . import p3_step39 as S39
from . import p3_step41 as S41

_W = {}
NAMES = {"a": "宏观市场", "b": "行业", "c": "新闻", "d": "宏观 + 行业 + 新闻"}
CALL = {f"47c_{k}": f"47c 不交易带 + {v}" for k, v in NAMES.items()}
SB = {f"47s_{k}": f"47s 拆单比例 + {v}" for k, v in NAMES.items()}
N39B, N41B = S39.NAMES["39b"], S41.NAMES["41b"]


def features(code, close, amount, F):
    out = D4.features(code, close, amount, F)
    F2 = dict(F, **out)
    out.update(MI.features(code, close, amount, F2))
    return out


def _w(v):
    if v not in _W:
        _W[v] = dict(np.load(OUTD / f"dl5_{v}.npz"))
    return _W[v]


def mk_call(v):
    def prep(p, F):
        l, u = D5.band_np(dl2_features(p, F), MI.extra_np(p, F), p.S.values, ab_fold(p), _w(v))
        p["dl_c"] = 0.5 * (u - l)
        p["dl_h"] = 0.5 * (u + l)
    return prep


def mk_sb(v):
    def prep(p, F):
        D4.rec_prep(p, F)
        p["dl_a"] = D5.rate_np(D4.sb_features(p, F), MI.extra_np(p, F), p.adj_t.values, ab_fold(p), _w(v))
    return prep


def specs():
    band = [s for s in S39.specs() if s[0] == N39B][0]
    out = [band]
    out += [(nm, "call", replace(band[2], name=f"dl_{v}"), mk_call(v)) for v, nm in CALL.items()]
    out += [(S41.BASE, "snowball", D4.REC_RULE, D4.rec_prep), (N41B, "snowball", replace(D4.REC_RULE, name="dl_41b", adj_col="dl_a"), S41.mk("41b"))]
    out += [(nm, "snowball", replace(D4.REC_RULE, name=f"dl_{v}", adj_col="dl_a"), mk_sb(v)) for v, nm in SB.items()]
    return out


def summ():
    S39.summ("step47", out="step47_summary_call")
    S39.summ("step47", base_rule=N39B, out="step47_summary_call_vs39b")
    S41.summ("step47", out="step47_summary_sb")
    S41.summ("step47", base=N41B, out="step47_summary_sb_vs41b")


def oos(tag="_s47"):
    import pandas as pd
    import statsmodels.api as sm
    from .call_spa import spa_stepm
    from .p3_step37 import FAC
    f = pd.read_parquet(OUTD / "factors_daily.parquet")
    rows, att = [], []
    for st, base, cols in (("call", INCUMBENT["call"], [N39B] + list(CALL.values())), ("snowball", S41.BASE, [N41B] + list(SB.values()))):
        d = pd.read_parquet(OUTD / f"spa_daily_{st}{tag}.parquet").loc["2021-01-01":]
        X = d[cols].values - d[[base]].values
        for mb in (5, 20, 60):
            r = spa_stepm(X, mean_block=mb)
            for j, c in enumerate(cols):
                rows.append(dict(structure=st, rule=c, mean_block=mb, ann=r["dbar"][j] * 245, t=r["tstat"][j], stepm=bool(r["rejected"][j]), spa_p=r["p_c"]))
        y = pd.DataFrame(X, index=d.index, columns=cols)
        for c in cols:
            z = pd.concat([y[c].rename("y"), f[FAC] * 100], axis=1, join="inner")
            res = sm.OLS(z.y, sm.add_constant(z[FAC])).fit(cov_type="HAC", cov_kwds={"maxlags": 20})
            row = dict(structure=st, rule=c, raw=z.y.mean() * 245, alpha=res.params["const"] * 245, alpha_t=res.tvalues["const"], beta_mkt=res.params["大盘"])
            for k in FAC:
                row["c_" + k] = res.params[k] * z[k].mean() * 245
            att.append(row)
        print(st, "逐年"); print(y.groupby(y.index.year).sum().T.round(1).to_string())
    t, a = pd.DataFrame(rows), pd.DataFrame(att)
    t.to_csv(OUTD / f"spa_oos{tag}.csv", index=False, encoding="utf-8-sig")
    a.to_csv(OUTD / f"factor_attr{tag}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(t.pivot_table(index=["structure", "rule"], columns="mean_block", values="t").round(2).to_string())
    print(t[t.mean_block == 5][["structure", "rule", "ann", "stepm", "spa_p"]].round(3).to_string(index=False))
    print(a.round(2).to_string(index=False))


if __name__ == "__main__":
    {"sum": summ, "oos": oos}[sys.argv[1]]()
