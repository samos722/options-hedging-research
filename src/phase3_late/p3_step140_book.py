"""第 140 步（次要，整本账）：第 139 步的 8 个网络（方差 / QuadraticCVaR × 前馈 / 不交易带 × 2 个种子，训练时截断），按第 128 步的口径算整本账。

S122_MODEL=lv S122_CAP=1 python -m src.p3_step140_book
"""
import numpy as np
import pandas as pd
import torch

from .p3 import OUTD
from . import p3_step122 as M
from . import p3_step128 as B
from . import p3_step133 as S133

assert M.MODEL == "lv" and M.CAP_NET, "第 140 步要 S122_MODEL=lv S122_CAP=1"
OUT = OUTD / "step140"
GROUPS = B.GROUPS
NETS = {"ffn": "前馈", "ntb": "不交易带"}
LOSS = {"var": "方差", "qcvar": "QuadraticCVaR"}


def label(rule):
    r = rule.split("（")[0]
    if r[:3] in NETS:
        p = r.split("_")
        return f"{NETS[p[0]]} {LOSS[p[3]]}"
    return rule


def summarize(T):
    T = T.assign(net=T.rule.map(label))
    cols = ["day_sd", "worst_day", "worst1pct", "maxdd_mean", "maxdd_worst", "total"]
    A = T.groupby(["net", "sample", "kind"])[cols].mean()          # 两个种子平均
    rows = []
    nets = [f"{n} {l}" for n in NETS.values() for l in LOSS.values()] + [r for r in T.net.unique() if r.startswith("48c")]
    for net in nets:
        d = A.loc[net].loc[GROUPS] - A.loc[M.BASE].loc[GROUPS]
        rows.append(dict(net=net, **{c: " ".join(f"{v:+.2f}" for v in d[c]) for c in cols}))
    base = A.loc[M.BASE].loc[GROUPS]
    rows.append(dict(net=M.BASE + "（水平）", **{c: " ".join(f"{v:.2f}" for v in base[c]) for c in cols}))
    sdl = T[T.rule.str[:3].isin(list(NETS))].assign(net=lambda d: d.rule.map(label)).groupby(["net", "sample", "kind"]).sd_lower_vs_daily.agg(" ".join)
    return pd.DataFrame(rows), sdl.reset_index()


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    S133.OUT = OUTD / "step139"
    models = S133.load()
    print("网络：", list(models), flush=True)
    M.eval_real(models)
    T = B.book_rows()
    T.to_csv(OUT / "step140_book.csv", index=False, encoding="utf-8-sig")
    S, L = summarize(T)
    S.to_csv(OUT / "step140_book_summary.csv", index=False, encoding="utf-8-sig")
    L.to_csv(OUT / "step140_book_sd_lower.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 500)
    pd.set_option("display.max_colwidth", 80)
    print(S.to_string(index=False))
    print(L.to_string(index=False))
