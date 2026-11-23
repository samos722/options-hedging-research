"""第 127 步：局部波动下，不交易带、前馈 a = 5 各换 4 个新种子复现（第 126 步的配置不变）；
拆上涨 / 下跌两半；模拟里持仓偏离 delta 的位置（都用第 125 步的代码）。

S122_MODEL=lv python -m src.p3_step127 train KIND SEED
S122_MODEL=lv python -m src.p3_step127 eval
"""
import sys

import pandas as pd

from .p3 import OUTD
from . import p3_step122 as M
from . import p3_step125 as S125

assert M.MODEL == "lv", "第 127 步要 S122_MODEL=lv"
OUT = OUTD / "step127"
A = 5.0
GROUPS = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"), ("711", "其余月份"), ("711", "2016–2017")]


def compare(T):
    """每个网络相对每日局部波动 delta 和 48c 的差（五组按 GROUPS 的顺序），加判定。"""
    r = T[T.set != "模拟"].assign(sample=lambda d: d["sample"].astype(str))
    key = lambda d: d.set_index(["sample", "kind"]).loc[GROUPS]
    B, C8 = key(r[r.rule == M.BASE]), key(r[r.rule.str.startswith("48c")])
    fmt = lambda v: " ".join(f"{x:+.0f}" for x in v)
    rows = []
    for rule in r.rule.unique():
        if rule == M.BASE or rule.startswith("48c"):
            continue
        x = key(r[r.rule == rule])
        dm, dc, dsd = (x["mean"] - B["mean"]).values, (x.cvar5 - B.cvar5).values, (x.sd - B.sd).values
        dm8, dc8 = (x["mean"] - C8["mean"]).values, (x.cvar5 - C8.cvar5).values
        sl, slb, sl8 = x.slope.abs().values, B.slope.abs().values, C8.slope.abs().values
        lo = [tuple(int(v) for v in s.split("/")) for s in x.sd_lower_batches]
        rows.append(dict(rule=rule, tail_vs_daily=fmt(dc), mean_vs_daily=fmt(dm), sd_vs_daily=fmt(dsd), mean_vs_48c=fmt(dm8), tail_vs_48c=fmt(dc8),
                         slope=fmt(x.slope), cost=fmt(x.cost),
                         tail_all_better=bool((dc > 0).all()), mean_and_tail_all_better=bool(((dm > 0) & (dc > 0)).all()),
                         crit2=bool((dm > 0).all() and (dm8 > 0).all() and (dc >= -5).all() and (dc8 >= -5).all() and (sl <= slb).all() and (sl <= sl8).all()),
                         stable=bool((dsd < 0).all() and sum(a for a, _ in lo) >= 0.75 * sum(b for _, b in lo) and (dc >= -5).all() and (dm >= -1).all() and (sl <= slb).all())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        M.OUT123 = OUT
        M.train(sys.argv[2], False, 1000, int(sys.argv[3]), A)
    else:
        models = {k + "（第126步）": v for k, v in M._models(M.OUTD / "step126", "*_ki0_s[01]_a5_e1000.pt").items()}
        models.update(M._models(OUT, "*_e1000.pt"))
        rows = M.eval_sim(models) + M.eval_real(models)
        T = pd.DataFrame(rows)
        T.to_csv(OUT / "step127_summary.csv", index=False, encoding="utf-8-sig")
        K = compare(T)
        K.to_csv(OUT / "step127_compare.csv", index=False, encoding="utf-8-sig")
        S125.updown().to_csv(OUT / "step127_updown.csv", index=False, encoding="utf-8-sig")
        S125.where_dev(models).to_csv(OUT / "step127_where.csv", index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 300)
        pd.set_option("display.max_rows", 500)
        pd.set_option("display.max_colwidth", 60)
        print(T[T.set == "模拟"].round(2).to_string(index=False))
        print(K.to_string(index=False))
