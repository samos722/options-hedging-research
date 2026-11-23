"""其他雪球条款的定价表（op 库 BS 有限差分，与基准表同一方法），写到新文件名，不改动已有的表：
  ki80：敲入 80% / 敲出 100%；ko103：敲入 75% / 敲出 103%。
然后在这些条款上重跑卖出雪球的最终规则、第一版、每日对冲（711 只，只有手续费）。

python -m src.variant_tables build      # 每个条款约 8 分钟
python -m src.variant_tables            # 回测
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from . import config as C
from . import pricing as PR
from .backtest import run_rule, option_path, windows
from .data import blended_hv
from . import stock_pipeline as P
from . import grid711 as G

OUT = G.OUT
VARIANTS = {"ki80": dict(ki=0.80, ko=1.00), "ko103": dict(ki=0.75, ko=1.03)}


def _set_terms(ki, ko):
    C.SB_KI, C.SB_KO = ki, ko


def build(tag, processes=12):
    v = VARIANTS[tag]
    _set_terms(v["ki"], v["ko"])
    vols, days, xs = np.array(C.VOL_GRID), np.arange(int(C.SB_T * C.DAYS)), PR.s_axis()
    keys = [f"{t}_{k}" for t in ("pre", "post") for k in ("value", "delta", "gamma", "vega")]
    for coupon in (0.0, C.SB_C_REF):
        arr = {k: np.zeros((len(vols), len(days), len(xs))) for k in keys}
        tasks = [(vv, int(d), coupon) for vv in vols for d in days]
        vi = {vv: i for i, vv in enumerate(vols)}
        with Pool(processes, initializer=_set_terms, initargs=(v["ki"], v["ko"])) as pool:
            for vv, d, out in pool.imap_unordered(PR._snowball_slice, tasks, chunksize=4):
                for k in keys:
                    arr[k][vi[vv], d] = out[k]
        path = C.TABLE_DIR / f"snowball_bs_{tag}_c{int(round(coupon * 100))}.npz"
        np.savez_compressed(path, vols=vols, days=days, xs=xs, coupon=coupon, **{k: a.astype(np.float32) for k, a in arr.items()})
        print("saved", path, flush=True)


class VariantTable(PR.SnowballTable):
    def __init__(self, tag):
        self.t0 = PR.GreekTable.load(f"snowball_bs_{tag}_c0")
        self.t1 = PR.GreekTable.load(f"snowball_bs_{tag}_c{int(round(C.SB_C_REF * 100))}")
        self.c_ref = self.t1.coupon
        self.vols, self.xs = self.t0.vols, self.t0.xs


def _init(tag):
    P._init()
    v = VARIANTS[tag]
    _set_terms(v["ki"], v["ko"])
    P._G["tables"]["snowball"] = VariantTable(tag)
    P._G["tag"] = tag


def process(code):
    from .final_rules import RULES, strong_dir
    close, amount = P._load(code)
    vol = blended_hv(close)
    d = strong_dir(code, close, amount)["snowball"]
    out = []
    for w, widx in windows(close.index).items():
        if w not in G.YEARS:
            continue
        widx = widx[vol.reindex(widx).notna().values]
        p = option_path("snowball", -1, close.loc[widx], vol.loc[widx], P._G["tables"])
        p["dir"] = d.reindex(widx).values
        for rule in RULES["snowball"]:
            out.append((P._G["tag"], code, w, rule.name, run_rule(p, rule, C.COST_BASE).pnl.sum(), int((p.event == "KI").any())))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    if "build" in sys.argv:
        for tag in VARIANTS:
            build(tag)
        sys.exit()
    codes = pd.read_csv(OUT / "codes.csv", dtype={"code": str}).code.tolist()
    rows = []
    for tag in VARIANTS:
        with Pool(12, initializer=_init, initargs=(tag,)) as pool:
            for r in pool.imap_unordered(process, codes, chunksize=4):
                rows += r
    d = pd.DataFrame(rows, columns=["terms", "code", "window", "rule", "pnl", "ki"])
    key = ["terms", "code", "window"]
    d = d.join(d[d.rule == "daily"].set_index(key).pnl, on=key, rsuffix="_d")
    d["vs_daily"] = (d.pnl - d.pnl_d) * 1e4
    out = []
    for (tag, rule), h in d[d.rule != "daily"].groupby(["terms", "rule"]):
        y = h.groupby("window").vs_daily.mean().reindex(G.YEARS)
        dd = d[(d.terms == tag) & (d.rule == "daily")]
        tails = [G.cvar5(h[h.window == w].pnl * 1e4) - G.cvar5(dd[dd.window == w].pnl * 1e4) for w in G.YEARS]
        out.append(dict(terms=tag, rule=rule, dpnl=h.vs_daily.mean(), years_pos=int((y > 0).sum()), worst_year=y.min(),
                        tail_worst=min(tails), ki_share=h.ki.mean()))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "variant_terms.csv", index=False)
    print(o.round(2).to_string(index=False))
