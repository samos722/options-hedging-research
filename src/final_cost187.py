"""第 187 步（研究日志"第 187 步登记"，11-14 21:53）：雪球每 30 分钟版报告里 12 个方法补上手续费、冲击的拆分。不重训，只重评同一批合约。

- 只在收盘、当初用 final_core.pnl 评的 8 个（HedgeNet-1/2/3 + WW 带、_v5 集成、_ft 种子 0/1、_v7 集成、_v8r 集成）：
  final_core.pnl 跑两遍，主口径一遍、冲击系数 Y 临时设成 0 一遍（涨跌停、7 天规则照旧）。成交决定不看成本，两遍路径一样：
  第二遍的成本 = 手续费，两遍之差 = 冲击。
- 第 183、185 步用 final_nn179.pnl 评的 4 个（_v6、_v11 集成，收盘 / 每 30 分钟）：final_nn179.pnl（不加价差）直接返回 c_fee、c_imp。
- 检查：重评的逐份损益 = 报告用的存档（< 0.01bp）；Y = 0 那遍成交天数、损益 + 成本逐份相同；手续费 + 冲击 = 总成本。

    S122_MODEL=lv S122_CAP=1 python -m src.final_cost187 run      → p3/final_cost187/costs_split.csv、check.csv
"""
import os
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_core as FC
from .p3 import OUTD

OUT = OUTD / "final_cost187"
SETS = ("sb_final_real", "sb_final_fresh")
FIN = OUTD.parent / "final"
I176 = OUTD / "final_intraday176"
P6 = OUTD / "final_v6i183"
P185 = OUTD / "final_nn179"
BP = 1e4

# 报告里的方法 id（final_report30.MD 的 mid）→ (来源, 存档里的键)
CORE = {"HedgeNet-1 + WW 带｜收盘": ("hedgenet", "B HedgeNet-1 + WW 带", "HedgeNet-1"),
        "HedgeNet-2 + WW 带｜收盘": ("hedgenet", "B HedgeNet-2 + WW 带", "HedgeNet-2"),
        "HedgeNet-3 + WW 带｜收盘": ("hedgenet", "B HedgeNet-3 + WW 带", "HedgeNet-3"),
        "不交易带 _v5 集成｜收盘": ("net", "ntb_cao_ens5_v5", "v5"),
        "不交易带 _ft 种子 0｜收盘": ("net", "ntb_cao_s0_ft", ("ft", 0)),
        "不交易带 _ft 种子 1｜收盘": ("net", "ntb_cao_s1_ft", ("ft", 1)),
        "不交易带 _v7 集成｜收盘": ("net_ts", "不交易带 _v7 集成", "v7"),
        "不交易带 _v8r 集成｜收盘": ("net_ts", "不交易带 _v8r 集成", "v8r")}
NN30 = {"不交易带 _v6 集成｜收盘": ("v6", "ntb_cao_ens5_v6｜收盘", False), "不交易带 _v6 集成｜每 30 分钟": ("v6", "ntb_cao_ens5_v6｜盘中", True),
        "不交易带 _v11 集成｜收盘": ("v11", "_v11 集成｜收盘", False), "不交易带 _v11 集成｜每 30 分钟": ("v11", "_v11 集成｜盘中", True)}


def _members(spec):
    """网络成员：同 final_nnreport._models（每个种子按验证损失选的检查点）；v11 同 final_nn179._members。"""
    from . import final_nnreport as NR
    from .final_eval import Ensemble
    if spec == "v11":
        from . import final_nn179 as NN
        _, mods = NN._members("v11")
        return Ensemble(mods)
    if isinstance(spec, tuple):
        ntb, _ = NR._models(NR.FAMD[spec[0]])
        return ntb[spec[1]]
    ntb, _ = NR._models(NR.FAMD[spec])
    return Ensemble(ntb)


def _core_twice(B, kind, mdl=None):
    """final_core.pnl 主口径一遍、Y = 0 一遍（涨跌停照旧）。返回 p、c、手续费、冲击、成交天数，和两遍路径一样的检查量。"""
    if hasattr(mdl, "eval"):
        mdl.eval()
    a = FC.pnl(B, kind, mdl, main=True)
    eta0 = C.IMPACT_CAL["eta"]
    try:
        C.IMPACT_CAL["eta"] = 0.0
        b = FC.pnl(B, kind, mdl, main=True)
    finally:
        C.IMPACT_CAL["eta"] = eta0
    p, c, pf, cf = (x.numpy().astype(np.float64) for x in (a["p"], a["c"], b["p"], b["c"]))
    return dict(p=p, c=c, c_fee=cf, c_imp=c - cf, ntr=a["ntr"].numpy().astype(np.float64),
                same_ntr=float(np.abs(a["ntr"].numpy() - b["ntr"].numpy()).max()), same_gross=float(np.abs((p + c) - (pf + cf)).max()))


@torch.no_grad()
def run():
    from . import final_b as FB
    from . import final_nn179 as NN
    from . import final_nnreport as NR
    from .final_four179 import _group
    torch.set_num_threads(int(os.environ.get("T187", "4")))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, chk = [], []
    for name in SETS:
        t0 = time.time()
        n = name.replace("sb_final_", "")
        idx = np.load(I176 / f"intra_{name}.npz")["idx"]
        B, meta = FC.load(name, idx)
        grp = _group(meta)
        fin = np.load(FIN / "pnl" / f"{name}.npz")
        mt = np.load(FIN / "mt152b" / "pnl" / f"{name}.npz")
        with np.load(FB.OUT / f"targets_{n}.npz") as z:
            tg = {m: z[m][idx] for m in ("HedgeNet-1", "HedgeNet-2", "HedgeNet-3")}
        with np.load(NR.T173 / f"ts20_targets_{n}.npz") as z:
            dts, hts, vts = z["delta"][idx], z["hs"][idx], z["vol"][idx]
        F = B["F"].clone()
        F[..., 2] = torch.from_numpy(vts)
        Bts = dict(B, delta=torch.from_numpy(dts), hs=torch.from_numpy(hts), F=F)          # 同 final_nnreport._sets（第 173 步的期限结构中心、半宽、vol）
        # 自查：每日 delta 跟存档一样（合约顺序对齐）
        o = FC.pnl(B, "daily", main=True)
        chk.append(dict(set=name, check="每日 delta = final/pnl 存档（bp）", value=float(np.abs(o["p"].numpy() - fin["每日 delta"][idx]).max()) * BP))
        out = {}
        for mid, (src, key, spec) in CORE.items():
            if src == "hedgenet":
                Bh = dict(B, delta=torch.from_numpy(np.clip(tg[spec], -C.DELTA_CAP, C.DELTA_CAP).astype(np.float32)))
                r = _core_twice(Bh, "ww")
                ref = fin[key][idx]
            elif src == "net":
                r = _core_twice(B, "net", _members(spec))
                ref = fin[key][idx]
            else:
                r = _core_twice(Bts, "net", _members(spec))
                ref = mt[key][idx]
            chk += [dict(set=name, check=f"{mid}：重评损益 = 存档（bp）", value=float(np.abs(r["p"] - ref).max()) * BP),
                    dict(set=name, check=f"{mid}：Y = 0 那遍成交天数差", value=r["same_ntr"]),
                    dict(set=name, check=f"{mid}：Y = 0 那遍损益 + 成本差（bp）", value=r["same_gross"] * BP)]
            out[mid] = r
            print(name, mid, f"{time.time() - t0:.0f}s", flush=True)
        # 第 183、185 步：final_nn179.pnl（盘中检查点的数据另读）
        B2, meta2, I2 = NN.load_real(name)
        assert (meta2.code.astype(str).values == meta.code.astype(str).values).all() and (meta2.window.astype(str).values == meta.window.astype(str).values).all()
        z6 = np.load(P6 / f"pnl_real_v6_ns_{name}.npz")
        z185 = np.load(P185 / f"pnl_real_v2_v10_v11_ns_{name}.npz")
        ens = {"v6": _members("v6"), "v11": _members("v11")}
        for mid, (fam, key, intra) in NN30.items():
            o = NN.pnl_chunks(B2, I2, "net", ens[fam], spread=False, intra=intra)
            r = {k: o[k].numpy().astype(np.float64) for k in ("p", "c", "c_fee", "c_imp", "ntr")}
            ref = (z6 if fam == "v6" else z185)[key]
            chk += [dict(set=name, check=f"{mid}：重评损益 = 存档（bp）", value=float(np.abs(r["p"] - ref).max()) * BP),
                    dict(set=name, check=f"{mid}：手续费 + 冲击 − 总成本（bp）", value=float(np.abs(r["c_fee"] + r["c_imp"] - r["c"]).max()) * BP)]
            out[mid] = r
            print(name, mid, f"{time.time() - t0:.0f}s", flush=True)
        for mid, r in out.items():
            for g in np.unique(grp):
                s = grp == g
                rows.append(dict(mid=mid, group=g, set=name, n=int(s.sum()), cost=r["c"][s].mean() * BP, fee=r["c_fee"][s].mean() * BP,
                                 imp=r["c_imp"][s].mean() * BP, trade_days=r["ntr"][s].mean()))
        del B, Bts, B2, I2
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "costs_split.csv", index=False, encoding="utf-8-sig")
    K = pd.DataFrame(chk)
    K.to_csv(OUT / "check.csv", index=False, encoding="utf-8-sig")
    print(K.to_string())
    bad = K[(K.check.str.contains("存档") & (K.value > 0.01)) | (K.check.str.contains("成交天数差") & (K.value > 0)) |
            (K.check.str.contains("损益 \\+ 成本差") & (K.value > 0.01)) | (K.check.str.contains("总成本") & (K.value > 0.01))]
    print("不过的检查：", len(bad))
    if len(bad):
        print(bad.to_string())


if __name__ == "__main__":
    import sys
    {"run": run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
