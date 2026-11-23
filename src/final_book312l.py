# -*- coding: utf-8 -*-
"""第 312l 步（研究日志"第 312l 步登记"）：50 只并列的候选补齐成本、行权价、期限检查（只检验）。情景、数组、额度全照第 331 步。
第 334 步候选（G h₀×0.25 + 每 5 天清零分 2 天 + 末日 0.075，final_book330.books(…, 50, "u5", 2)）在这里跑；两条搭配的行权价 / 期限用 final_book312c（S312_ARR）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -W ignore -m src.final_book312l cost <情景> <part>
    同上 -m src.final_book312l strike <K90|K110> <part>
    S219_CALL_T=<0.25|0.5> 同上 -m src.final_book312l tenor <M3|M6> <early|late>
    同上 -m src.final_book312l check
    同上 -m src.final_book312l summary
"""
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import final_core as FC
from . import final_book283d as D283
from . import final_book299 as B9
from . import final_book330 as F330
from .final_book283 import OUT as O283
from .final_wk257 import SCEN
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book312l"
O331 = OUTD / "final_book331"
FEE0 = FC.FEE_MULT
ETA0 = C.IMPACT_CAL["eta"]
PARTS = ("h1617", "early", "late", "h1315")


def _perm(part, w, wins):
    if part == "h1315":
        from . import final_pre289 as P9
        return P9._perm(w, wins)
    from .final_hol253 import _perm as pm
    return pm(part, w, wins)


def arrays(kind, tag, part):
    """同 final_book331 的 cost / strike / tenor 读数组；返回 (A, Z, w, wins, perm)。"""
    if kind == "cost":
        return B9._inputs(part)
    if kind == "strike":
        if part == "h1315":
            d = OUTD / "final_book292" / tag
            A = dict(np.load(d / "arr_h1315.npz", allow_pickle=True)); Z = dict(np.load(d / "cal_h1315.npz"))
        else:
            A = dict(np.load(OUTD / "final_book294" / f"arr_{tag}_{part}.npz", allow_pickle=True)); Z = dict(np.load(O283 / f"cal_{part}.npz"))
    else:
        d = OUTD / "final_book296" / tag
        A = dict(np.load(d / f"arr_{part}.npz", allow_pickle=True)); Z = dict(np.load(d / f"cal_{part}.npz"))
    w = A["window"].astype(str)
    wins = sorted(set(w))
    return A, Z, w, wins, _perm(part, w, wins)


def _scen(scen):
    scen = {k.replace(" ", ""): k for k in SCEN}.get(scen, scen)
    kf, ki = SCEN[scen]
    FC.FEE_MULT = FEE0 * kf
    C.IMPACT_CAL["eta"] = ETA0 * ki
    return scen


def run(kind, tag, part):
    OUT.mkdir(parents=True, exist_ok=True)
    if kind == "cost":
        tag = _scen(tag)
    A, Z, w, wins, perm = arrays(kind, tag, part)
    t0 = time.time()
    V, Vx, Tr = F330.books(A, Z, w, wins, perm, 50, "u5", 2)
    bud = float(np.load(O331 / kind / f"book_{tag}_{part}.npz")["budget"])
    wins331 = [str(x) for x in np.load(O331 / kind / f"book_{tag}_{part}.npz")["wins"]]
    assert wins331 == list(wins), (kind, tag, part)                 # 同第 331 步的起息月
    np.savez_compressed(OUT / f"cand_{kind}_{tag.replace(' ', '')}_{part}.npz", V=V, Vx=Vx, Tr=Tr, wins=np.array(wins), budget=bud)
    print(kind, tag, part, "额度", round(bud, 2), "平均", round(float(V.mean()), 2), "次数", round(float(Tr.mean()), 1), round(time.time() - t0), "s", flush=True)


def check():
    """自查 1：主口径下第 334 步候选跟 final_book330 存档逐本一样（各段前 2 个起息月）。"""
    for part in PARTS:
        A, Z, w, wins, perm = B9._inputs(part)
        V, Vx, Tr = F330.books(A, Z, w, wins[:2], perm, 50, "u5", 2)
        z = np.load(OUTD / "final_book330" / f"book_{part}_50_u5_k2.npz")
        print(part, "第 334 步候选 主口径 vs 存档 最大差", float(np.abs(V - z["V"][:2, :V.shape[1]]).max()), float(np.abs(Tr - z["Tr"][:2, :V.shape[1]]).max()), flush=True)


def _cvar(a):
    a = np.asarray(a, dtype=np.float64).ravel()
    q = np.quantile(a, 0.05)
    return float(a[a <= q].mean())


def summary():
    rows = []
    cases = [("cost", s) for s in SCEN if s != "主口径"] + [("strike", t) for t in ("K90", "K110")] + [("tenor", t) for t in ("M3", "M6")]
    for kind, tag in cases:
        parts = ("early", "late") if kind == "tenor" else PARTS
        for part in parts:
            bud = float(np.load(O331 / kind / f"book_{tag}_{part}.npz")["budget"])
            src = {"第 334 步候选": OUT / f"cand_{kind}_{tag.replace(' ', '')}_{part}.npz",
                   "两条搭配": (OUTD / "final_book312c" / (f"pair_C{tag.replace(' ', '')}_{part}_50_w000.npz" if kind == "cost" else f"pair_A{tag}_{part}_50_w000.npz"))}
            for rule, f in src.items():
                if not f.exists():
                    continue
                z = np.load(f)
                v, vx = z["V"].ravel(), z["Vx"].ravel()
                r = dict(kind=kind, case=tag, part=part, rule=rule, budget=bud, mean=v.mean(), cvar=_cvar(v), mean_x=vx.mean(), cvar_x=_cvar(vx), tr=float(z["Tr"].mean()))
                r["ok"] = bool(r["mean"] >= 0 and r["cvar"] >= -bud)
                r["ok_x"] = bool(r["mean_x"] >= 0 and r["cvar_x"] >= -bud)
                r["ok_all"] = r["ok"] and (r["ok_x"] or part in ("h1617", "h1315"))
                rows.append(r)
    # 第 329 步（简化版 PDF 那个会话）50 只每 5 / 7 天 + 末日 0.05 在同样情景下的结果，并进来对照
    Q = pd.read_csv(OUTD / "final_book329" / "summary329.csv")
    Q = Q[(Q.nb == 50) & (Q.kind != "base")]
    norm = {k.replace(" ", ""): k for k in SCEN}
    for _, q in Q.iterrows():
        rows.append(dict(kind=q.kind, case=norm.get(q.case, q.case), part=q.part, rule=q.rule, budget=q.budget, mean=q["mean"], cvar=q.cvar05, mean_x=q.mean_x, cvar_x=q.cvar05_x, tr=q.tr,
                         ok=bool(q.ok), ok_x=bool(q.okx), ok_all=bool(q.ok) and (bool(q.okx) or q.part in ("h1617", "h1315"))))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(S.round(1).to_string(index=False))
    # 一张"哪段不过"的表：行 = 情景，列 = 规则，格子 = 不过的段（2013–2015 去掉股灾另报，用 * 标）
    lab = {"h1617": "16–17", "early": "18–20", "late": "21+", "h1315": "13–15"}
    T = {}
    for (kind, case, rule), g in S.groupby(["kind", "case", "rule"], sort=False):
        bad = [lab[r.part] for r in g.itertuples() if not r.ok_all]
        star = [lab[r.part] + "*" for r in g.itertuples() if r.part == "h1315" and r.ok and not r.ok_x]
        T.setdefault((kind, case), {})[rule] = ("不过：" + "、".join(bad + star)) if (bad or star) else "过"
    print(pd.DataFrame(T).T.to_string())
    pd.DataFrame(T).T.to_csv(OUT / "pass_table.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        check()
    elif cmd == "summary":
        summary()
    else:
        run(cmd, " ".join(sys.argv[2:-1]) if cmd == "cost" else sys.argv[2], sys.argv[-1])
