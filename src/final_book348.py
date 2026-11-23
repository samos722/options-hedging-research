# -*- coding: utf-8 -*-
"""第 348 步（研究日志"第 348 步登记"）：按规模（起息前 20 天平均成交额）、按波动（起息时日波动）在每个起息月里取最低 / 最高三分之一，各组随机 100 只的账，六条候选规则，四段。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book348 run <part> <group> <rule>
    同上 -m src.final_book348 summary
group：small / large / lowvol / highvol；rule：final / E20 / G025 / band / N5 / N7
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from . import final_book283d as D283
from . import final_book299 as B9
from . import final_book311 as F311
from . import final_book315 as F315
from . import final_book317 as F317
from . import final_book330 as F330
from .final_book283 import OUT as O283
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book348"
PARTS = ("h1617", "early", "late", "h1315")
GROUPS = {"small": ("adv", 0), "large": ("adv", 2), "lowvol": ("sd", 0), "highvol": ("sd", 2)}
GID = {"small": 1, "large": 2, "lowvol": 3, "highvol": 4}
RULES = ("final", "E20", "G025", "band", "N5", "N7")
NB, NBK = 100, 200


def books_idx(A, w, wins, group):
    feat, third = GROUPS[group]
    x = A[feat][:, 0]
    out = {}
    for j, wv in enumerate(wins):
        ids = np.where(w == wv)[0]
        r = np.argsort(np.argsort(x[ids], kind="stable"), kind="stable")
        n = len(ids)
        lo, hi = (0, n // 3) if third == 0 else (n - n // 3, n)
        pool = ids[(r >= lo) & (r < hi)]
        rng = np.random.default_rng([3480, GID[group], j])
        out[wv] = pool[np.argsort(rng.random((NBK, len(pool))), axis=1)[:, :NB]]
    return out


def run(part, group, rule, k=0):
    k = int(k)                                                          # 第 348c 步：错开日子第 k 组（k = 0 跟第 348 步一样）
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    A, Z, w, wins, _ = B9._inputs(part)
    IDX = books_idx(A, w, wins, group)
    h0 = json.load(open(O283 / "calib.json"))["100"]
    N = A["S"].shape[0]
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    na = F317.narr_of(A)
    sc = np.ones(len(Z["cal"]))
    F311.H = 0.05 if rule in ("N5", "N7") else 0.075
    V, Vx, Tr = [], [], []
    for j, wv in enumerate(wins):
        idx = IDX[wv]
        if rule == "final":
            narr = na[idx]
            ph = np.zeros(idx.shape, np.int64)
            for n in (10, 20, 40):
                m = narr == n
                ph[m] = np.random.default_rng([F311.SEED_PH + k, n, j]).integers(0, n, size=idx.shape)[m]
            P, Px, ntr = F315.simulate(A, Z, idx, narr, ph, 0.0, sc, h0 * 0.5)
        elif rule == "E20":
            ph = np.random.default_rng([F311.SEED_PH + k, 20, j]).integers(0, 20, size=idx.shape)
            P, Px, ntr = F311.simulate(A, Z, idx, n=20, ph=ph, hb=True, h=h0 * 0.5)
        elif rule in ("N5", "N7"):
            n = int(rule[1:])
            ph = np.random.default_rng([F311.SEED_PH + k, n, j]).integers(0, n, size=idx.shape)
            P, Px, ntr = F311.simulate(A, Z, idx, n=n, ph=ph, hb=True, h=None)
        elif rule == "band":
            P, Px, ntr = D283.simulate_cal(A, Z, idx, "band")
        else:
            P, Px, ntr = D283.simulate_cal(A, Z, idx, "G", h0 * 0.25)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    np.savez_compressed(OUT / (f"book_{part}_{group}_{rule}.npz" if k == 0 else f"book_{part}_{group}_{rule}_k{k}.npz"), V=np.array(V), Vx=np.array(Vx), Tr=np.array(Tr), wins=np.array(wins))
    print(part, group, rule, f"k{k}", round(float(np.mean(V)), 2), round(float(np.mean(Tr)), 1), round(time.time() - t0), "s", flush=True)


def run_p(part, group, rule, pend):
    """第 348b 步：同 run，但用 final_book330.simulate（k = 1）/ final_book283d.simulate_cal，开关 PEND0（起息日涨停第二天接着建仓）。
    账、错开日子、参数跟 run 一样（配对）；pend = 0 时应跟 run 的文件逐本一样（自查）。存 book_{part}_{group}_{rule}_p{pend}.npz。"""
    pend = bool(int(pend))
    F330.PEND0 = pend
    D283.PEND0 = pend
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    A, Z, w, wins, _ = B9._inputs(part)
    IDX = books_idx(A, w, wins, group)
    h0 = json.load(open(O283 / "calib.json"))["100"]
    N = A["S"].shape[0]
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    na = F317.narr_of(A)
    V, Vx, Tr = [], [], []
    for j, wv in enumerate(wins):
        idx = IDX[wv]
        if rule == "final":
            narr = na[idx]
            ph = np.zeros(idx.shape, np.int64)
            for n in (10, 20, 40):
                m = narr == n
                ph[m] = np.random.default_rng([F311.SEED_PH, n, j]).integers(0, n, size=idx.shape)[m]
            F330.H = 0.075
            P, Px, ntr = F330.simulate(A, Z, idx, narr, ph, h0 * 0.5, 1)
        elif rule == "E20":
            ph = np.random.default_rng([F311.SEED_PH, 20, j]).integers(0, 20, size=idx.shape)
            F330.H = 0.075
            P, Px, ntr = F330.simulate(A, Z, idx, np.full(idx.shape, 20), ph, h0 * 0.5, 1)
        elif rule in ("N5", "N7"):
            n = int(rule[1:])
            ph = np.random.default_rng([F311.SEED_PH, n, j]).integers(0, n, size=idx.shape)
            F330.H = 0.05
            P, Px, ntr = F330.simulate(A, Z, idx, np.full(idx.shape, n), ph, 1e9, 1)
        elif rule == "band":
            P, Px, ntr = D283.simulate_cal(A, Z, idx, "band")
        else:
            P, Px, ntr = D283.simulate_cal(A, Z, idx, "G", h0 * 0.25)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1))
    V, Vx, Tr = np.array(V), np.array(Vx), np.array(Tr)
    np.savez_compressed(OUT / f"book_{part}_{group}_{rule}_p{int(pend)}.npz", V=V, Vx=Vx, Tr=Tr, wins=np.array(wins))
    msg = ""
    if not pend:
        z = np.load(OUT / f"book_{part}_{group}_{rule}.npz")
        msg = f"自查 跟第 348 步逐本最大差 {float(np.abs(V - z['V']).max()):.2e} / {float(np.abs(Vx - z['Vx']).max()):.2e} / 次数 {float(np.abs(Tr - z['Tr']).max()):.2e}"
    print("348b", part, group, rule, "PEND0", pend, round(float(V.mean()), 2), round(float(Tr.mean()), 1), round(time.time() - t0), "s", msg, flush=True)


def summary():
    B = F315._budgets()
    cv = F315._cvar
    rows = []
    for group in GROUPS:
        for rule in RULES:
            r = dict(group=group, rule=rule)
            ok, mar, have = True, True, 0
            for part in PARTS:
                f = OUT / f"book_{part}_{group}_{rule}.npz"
                if not f.exists():
                    continue
                have += 1
                z = np.load(f)
                V, Vx = z["V"], z["Vx"]
                v, vx = V.ravel(), Vx.ravel()
                r.update({f"{part}_mean": v.mean(), f"{part}_mx": vx.mean(), f"{part}_cv": cv(v), f"{part}_cvx": cv(vx), f"{part}_tr": z["Tr"].mean()})
                ok &= (v.mean() >= 0) and (cv(v) >= -B[part]) and (part == "h1617" or ((vx.mean() >= 0) and (cv(vx) >= -B[part])))
                if part in ("late", "h1315"):
                    mar &= (cv(v) >= -0.8 * B[part]) and (cv(vx) >= -0.8 * B[part])
                if part in ("late", "h1315"):                      # 20:33 补充（研究日志）：两段都按起息月重抽
                    rb = np.random.default_rng(3080)
                    okf = lambda a, b=B[part]: (a.mean() >= 0) and (cv(a) >= -b)
                    r[f"p_batch_{part}"] = np.mean([okf(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel()) for _ in range(1000)])
            if have == 4:
                r["stable"] = bool(ok and r["p_batch_late"] >= 0.9 and r["p_batch_h1315"] >= 0.9)
                r["margin20"] = bool(mar)
                r["obj"] = r["h1617_mean"] + r["early_mx"]
                r["tr"] = np.mean([r[f"{p}_tr"] for p in PARTS])
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    picks = []
    for group in GROUPS:
        T = S[(S.group == group) & S.get("stable", False).fillna(False)]
        T2 = T[T.margin20]
        P = T2 if len(T2) else T
        picks.append(dict(group=group, pick=(P.sort_values("obj", ascending=False).rule.iloc[0] if len(P) else "每日对冲"), with_margin=bool(len(T2))))
    PK = pd.DataFrame(picks)
    PK.to_csv(OUT / "picks.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    cols = ["group", "rule"] + [f"{p}_{k}" for p in PARTS for k in ("mean", "cv", "cvx")] + ["p_batch_late", "p_batch_h1315", "tr", "stable", "margin20", "obj"]
    print(S[[c for c in cols if c in S]].round(1).to_string(index=False))
    print(PK.to_string(index=False))


def _stats(V, Vx, Tr, part, B, cv):
    v, vx = V.ravel(), Vx.ravel()
    r = {f"{part}_mean": v.mean(), f"{part}_mx": vx.mean(), f"{part}_cv": cv(v), f"{part}_cvx": cv(vx), f"{part}_tr": Tr.mean()}
    ok = (v.mean() >= 0) and (cv(v) >= -B[part]) and (part == "h1617" or ((vx.mean() >= 0) and (cv(vx) >= -B[part])))
    return r, bool(ok)


def _boot(V, b, cv):
    rb = np.random.default_rng(3080)
    okf = lambda a: (a.mean() >= 0) and (cv(a) >= -b)
    return float(np.mean([okf(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel()) for _ in range(1000)]))


def summary_b():
    """第 348b 步：顺延口径（_p1）下四组的判定和选法（同 summary，20:33 补充后的"稳过"）；配对的原口径数一起列。"""
    B = F315._budgets()
    cv = F315._cvar
    rows = []
    for group in GROUPS:
        for rule in RULES:
            for tag in ("", "_p1"):
                fs = [OUT / f"book_{p}_{group}_{rule}{tag}.npz" for p in PARTS]
                if not all(f.exists() for f in fs):
                    continue
                r = dict(group=group, rule=rule, conv="顺延" if tag else "原口径")
                ok, mar = True, True
                for p, f in zip(PARTS, fs):
                    z = np.load(f)
                    st, o = _stats(z["V"], z["Vx"], z["Tr"], p, B, cv)
                    r.update(st); ok &= o
                    if p in ("late", "h1315"):
                        r[f"p_batch_{p}"] = _boot(z["V"], B[p], cv)
                        mar &= (st[f"{p}_cv"] >= -0.8 * B[p]) and (st[f"{p}_cvx"] >= -0.8 * B[p])
                r["pass4"] = ok
                r["stable"] = bool(ok and r["p_batch_late"] >= 0.9 and r["p_batch_h1315"] >= 0.9)
                r["margin20"] = bool(mar)
                r["obj"] = r["h1617_mean"] + r["early_mx"]
                r["tr"] = np.mean([r[f"{p}_tr"] for p in PARTS])
                rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary_p1.csv", index=False, encoding="utf-8-sig")
    picks = []
    for group in GROUPS:
        T = S[(S.group == group) & (S.conv == "顺延")]
        full = len(T) == len(RULES)
        st = T[T.stable]
        P = st[st.margin20] if st.margin20.any() else st
        picks.append(dict(group=group, rules_run=len(T), pick=(P.sort_values("obj", ascending=False).rule.iloc[0] if len(P) else "每日对冲"),
                          with_margin=bool(st.margin20.any()), complete=full))
    PK = pd.DataFrame(picks)
    PK.to_csv(OUT / "picks_p1.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    cols = ["group", "rule", "conv"] + [f"{p}_{k}" for p in PARTS for k in ("mean", "cv", "cvx")] + ["p_batch_late", "p_batch_h1315", "tr", "pass4", "stable", "margin20", "obj"]
    print(S[cols].round(2).to_string(index=False))
    print(PK.to_string(index=False))


def summary_c():
    """第 348c 步：大盘、低波动最后的规则 6 组错开日子（k = 0 是第 348 步）：每组四段判定、最差的尾部。"""
    B = F315._budgets()
    cv = F315._cvar
    rows = []
    for group in ("large", "lowvol"):
        for k in range(6):
            fs = [OUT / (f"book_{p}_{group}_final.npz" if k == 0 else f"book_{p}_{group}_final_k{k}.npz") for p in PARTS]
            if not all(f.exists() for f in fs):
                continue
            r = dict(group=group, k=k)
            ok = True
            for p, f in zip(PARTS, fs):
                z = np.load(f)
                st, o = _stats(z["V"], z["Vx"], z["Tr"], p, B, cv)
                r.update(st); ok &= o
            r["pass4"] = ok
            r["margin20"] = all(min(r[f"{p}_cv"], r[f"{p}_cvx"]) >= -0.8 * B[p] for p in ("late", "h1315"))
            rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary_k.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    cols = ["group", "k"] + [f"{p}_{x}" for p in PARTS for x in ("mean", "cv", "cvx")] + ["pass4", "margin20"]
    print(S[cols].round(2).to_string(index=False))
    for g, T in S.groupby("group"):
        print(g, "组数", len(T), "都过" if T.pass4.all() else "有不过", "| 2021 年以后最差尾部", round(T[["late_cv", "late_cvx"]].min().min(), 2),
              "| 2013–2015 最差", round(T[["h1315_cv", "h1315_cvx"]].min().min(), 2), "| 都留够余量" if T.margin20.all() else "| 有组没留够余量")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"run": lambda: run(*sys.argv[2:6]), "run_p": lambda: run_p(*sys.argv[2:6]), "summary": summary, "summary_b": summary_b, "summary_c": summary_c}[cmd]()
