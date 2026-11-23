# -*- coding: utf-8 -*-
"""第 319 步（研究日志"第 313b、319 步登记"）：最后的规则（第 317 步）加"股价变动触发"——每周最后一个交易日，股价自这只股票上次调仓以来涨跌超过 m 的调回 δ。
模拟器 = final_book315.simulate 加 mv（mv = None 时逐本一样）。顺序：定期清零 → 末日 0.075 → 股价触发 → G → 到期 / 起息、上限、涨跌停。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_book319 check
    同上 -m src.final_book319 run <part> <base: vol|E20> <m>
    同上 -m src.final_book319 summary
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from . import config as C
from . import final_core as FC
from . import final_book283d as D283
from . import final_book299 as B9
from . import final_book311 as F311
from . import final_book315 as F315
from . import final_book317 as F317
from .final_book283 import OUT as O283, _cost
from .final_wk257 import last_days
from .p3 import OUTD

D283.EXCL = True
OUT = OUTD / "final_book319"
PARTS = ("h1315", "h1617", "early", "late")
MS = (0.10, 0.15, 0.20, 0.30)
NB = 100
MULT = 0.5
H = 0.075
KEYS = D283.KEYS
NBK = F311.NBK


def simulate(A, Z, idx, n, ph, h, mv=None):
    cap = C.DELTA_CAP
    S, dl, sd, adv, lim, roll, m, mk, drop = (A[k][idx] for k in KEYS)
    dm = Z["dm"][idx]; cidx_b = Z["cidx"][idx]; cal = Z["cal"]
    Bn, nb, T = S.shape
    live = m > 0
    life = live.sum(2)
    assert (live == (np.arange(T)[None, None, :] < life[..., None])).all()
    ci = np.where(dm > 0, np.searchsorted(cal, np.where(dm > 0, dm, cal[0])), -1)
    assert (cal[ci[live]] == dm[live]).all()
    isL = np.isin(cal, last_days())
    cmin, cmax = int(ci[live].min()), int(ci[live].max())
    rows = np.arange(Bn)[:, None]; cols = np.arange(nb)[None, :]
    ptr = np.zeros((Bn, nb), np.int64)
    qin = np.zeros((Bn, nb)); xlast = np.zeros((Bn, nb)); slast = np.ones((Bn, nb))
    P = np.zeros((Bn, nb)); Px = np.zeros((Bn, nb)); ntr = np.zeros((Bn, nb))
    pend = np.zeros((Bn, nb), bool)
    nmv = np.zeros((Bn, nb))
    for c in range(cmin, cmax + 1):
        t = np.minimum(ptr, T - 1)
        act = (ptr < life) & (ci[rows, cols, t] == c)
        if not act.any():
            continue
        g = lambda Xa: Xa[rows, cols, t]
        tgt = np.clip(g(dl), -cap, cap)
        St = g(S)
        rl, lm = g(roll), g(lim)
        due = (((t + ph) % n) == 0) | pend
        go = act & due
        q = np.where(go, tgt, qin)
        q = np.where(act & g(mk) & (np.abs(q - tgt) > H), tgt, q)
        if mv is not None:
            mvgo = act & g(mk) & (t > 0) & (np.abs(St / slast - 1.0) > mv) & (q != tgt)
            nmv += mvgo
            q = np.where(mvgo, tgt, q)
        if isL[c]:
            can = act & g(mk) & (t > 0)
            fresh = act & (rl > 0)
            can = can & ~fresh
            if can.any():
                inbook = (ptr > 0) & (ptr < life)
                x = np.where(act, (q - tgt) * St, np.where(inbook, xlast, 0.0))
                x = np.where(fresh, 0.0, x)
                bs = np.where(can.any(1))[0]
                gG = np.zeros((Bn, nb), bool)
                gG[bs] = D283._decide_book(Z, cidx_b[bs], c, x[bs], can[bs], q[bs], tgt[bs], "G", h)
                q = np.where(gG, tgt, q)
        q = np.where(rl > 0, tgt, q)
        q = np.where(t == 0, tgt, q)
        q = np.clip(q, -cap, cap)
        if FC.LIMITS:
            q = np.where(lm > 0, np.minimum(q, qin), q)
            q = np.where(lm < 0, np.maximum(q, qin), q)
        q = np.where(act, q, qin)
        pend = np.where(act & (t > 0), due & (q != tgt), pend)
        tr = q - qin
        did = (tr != 0) & act
        ntr += did
        slast = np.where(did | (act & (t == 0)), St, slast)
        cst = _cost(tr, St, g(sd), g(adv)) * act
        Sp = S[rows, cols, np.maximum(t - 1, 0)]
        hed = np.where(t > 0, qin * (St - Sp) - C.R * FC.DT * qin * Sp, 0.0)
        gg = hed * act - cst
        P += gg
        Px += np.where(g(drop), 0.0, gg)
        xlast = np.where(act, (q - tgt) * St, xlast)
        qin = q
        ptr = ptr + act
    assert (ptr == life).all()
    return P, Px, ntr, nmv


def _books(part, base, mv, lo=0, hi=NBK):
    h0 = json.load(open(O283 / "calib.json"))[str(NB)]
    A, Z, w, wins, perm = B9._inputs(part)
    N = A["S"].shape[0]
    Pd, Pdx, _ = D283.simulate_cal(A, Z, np.arange(N)[None, :], "daily")
    Pd, Pdx = Pd[0], Pdx[0]
    days = A["mask"].sum(1)
    na = F317.narr_of(A) if base == "vol" else np.full(N, 20)
    V, Vx, Tr, Nm = [], [], [], []
    for j, wv in enumerate(wins):
        full = np.where(w == wv)[0][perm[wv][:, :NB]]
        idx = full[lo:hi]
        narr = na[idx]
        ph = np.zeros(idx.shape, np.int64)
        for n in set(narr.ravel().tolist()):
            msk = narr == n
            ph[msk] = np.random.default_rng([F311.SEED_PH, n, j]).integers(0, n, size=full.shape)[lo:hi][msk]
        P, Px, ntr, nmv = simulate(A, Z, idx, narr, ph, h0 * MULT, mv)
        V.append(((P - Pd[idx]) * 1e4).mean(1)); Vx.append(((Px - Pdx[idx]) * 1e4).mean(1))
        Tr.append(((ntr - 1).clip(min=0) / days[idx] * 252).mean(1)); Nm.append((nmv / days[idx] * 252).mean(1))
    return np.array(V), np.array(Vx), np.array(Tr), np.array(Nm), wins


def check():
    V, Vx, Tr, Nm, _ = _books("h1617", "vol", None, 0, 20)
    z = np.load(F317.OUT / "book_h1617_100_b0.npz")
    print("mv = None vs 第 317 步 b = 0（2016–2017 每批前 20 本，逐本最大差 bp）", float(np.abs(V - z["V"][:, :20]).max()), "次数差", float(np.abs(Tr - z["Tr"][:, :20]).max()), flush=True)


def run(part, base, mv):
    mv = float(mv)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    V, Vx, Tr, Nm, wins = _books(part, base, mv)
    np.savez_compressed(OUT / f"book_{part}_{base}_m{mv:g}.npz", V=V, Vx=Vx, Tr=Tr, Nm=Nm, wins=np.array(wins))
    print(part, base, mv, round(float(V.mean()), 2), round(float(Tr.mean()), 1), "触发", round(float(Nm.mean()), 1), round(time.time() - t0), "s", flush=True)


def summary():
    B = F315._budgets()
    cv = F315._cvar
    bk = {p: F311._books(p, NB)[0] for p in PARTS}
    rows, per = [], {}
    for base in ("vol", "E20"):
        for mv in (None,) + MS:
            r = dict(base=base, m="∞" if mv is None else mv)
            for part in PARTS:
                if mv is None:
                    if base == "vol":
                        z = np.load(F317.OUT / f"book_{part}_100_b0.npz"); V, Vx, Tr, Nm = z["V"], z["Vx"], z["Tr"], np.zeros(1)
                    else:
                        V, Vx, Tr = bk[part]["G×0.5 + E20 + 0.075"][1:4]; Nm = np.zeros(1)
                else:
                    z = np.load(OUT / f"book_{part}_{base}_m{mv:g}.npz"); V, Vx, Tr, Nm = z["V"], z["Vx"], z["Tr"], z["Nm"]
                v, vx = V.ravel(), Vx.ravel()
                r.update({f"{part}_mean": v.mean(), f"{part}_cv": cv(v), f"{part}_cvx": cv(vx), f"{part}_mx": vx.mean(), f"{part}_tr": Tr.mean(), f"{part}_trig": Nm.mean()})
                if part == "late":
                    rb = np.random.default_rng(3080)
                    okf = lambda a: (a.mean() >= 0) and (cv(a) >= -B["late"])
                    r["p_batch_late"] = np.mean([okf(V[rb.integers(0, V.shape[0], size=V.shape[0])].ravel()) for _ in range(1000)])
                if part in ("h1617", "early"):
                    per.setdefault((base, r["m"]), []).append((V if part == "h1617" else Vx).mean(1))
            r["stress_ok"] = all((r[f"{p}_mean"] >= 0) and (r[f"{p}_mx"] >= 0) and (r[f"{p}_cv"] >= -0.8 * B[p]) and (r[f"{p}_cvx"] >= -0.8 * B[p]) for p in ("late", "h1315")) and r["p_batch_late"] >= 0.9
            r["obj"] = r["h1617_mean"] + r["early_mx"]
            rows.append(r)
    S = pd.DataFrame(rows)
    for r in S.itertuples():
        a, b = per[(r.base, r.m)], per[(r.base, "∞")]
        S.loc[r.Index, "d_obj_vs_inf"] = r.obj - S[(S.base == r.base) & (S.m == "∞")].obj.iloc[0]
        S.loc[r.Index, "se_vs_inf"] = np.sqrt(sum(np.var(x - y, ddof=1) / len(x) for x, y in zip(a, b))) if r.m != "∞" else np.nan
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(S.round(2).T.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"check": check, "run": lambda: run(*sys.argv[2:5]), "summary": summary}[cmd]()
