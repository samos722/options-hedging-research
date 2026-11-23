# -*- coding: utf-8 -*-
"""第 312h 步（研究日志"第 312h 步登记"）：主要候选"过线有多大把握"——四段都按起息月、按自然年、按平稳自助法（Politis–Romano 1994，平均块长 12 个月；敏感性 6、24）重抽。
只描述，不改判定。只用已存的每本账的 d（前 200 本）。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -W ignore -m src.final_book312h
"""
import numpy as np
import pandas as pd

from . import final_book312b as X
from .p3 import OUTD

OUT = OUTD / "final_book312h"
P = OUTD
NBK = 200
NDRAW = 2000
SEED = 3122
BLOCKS = (12, 6, 24)


def _file(fn, key=""):
    def f(part):
        z = np.load(fn(part))
        return z["V" + key][:, :NBK], z["Vx" + key][:, :NBK], [str(x) for x in z["wins"]]
    return f


def rules(nb):
    R0 = X._rules(nb)
    if nb == 100:
        R = {k: R0[k] for k in ("第 317 步最后的规则", "G h₀×0.5 + 每 20 天清零 + 0.075", "G h₀×0.25", "最后交易日 0.05 带")}
        R["两条搭配：G×0.25 + 第 317 步规则（第 312d 步）"] = _file(lambda part: P / "final_book312c" / f"pair_{part}_100_w000.npz")
        R["4 条搭配（第 312b 步）"] = _file(lambda part: P / "final_book312c" / f"mix_{part}_100_w000.npz")
    else:
        R = {"第 334 步候选：G h₀×0.25 + 每 5 天清零分 2 天 + 0.075": _file(lambda part: P / "final_book330" / f"book_{part}_50_u5_k2.npz"),
             "G h₀×0.25 + 统一每 7 天清零 + 0.075（第 318 步）": _file(lambda part: P / "final_book318" / f"book_{part}_u7_m0.25.npz"),
             "每 5 天 + 末日 0.05（第 328 步）": _file(lambda part: P / "final_book328" / f"{part}_50_N5_H0.05_k0.npz"),
             "每 7 天 + 末日 0.05（第 328 步）": _file(lambda part: P / "final_book328" / f"{part}_50_N7_H0.05_k0.npz"),
             "两条搭配：每 10 天 + G×0.5 统一每 7 天（第 312d 步）": _file(lambda part: P / "final_book312c" / f"pair_{part}_50_w000.npz"),
             "5 条搭配（第 312b 步）": _file(lambda part: P / "final_book312c" / f"mix_{part}_50_w000.npz")}
    return R


def _cvar(a):
    q = np.quantile(a, 0.05)
    return float(a[a <= q].mean())


def _stationary(nw, L, rng):
    """平稳自助法（Politis–Romano 1994）：起点均匀、块长几何分布（平均 L），首尾接起来，凑满 nw 个起息月。"""
    out = []
    while len(out) < nw:
        s = int(rng.integers(nw)); ln = int(rng.geometric(1.0 / L))
        out.extend(((s + np.arange(ln)) % nw).tolist())
    return np.array(out[:nw])


def draws(wins):
    nw = len(wins)
    yr = np.array([2025 if w == "last1y" else int(w[:4]) for w in wins])
    uy = np.unique(yr); iy = {y: np.where(yr == y)[0] for y in uy}
    rng = np.random.default_rng(SEED)
    D = {"按起息月": [rng.integers(0, nw, nw) for _ in range(NDRAW)],
         "按自然年": [np.concatenate([iy[y] for y in rng.choice(uy, size=len(uy))]) for _ in range(NDRAW)]}
    for L in BLOCKS:
        D[f"平稳自助法 块长 {L}"] = [_stationary(nw, L, rng) for _ in range(NDRAW)]
    return D, len(uy)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    B = X._budgets()
    rows = []
    for nb in (100, 50):
        R = rules(nb)
        for part in X.PARTS:
            got = {nm: f(part) for nm, f in R.items()}
            W0 = next(iter(got.values()))[2]
            for nm, (V, Vx, w) in got.items():
                assert w == W0, (nb, part, nm)                          # 同一批起息月、同样的顺序
                assert V.shape == (len(W0), NBK), (nb, part, nm, V.shape)
            Dr, nyear = draws(W0)
            xpart = part in ("early", "late")
            for nm, (V, Vx, _) in got.items():
                V = V.astype(np.float64); Vx = Vx.astype(np.float64)
                cv, cvx = _cvar(V.ravel()), _cvar(Vx.ravel())
                ok = lambda a, ax: a.mean() >= 0 and _cvar(a) >= -B[part] and ((not xpart) or (ax.mean() >= 0 and _cvar(ax) >= -B[part]))
                okx = lambda ax: ax.mean() >= 0 and _cvar(ax) >= -B[part]
                r = dict(n=nb, part=part, rule=nm, n_wins=len(W0), n_years=nyear, budget=B[part], mean=V.mean(), cvar=cv, mean_x=Vx.mean(), cvar_x=cvx,
                         margin=cv + B[part], margin_x=cvx + B[part], ok=bool(ok(V.ravel(), Vx.ravel())), ok_x_h1315=bool(okx(Vx.ravel())) if part == "h1315" else np.nan)
                for kind, idxs in Dr.items():
                    m, mx, oks, okxs, okis = [], [], [], [], []
                    for ix in idxs:
                        a, ax = V[ix].ravel(), Vx[ix].ravel()
                        m.append(_cvar(a) + B[part]); mx.append(_cvar(ax) + B[part]); oks.append(ok(a, ax)); okxs.append(okx(ax)); okis.append(okx(a))
                    r[f"p_ok|{kind}"] = float(np.mean(oks))
                    if kind in ("按起息月", "平稳自助法 块长 12"):              # 另报：只看含大行情（同以前的"按批重抽"）、只看去掉大行情
                        r[f"p_incl|{kind}"] = float(np.mean(okis)); r[f"p_xonly|{kind}"] = float(np.mean(okxs))
                    if part == "h1315":
                        r[f"p_okx|{kind}"] = float(np.mean(okxs))
                    if kind == "平稳自助法 块长 12":
                        r.update(margin_q05=float(np.quantile(m, 0.05)), margin_q95=float(np.quantile(m, 0.95)),
                                 margin_x_q05=float(np.quantile(mx, 0.05)), margin_x_q95=float(np.quantile(mx, 0.95)))
                rows.append(r)
                print(nb, part, nm[:24], "过" if r["ok"] else "不过", round(r["margin"], 1), round(r["margin_x"], 1),
                      {k.split(" ")[-1]: round(v, 3) for k, v in r.items() if k.startswith("p_ok|")}, flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    print("saved", OUT / "summary.csv")


if __name__ == "__main__":
    main()
