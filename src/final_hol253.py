# -*- coding: utf-8 -*-
"""第 253 步（研究日志"第 253 步登记"）：每 N 天（错开）+ 长假前一天收盘全部调回 δ。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python -m src.final_hol253 run    → p3/final_hol253/runs_{part}.npz
    同上 book                                                                                           → book.csv、pass.csv、boot.csv
长假前一天 = 沪深 300 交易日历上，下一个交易日在 4 个自然日以后的那一天（第 189 步 C1、backtest.py holiday_force 的定义）；C2（≥ 3 天，每个周末都算）只作对照。
"""
import sys

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_etf236 as X
from . import final_group228 as G8
from . import final_intraday178 as E
from .final_net234 import _dates
from .final_tplus201 import _phase
from .p3 import OUTD

OUT = OUTD / "final_hol253"
NS = (10, 15, 20)
SEED = {"h1617": 2361, "early": 2362, "late": 2363}
DRAWS = 500
BUDGET = 41.5
NBOOK = (50, 100, 150, 200)
DROP = 20240930                                                              # "去掉 2024 年国庆那一次"：这一天不加调


def eves(gap):
    d = pd.read_csv(C.DATA_DIR / "prices" / "sh000300.csv", parse_dates=["date"]).date
    g = (d.shift(-1) - d).dt.days
    return np.array(sorted(d[g >= gap].dt.strftime("%Y%m%d").astype(int)))


def date_mat(D, part, keep):
    """每份合约每一步对应的日期（股票自己的交易日，从起息日数起；同 final_etf236.load）；不保留的合约是 −1。"""
    get = _dates()
    F = X._feat(part)
    meta = D["meta"]
    live = D["B"]["mask"].numpy() > 0
    T = live.shape[1]
    out = np.full(live.shape, -1, dtype=np.int64)
    idx = np.where(keep)[0]
    f = F.reindex(G8._key(meta.iloc[idx]).values)
    assert f.issue.notna().all()
    for j, i in enumerate(idx):
        dts = get(str(meta.code.iloc[i]))
        p0 = int(np.searchsorted(dts, int(f.issue.iloc[j])))
        assert dts[p0] == int(f.issue.iloc[j])
        L = min(T, len(dts) - p0)
        out[i, :L] = dts[p0:p0 + L]
    out[~live] = -1
    return out


def run():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    e4, e3 = eves(4), eves(3)
    e4x = e4[e4 != DROP]
    for part in X.PARTS:
        z = {}
        for name in E.SETS["call"][part]:
            D = E.load("call", name, part)
            keep = (D["meta"]["sample"].astype(str) == "711").values
            N_ = D["B"]["S"].shape[0]
            dm = date_mat(D, part, keep)
            live = D["B"]["mask"].numpy() > 0
            fcs = {k: torch.from_numpy(np.isin(dm, e) & live) for k, e in (("hol", e4), ("holx", e4x), ("c2", e3))}
            z.setdefault("days", []).append(live.sum(1)[keep])
            z.setdefault("nhol", []).append(fcs["hol"].numpy().sum(1)[keep])
            specs = [("daily", "daily", {}, None)]
            for n in NS:
                for ph in range(n):
                    for v in ("base", "hol", "holx"):
                        specs.append((f"{v}|{n}|{ph}", "every_r", dict(n=n, phase=ph), None if v == "base" else fcs[v]))
                specs.append((f"c2|{n}|r", "every_r", dict(n=n, phase=_phase(n, name, N_)), fcs["c2"]))
                specs.append((f"hol|{n}|r", "every_r", dict(n=n, phase=_phase(n, name, N_)), fcs["hol"]))
                specs.append((f"base|{n}|r", "every_r", dict(n=n, phase=_phase(n, name, N_)), None))
            for lab, kind, prm, fc in specs:
                kw = {} if kind == "daily" else dict(idle=0)
                with torch.no_grad():
                    o = E.pnl(D, kind, prm, intra=False, force_close=fc, **kw)
                for k in ("p", "c", "ntr"):
                    z.setdefault(f"{k}|{lab}", []).append(o[k].double().numpy()[keep])
            print(part, name, flush=True)
        np.savez_compressed(OUT / f"runs_{part}.npz", **{k: np.concatenate(v) for k, v in z.items()})


def _perm(part, w, wins):
    rs = np.random.default_rng(SEED[part])
    return {wv: np.argsort(rs.random((DRAWS, (w == wv).sum())), axis=1) for wv in wins}


def book():
    rows, per_all = [], {}
    for part in X.PARTS:
        z = np.load(OUT / f"runs_{part}.npz")
        meta, R, _, _ = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        perm = _perm(part, w, wins)
        p0, c0 = z["p|daily"], z["c|daily"]
        q0 = np.load(OUTD / "final_cost242" / f"runs_{part}.npz")
        assert np.abs(q0["p|daily"] - p0).max() < 1e-9                         # 跟第 242 步同一个每日对冲
        assert np.abs(q0["p|每 10 天｜相位 3"] - z["p|base|10|3"]).max() < 1e-9
        assert np.abs((z["p|base|10|r"] - p0) * 1e4 - R["每 10 天"]["d"]).max() < 1e-3
        days = z["days"]
        for n_ in NS:
            for v in ("base", "hol", "holx"):
                Dm = np.stack([(z[f"p|{v}|{n_}|{ph}"] - p0) * 1e4 for ph in range(n_)], 1)
                cp = np.mean([z[f"c|{v}|{n_}|{ph}"].mean() for ph in range(n_)]) / c0.mean() * 100
                tr = np.mean([((z[f"ntr|{v}|{n_}|{ph}"] - 1).clip(min=0) / days * 252).mean() for ph in range(n_)])
                for n in NBOOK:
                    for seed in range(6):
                        r = np.random.default_rng(9000 + seed)
                        per = [Dm[np.where(w == wv)[0][perm[wv][:, :n]], r.integers(0, n_, size=(DRAWS, n))].mean(1) for wv in wins]
                        V = np.concatenate(per)
                        rows.append(dict(part=part, rule=v, N=n_, n=n, seed=seed, mean=float(V.mean()), q05=float(np.quantile(V, 0.05)), cost_pct=cp, trades=tr))
                        if seed == 0:
                            per_all[(part, v, n_, n)] = (np.array(per), wins)
            for v in ("c2", "hol", "base"):                                      # 第 236 步那一组相位（固定），C2 只算这个
                d = (z[f"p|{v}|{n_}|r"] - p0) * 1e4
                for n in (50, 100):
                    V = np.concatenate([d[np.where(w == wv)[0][perm[wv][:, :n]]].mean(1) for wv in wins])
                    rows.append(dict(part=part, rule=f"{v}（第 236 步相位）", N=n_, n=n, seed=-1, mean=float(V.mean()), q05=float(np.quantile(V, 0.05)),
                                     cost_pct=z[f"c|{v}|{n_}|r"].mean() / c0.mean() * 100, trades=((z[f"ntr|{v}|{n_}|r"] - 1).clip(min=0) / days * 252).mean()))
        print(part, "nhol / 年", float((z["nhol"] / days * 252).mean()), flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "book.csv", index=False, encoding="utf-8-sig")
    g = G[G.seed >= 0]
    P = g.assign(ok=(g["mean"] >= 0) & (g.q05 >= -BUDGET)).groupby(["rule", "N", "n", "seed"]).ok.all().groupby(["rule", "N", "n"]).sum().rename("n_pass")
    S = g.groupby(["rule", "N", "n", "part"])[["mean", "q05", "cost_pct", "trades"]].mean().unstack("part")
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    T = S.join(P).reset_index()
    T.to_csv(OUT / "pass.csv", index=False, encoding="utf-8-sig")
    # 市场样本重抽（同第 252 步）：只对 6 次都过的格子
    brows = []
    rb = np.random.default_rng(2530)
    for _, t in T[T.n_pass == 6].iterrows():
        for part in X.PARTS:
            per, wins = per_all[(part, t.rule, t.N, t.n)]
            yr = np.array([int(v[:4]) if v != "last1y" else 2025 for v in wins])
            uy = np.unique(yr)
            okb, oky = [], []
            for _ in range(1000):                                                # 按第 252 步核对改：判定同时要平均 ≥ 0
                A = per[rb.integers(0, len(wins), size=len(wins))].ravel()
                okb.append((np.quantile(A, 0.05) >= -BUDGET) and (A.mean() >= 0))
            for _ in range(1000):
                k = np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy), replace=True)])
                A = per[k].ravel()
                oky.append((np.quantile(A, 0.05) >= -BUDGET) and (A.mean() >= 0))
            brows.append(dict(rule=t.rule, N=t.N, n=t.n, part=part, p_batch=float(np.mean(okb)), p_year=float(np.mean(oky))))
    Bt = pd.DataFrame(brows)
    Bt.to_csv(OUT / "boot.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(T.round(1).to_string(index=False))
    print(G[G.seed < 0].round(1).to_string(index=False))
    if len(Bt):
        print(Bt.pivot_table(index=["rule", "N", "n"], columns="part", values=["p_batch", "p_year"]).round(2).to_string())


WD = {0: "周一", 1: "周二", 2: "周三", 3: "周四", 4: "周五"}
DROP_B = (20240927, 20240930)                                                # C2x：这两天不加调


def _wd_mat(dm):
    out = np.full(dm.shape, -1, dtype=np.int64)
    ok = dm > 0
    u = np.unique(dm[ok])
    wd = pd.to_datetime(u.astype(str)).dayofweek.values
    out[ok] = wd[np.searchsorted(u, dm[ok])]
    return out


def run_b():
    """第 253b 步：(1) 每周固定一天整本账调回 δ（周一～周五），其余不调；(2) C2 + 每 N 天、每个相位；(3) C2x（2024-09-27、09-30 不加调）+ 每 N 天、每个相位。"""
    torch.set_num_threads(4)
    e3 = eves(3)
    e3x = e3[~np.isin(e3, DROP_B)]
    for part in X.PARTS:
        z = {}
        for name in E.SETS["call"][part]:
            D = E.load("call", name, part)
            keep = (D["meta"]["sample"].astype(str) == "711").values
            dm = date_mat(D, part, keep)
            live = D["B"]["mask"].numpy() > 0
            wdm = _wd_mat(dm)
            specs = [(f"wk|{k}", dict(n=10 ** 7, phase=0), torch.from_numpy((wdm == k) & live)) for k in WD]
            f2, f2x = torch.from_numpy(np.isin(dm, e3) & live), torch.from_numpy(np.isin(dm, e3x) & live)
            for n in NS:
                for ph in range(n):
                    specs.append((f"c2|{n}|{ph}", dict(n=n, phase=ph), f2))
                    specs.append((f"c2x|{n}|{ph}", dict(n=n, phase=ph), f2x))
            for lab, prm, fc in specs:
                with torch.no_grad():
                    o = E.pnl(D, "every_r", prm, intra=False, force_close=fc, idle=0)
                for k in ("p", "c", "ntr"):
                    z.setdefault(f"{k}|{lab}", []).append(o[k].double().numpy()[keep])
            print(part, name, flush=True)
        np.savez_compressed(OUT / f"runs_b_{part}.npz", **{k: np.concatenate(v) for k, v in z.items()})


def book_b():
    rows, per_all = [], {}
    for part in X.PARTS:
        z = np.load(OUT / f"runs_b_{part}.npz")
        z0 = np.load(OUT / f"runs_{part}.npz")
        meta, R, _, _ = X.load(part)
        w = meta.window.astype(str).values
        wins = sorted(set(w))
        perm = _perm(part, w, wins)
        p0, c0, days = z0["p|daily"], z0["c|daily"], z0["days"]
        for k, nm in WD.items():
            d = (z[f"p|wk|{k}"] - p0) * 1e4
            cp = z[f"c|wk|{k}"].mean() / c0.mean() * 100
            tr = ((z[f"ntr|wk|{k}"] - 1).clip(min=0) / days * 252).mean()
            for n in NBOOK:
                per = [d[np.where(w == wv)[0][perm[wv][:, :n]]].mean(1) for wv in wins]
                V = np.concatenate(per)
                for seed in range(6):                                            # 没有相位：6 次一样，照样写 6 行，判定口径统一
                    rows.append(dict(part=part, rule=f"每周{nm}", N=0, n=n, seed=seed, mean=float(V.mean()), q05=float(np.quantile(V, 0.05)), cost_pct=cp, trades=tr))
                per_all[(part, f"每周{nm}", 0, n)] = (np.array(per), wins)
        for n_ in NS:
            for v in ("c2", "c2x"):
                Dm = np.stack([(z[f"p|{v}|{n_}|{ph}"] - p0) * 1e4 for ph in range(n_)], 1)
                cp = np.mean([z[f"c|{v}|{n_}|{ph}"].mean() for ph in range(n_)]) / c0.mean() * 100
                tr = np.mean([((z[f"ntr|{v}|{n_}|{ph}"] - 1).clip(min=0) / days * 252).mean() for ph in range(n_)])
                for n in NBOOK:
                    for seed in range(6):
                        r = np.random.default_rng(9000 + seed)
                        per = [Dm[np.where(w == wv)[0][perm[wv][:, :n]], r.integers(0, n_, size=(DRAWS, n))].mean(1) for wv in wins]
                        V = np.concatenate(per)
                        rows.append(dict(part=part, rule=v, N=n_, n=n, seed=seed, mean=float(V.mean()), q05=float(np.quantile(V, 0.05)), cost_pct=cp, trades=tr))
                        if seed == 0:
                            per_all[(part, v, n_, n)] = (np.array(per), wins)
        print(part, flush=True)
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "book_b.csv", index=False, encoding="utf-8-sig")
    P = G.assign(ok=(G["mean"] >= 0) & (G.q05 >= -BUDGET)).groupby(["rule", "N", "n", "seed"]).ok.all().groupby(["rule", "N", "n"]).sum().rename("n_pass")
    S = G.groupby(["rule", "N", "n", "part"])[["mean", "q05", "cost_pct", "trades"]].mean().unstack("part")
    S.columns = [f"{a}_{b}" for a, b in S.columns]
    T = S.join(P).reset_index()
    T.to_csv(OUT / "pass_b.csv", index=False, encoding="utf-8-sig")
    brows = []
    rb = np.random.default_rng(2531)
    for _, t in T[T.n_pass == 6].iterrows():
        for part in X.PARTS:
            per, wins = per_all[(part, t.rule, t.N, t.n)]
            yr = np.array([int(v[:4]) if v != "last1y" else 2025 for v in wins])
            uy = np.unique(yr)
            okb, oky = [], []
            for _ in range(1000):                                                # 按第 252 步核对改：判定同时要平均 ≥ 0
                A = per[rb.integers(0, len(wins), size=len(wins))].ravel()
                okb.append((np.quantile(A, 0.05) >= -BUDGET) and (A.mean() >= 0))
            for _ in range(1000):
                k = np.concatenate([np.where(yr == y)[0] for y in rb.choice(uy, size=len(uy), replace=True)])
                A = per[k].ravel()
                oky.append((np.quantile(A, 0.05) >= -BUDGET) and (A.mean() >= 0))
            brows.append(dict(rule=t.rule, N=t.N, n=t.n, part=part, p_batch=float(np.mean(okb)), p_year=float(np.mean(oky))))
    Bt = pd.DataFrame(brows)
    Bt.to_csv(OUT / "boot_b.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 300)
    print(T.round(1).to_string(index=False))
    if len(Bt):
        print(Bt.pivot_table(index=["rule", "N", "n"], columns="part", values=["p_batch", "p_year"]).round(2).to_string())


if __name__ == "__main__":
    {"run": run, "book": book, "run_b": run_b, "book_b": book_b}[sys.argv[1]]()
