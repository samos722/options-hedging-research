"""第 211 步：最小方差 delta 为什么没用（诊断，不是新规则；研究日志"第 211 步登记"）。

python -m src.final_mv211 run     # 全部做完 → outputs/stocks/grid711/p3/final_mv211/
    coef211.csv     两种倾斜的系数（滚动 = 第 148b 步的拟合，事后 = 同一个样本外窗口自己的数据），换算成"股价跌 1% vol 变多少个百分点"
    volmove211.csv  估值用的 vol（blended HV）第二天的变化对当天收益、收益平方的回归（每个样本外窗口）
    check211.csv    自查：滚动版重拟合 = 第 148b 步存的对冲比例；目标 = 查表 delta 时 = 每日 delta
    mshe211.csv     一步误差（论文指标）比查表 delta 降多少
    eval211.csv     主口径、只在收盘每日调到目标，2021 年以后四组 + 711 只三组合起来，跟每日 delta 比
    decomp211.csv   无摩擦分解：多拿 / 少拿的股票 (q − δ) 的损益跟对冲误差在逐日、整份合约两层的相关；vega × vol 变化那一块的占比

数据：第 148b 步的 final/b/greeks_*.npz（估值同第 147 步：倾斜曲面的局部波动表、逐日 blended HV）；拟合函数、窗口、回归项照 final_b.fit，不改 final_b.py。
"""
import sys

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_b as FB
from .p3 import OUTD

OUT = OUTD / "final_mv211"
MTH = {m: FB.METHODS[m] for m in ("Hull-White", "Relaxed Hull-White")}
NAME = {("Hull-White", "roll"): "Hull–White（滚动）", ("Hull-White", "post"): "Hull–White（事后）",
        ("Relaxed Hull-White", "roll"): "放宽 Hull–White（滚动）", ("Relaxed Hull-White", "post"): "放宽 Hull–White（事后）"}
SETS = ("real", "fresh", "h1617", "hist")
EVAL = ("real", "fresh")
TAU = 0.5                                                   # 换算倾斜用的剩余期限（年）
DELTAS = (0.3, 0.5, 0.7)


def _group(meta):
    """2021 年以后四组的标签（同 final_eval.GROUPS_LATE）；不在四组里的记空。"""
    s, k, w = meta["sample"].astype(str).values, meta["kind"].astype(str).values, meta["window"].astype(str).values
    g = np.full(len(meta), "", dtype=object)
    g[(s == "711") & (k == "1 月起息")] = "711 只 1 月起息"
    g[(s == "711") & (k == "7 月起息")] = "711 只 7 月起息"
    g[(s == "另外249") & (k == "1 月起息")] = "另外 249 只 1 月起息"
    g[(s == "711") & (k == "其余月份") & (w >= "2021-01")] = "711 只其余月份（2021 起）"
    return g


GROUPS = ["711 只 1 月起息", "711 只 7 月起息", "另外 249 只 1 月起息", "711 只其余月份（2021 起）"]
POOL = ["711 只 1 月起息", "711 只 7 月起息", "711 只其余月份（2021 起）"]


def _data():
    D = {}
    for n in SETS:
        z, meta = FB.load(n)
        d = FB.samples(n, z, meta)
        d["dvol"] = (z["vol"][d["i"], d["t"] + 1] - z["vol"][d["i"], d["t"]]).astype(np.float64)    # 估值 vol 第二天的变化
        d["grp"] = _group(meta)[d["i"]] if n in EVAL else np.full(len(d["i"]), "", dtype=object)
        D[n] = d
        del z
    dates = FB._calendar(D)
    for d in D.values():
        d["p"], d["p1"] = np.searchsorted(dates, d["date"]), np.searchsorted(dates, d["date1"])
        assert (dates[d["p"]] == d["date"]).all() and (dates[d["p1"]] == d["date1"]).all()
    first = min(int(d["date"].min()) for d in D.values())
    s_star = int(np.searchsorted(dates, first)) + FB.IS_DAYS
    starts = list(range(s_star, len(dates), FB.OOS_DAYS))
    return D, dates, starts


def _fit(D, dates, starts, mode):
    """mode = roll：第 148b 步的滚动拟合（样本内 900 天，不含另外 249 只）；post：同一个样本外窗口自己的数据（含另外 249 只，用了未来信息）。"""
    pred = {n: {m: np.full(len(D[n]["y"]), np.nan) for m in MTH} for n in ("real", "fresh", "h1617")}
    coefs = []
    for k, st in enumerate(starts):
        en = st + FB.OOS_DAYS
        if mode == "roll":
            ins = {n: (d["p1"] < st) & (d["p"] >= st - FB.IS_DAYS) & ~d["hold"] for n, d in D.items()}
        else:
            ins = {n: (d["p"] >= st) & (d["p"] < en) for n, d in D.items()}
        for ki in (0, 1):
            sel_in = {n: ins[n] & (D[n]["ki"] == ki) for n in D}
            cat = lambda col: np.concatenate([D[n][col][sel_in[n]] for n in D])
            y, x, dx = cat("y"), cat("x"), cat("dx")
            for mth, (cols, fix1) in MTH.items():
                X = np.column_stack([cat(c) * x for c in cols])
                c = FB._ols(-y - (dx * x if fix1 else 0.0), X)
                coefs.append(dict(mode=mode, window=k, start=int(dates[st]), ki=ki, method=mth, n=len(y), **{f"b_{cn}": v for cn, v in zip(cols, c)}))
                for n in pred:
                    d = D[n]
                    sel = (d["p"] >= st) & (d["p"] < en) & (d["ki"] == ki)
                    pred[n][mth][sel] = (d["dx"][sel] if fix1 else 0.0) + np.column_stack([d[cn][sel] for cn in cols]) @ c
        print(mode, "窗口", k, dates[st], flush=True)
    return pred, pd.DataFrame(coefs)


def _slope_pp(row, delta):
    """Hull–White 式 (8) 的意思：E[Δσ] = (a + b·δ + c·δ²)/(S√τ) · ΔS，所以股价跌 1% 时 vol 变 −(a + b·δ + c·δ²)/√τ × 1%（换成百分点）。"""
    a, b, c = row["b_hw0"], row["b_hw1"], row["b_hw2"]
    return -(a + b * delta + c * delta ** 2) / np.sqrt(TAU) * 0.01 * 100


def _aligned(n, D, preds):
    """对冲比例按 dl9_sb_final_{n} 的合约顺序（同 final_b.fit 的写法）；结束以后、样本外窗口以前用查表 delta。"""
    z, meta = FB.load(n)
    rm = pd.read_csv(OUTD / f"dl9_sb_final_{n}_meta.csv", dtype={"code": str, "window": str, "sample": str})
    key = lambda mm: mm["sample"] + "|" + mm["kind"] + "|" + mm["code"] + "|" + mm["window"]
    j = pd.Series(np.arange(len(meta)), index=key(meta)).loc[key(rm)].values
    d, out = D[n], {}
    for nm, v in preds.items():
        T = np.array(z["dx"], np.float64)
        good = ~np.isnan(v)
        T[d["i"][good], d["t"][good]] = v[good]
        out[nm] = T[j].astype(np.float32)
    out["查表 delta"] = np.array(z["dx"], np.float32)[j]
    return out


def _stats(x, own, c, dev):
    ok = np.isfinite(own)
    xo, oo = x[ok], own[ok] - own[ok].mean()
    return dict(n=len(x), mean=x.mean(), sd=x.std(), score=x.mean() - 1.5 * x.std(), cost=c.mean(), over_delta_pct=dev.mean() * 100,
                slope=float((oo * (xo - xo.mean())).sum() / (oo * oo).sum()))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    D, dates, starts = _data()
    print("交易日", len(dates), "样本外窗口", len(starts), "个，第一个从", dates[starts[0]], flush=True)
    P, Cf = {}, []
    for mode in ("roll", "post"):
        pred, cf = _fit(D, dates, starts, mode)
        P[mode] = pred
        Cf.append(cf)
    Cf = pd.concat(Cf, ignore_index=True)
    hw = Cf.method == "Hull-White"
    for dl in DELTAS:
        Cf.loc[hw, f"跌1%_vol变化_pp_δ{dl}"] = Cf[hw].apply(lambda r: _slope_pp(r, dl), axis=1)
    Cf.to_csv(OUT / "coef211.csv", index=False, encoding="utf-8-sig")

    # 估值 vol 实际怎么跟股价动（2021 年以后四组的合约日，每个样本外窗口）：Δvol = α + β1·r + β2·r²，r = 当天收益
    V = []
    for k, st in enumerate(starts):
        en = st + FB.OOS_DAYS
        rows = [(D[n], (D[n]["p"] >= st) & (D[n]["p"] < en) & (D[n]["grp"] != "")) for n in EVAL]
        r = np.concatenate([d["x"][m] / d["S"][m] for d, m in rows])
        dv = np.concatenate([d["dvol"][m] for d, m in rows])
        if len(r) < 1000:
            continue
        A = np.column_stack([np.ones_like(r), r, r * r])
        b, *_ = np.linalg.lstsq(A, dv, rcond=None)
        res = dv - A @ b
        r2_lin = 1 - ((dv - np.column_stack([np.ones_like(r), r]) @ np.linalg.lstsq(np.column_stack([np.ones_like(r), r]), dv, rcond=None)[0]) ** 2).sum() / ((dv - dv.mean()) ** 2).sum()
        V.append(dict(window=k, start=int(dates[st]), n=len(r), beta1=b[1], beta2=b[2], r2_all=1 - (res ** 2).sum() / ((dv - dv.mean()) ** 2).sum(), r2_linear_only=r2_lin,
                      跌1pct_pp=(b[1] * -0.01 + b[2] * 1e-4) * 100, 涨1pct_pp=(b[1] * 0.01 + b[2] * 1e-4) * 100,
                      跌5pct_pp=(b[1] * -0.05 + b[2] * 25e-4) * 100, 涨5pct_pp=(b[1] * 0.05 + b[2] * 25e-4) * 100,
                      sd_dvol_pp=dv.std() * 100))
    pd.DataFrame(V).to_csv(OUT / "volmove211.csv", index=False, encoding="utf-8-sig")

    # 自查 1：滚动版 = 第 148b 步存的对冲比例
    ck = []
    targets = {}
    for n in EVAL:
        preds = {NAME[(m, mode)]: P[mode][n][m] for mode in ("roll", "post") for m in MTH}
        targets[n] = _aligned(n, D, preds)
        with np.load(FB.OUT / f"targets_{n}.npz") as z:
            for m in MTH:
                ck.append(dict(check=f"{n}：{m} 滚动重拟合 vs 第 148b 步存的", max_abs_diff=float(np.abs(targets[n][NAME[(m, 'roll')]] - z[m]).max())))
            ck.append(dict(check=f"{n}：查表 delta vs 第 148b 步存的 check_dx", max_abs_diff=float(np.abs(targets[n]["查表 delta"] - z["check_dx"]).max())))
    print(pd.DataFrame(ck).to_string(index=False), flush=True)

    # 一步误差（论文指标）：每组的样本外合约日
    M = []
    for n in EVAL:
        d = D[n]
        ok = ~np.isnan(P["roll"][n]["Hull-White"])
        e0 = d["y"] + d["dx"] * d["x"]
        for scope, m in (("全部样本外", ok), ("2021 年以后四组", ok & (d["grp"] != ""))):
            base = (e0[m] ** 2).mean()
            for mode in ("roll", "post"):
                for mth in MTH:
                    e = d["y"] + P[mode][n][mth] * d["x"]
                    M.append(dict(set=n, scope=scope, rule=NAME[(mth, mode)], n=int(m.sum()), mshe_vs_delta_pct=((e[m] ** 2).mean() - base) / base * 100))
    pd.DataFrame(M).to_csv(OUT / "mshe211.csv", index=False, encoding="utf-8-sig")

    # 无摩擦分解（2021 年以后四组的样本外合约日）：e = 期权损益 + δ·x；g = (q − δ)·x；v = −vega·Δvol（估值 vol 变了带来的那一块）
    Q = []
    for n in EVAL:
        d = D[n]
        ok = ~np.isnan(P["roll"][n]["Hull-White"]) & (d["grp"] != "")
        e = (d["y"] + d["dx"] * d["x"])[ok]
        v = (-d["vg"] * d["dvol"])[ok]
        cid = d["i"][ok]
        u, inv = np.unique(cid, return_inverse=True)
        E, Vs = np.bincount(inv, e), np.bincount(inv, v)
        Q.append(dict(set=n, rule="（vega × vol 变化那一块）", n_days=int(ok.sum()), n_contracts=len(u), corr_daily=np.corrcoef(v, e)[0, 1], corr_contract=np.corrcoef(Vs, E)[0, 1],
                      sd_daily_e=e.std() * 1e4, sd_contract_E=E.std() * 1e4, sd_daily_part=v.std() * 1e4, sd_contract_part=Vs.std() * 1e4))
        for mode in ("roll", "post"):
            for mth in MTH:
                g = ((P[mode][n][mth] - d["dx"]) * d["x"])[ok]
                G = np.bincount(inv, g)
                Q.append(dict(set=n, rule=NAME[(mth, mode)], n_days=int(ok.sum()), n_contracts=len(u), corr_daily=np.corrcoef(g, e)[0, 1], corr_contract=np.corrcoef(G, E)[0, 1],
                              sd_daily_e=e.std() * 1e4, sd_contract_E=E.std() * 1e4, sd_daily_part=g.std() * 1e4, sd_contract_part=G.std() * 1e4,
                              mshe_daily_change_pct=(((e + g) ** 2).mean() - (e ** 2).mean()) / (e ** 2).mean() * 100,
                              sd_contract_change_bp=(E + G).std() * 1e4 - E.std() * 1e4, mean_q_minus_delta_pct=float(((P[mode][n][mth] - d["dx"])[ok]).mean() * 100)))
    pd.DataFrame(Q).to_csv(OUT / "decomp211.csv", index=False, encoding="utf-8-sig")
    del D

    # 主口径评价（只在收盘、每日调到目标；同第 148b 步 final_eval 的 B 路线：每日调到截过 2 倍 cap 的目标）
    from . import final_core as FC
    from . import final_eval as FE
    torch.set_num_threads(4)
    R = []
    for n in EVAL:
        B, meta = FC.load(f"sb_final_{n}")
        grp = _group(meta)
        own = FE.own_ret(B)
        with torch.no_grad():
            res = {"每日 delta": FC.pnl(B, "daily", main=True)}
            for nm, tg in targets[n].items():
                res[nm] = FC.pnl(dict(B, delta=torch.from_numpy(np.clip(tg, -C.DELTA_CAP, C.DELTA_CAP))), "daily", main=True)
        ck.append(dict(check=f"{n}：目标 = 查表 delta vs 每日 delta（逐份，bp）", max_abs_diff=float((res["查表 delta"]["p"] - res["每日 delta"]["p"]).abs().max()) * 1e4))
        for nm, o in res.items():
            p, c, dv = o["p"].numpy() * 1e4, o["c"].numpy() * 1e4, o["dev"].numpy()
            for gname in GROUPS:
                ix = np.where(grp == gname)[0]
                if len(ix):
                    R.append(dict(set=n, group=gname, rule=nm, **_stats(p[ix], own[ix], c[ix], dv[ix]), _p=p[ix], _own=own[ix], _c=c[ix], _dv=dv[ix]))
        del B, res
        print(n, "评价完成", flush=True)
    E = pd.DataFrame(R)
    pool = []
    for nm in E.rule.unique():
        s = E[(E.rule == nm) & E.group.isin(POOL)]
        pool.append(dict(set="合", group="711 只三组合起来", rule=nm, **_stats(np.concatenate(s._p.values), np.concatenate(s._own.values), np.concatenate(s._c.values), np.concatenate(s._dv.values))))
    E = pd.concat([E.drop(columns=["_p", "_own", "_c", "_dv"]), pd.DataFrame(pool)], ignore_index=True)
    b = E[E.rule == "每日 delta"].set_index("group")
    for col in ("mean", "sd", "score", "cost", "slope"):
        E[f"d_{col}"] = E[col].values - b.loc[E.group, col].values
    E.to_csv(OUT / "eval211.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ck).to_csv(OUT / "check211.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(ck).to_string(index=False))
    print(E[["group", "rule", "d_score", "d_mean", "d_sd", "over_delta_pct", "slope"]].round(2).to_string(index=False))


if __name__ == "__main__":
    {"run": run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
