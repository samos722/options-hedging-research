"""第 179 步的报告：四种方法（local vol delta、对称 WW 带、Zakamouline 带、local vol 神经网络）在"每 30 分钟可以对冲一次"下的对比
（最终方案 11-11 19:48、23:48 两条的主口径：开盘 + 7 根 30 分钟线收盘 + 收盘；盘中只算手续费 + 冲击，不加半个价差，冲击按全天成交额；
网络 = 第 179 步在 30 分钟网格上重训的 _v10；只描述，不计入试验次数）。

S122_MODEL=lv S122_CAP=1 python -m src.final_four179 run [每个数据集抽几份，0 = 全部]   # 真实合约逐份损益、合约日上带的位置、示例 → p3/final_four179/
S122_MODEL=lv S122_CAP=1 python -m src.final_four179 grid                              # 人造网格上的 _v10 带、选中的 Zakamouline 带
python -m src.final_four179 tables                                                       # 成绩、判定、成本拆分、敏感性、按年份、上涨 / 下跌、训练表 → p3/final_four179/*.csv
S179_NETFAM=v2 …：网络换成别的一族（只为在 _v10 训完之前试排版；结果写到 p3/final_four179_draft/）。

两套引擎：每日 delta、每 30 分钟调到 delta、WW、Zakamouline 用第 178 步的 final_intraday178.pnl（第 178b 步的口径：价差数组置零）；
网络用 final_nn179.pnl（spread = False）。自查：两套引擎在每日 delta、WW（收盘 / 盘中）、每 30 分钟调到 delta 上逐份一样；全量时跟第 178b 步存的逐份损益一样。
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_core as FC
from .p3 import OUTD

NETFAM = os.environ.get("S179_NETFAM", "v10")
OUT = OUTD / ("final_four179" if NETFAM == "v10" else "final_four179_draft")
P178B = OUTD / "final_intraday178b"
SETS = ("sb_final_real", "sb_final_fresh")
G4 = ["711 1 月起息", "711 7 月起息", "711 其余月份", "另外 249 只 1 月起息"]
GC = "711 只三组合起来"
WW_SCALE = (FC.LAM_BAR / C.FEE_SELL) ** (1.0 / 3.0)
XB = 0.02
TAUB = [(0.5, 1.01, "剩余 > 0.5 年"), (0.25, 0.5, "剩余 0.25–0.5 年"), (0.0, 0.25, "剩余 < 0.25 年")]

BASE, D30 = "每日 delta｜收盘", "每 30 分钟调到 delta｜盘中"
WWC, WWI = "WW γ1000｜收盘", "WW γ1000｜盘中"
NETC, NETI = f"_{NETFAM} 集成｜收盘", f"_{NETFAM} 集成｜盘中"
NET2C, NET2I = "_v2 集成｜收盘", "_v2 集成｜盘中"
SENS = ("+10bp", "价差")                                       # 盘中每笔另加 10bp；加回半个价差（第 178 步口径）


def zak_gammas():
    """第 178b 步按早期样本选的 Zakamouline γ（收盘、盘中各一个；summarize 写的 select_sb.csv）。还没出来时用 γ30（第 151b 步收盘版选的），并标出来。"""
    f = P178B / "select_sb.csv"
    if f.exists():
        S = pd.read_csv(f)
        S = S[(S.family == "Zakamouline 带") & S.selected.astype(bool)]
        g = {r.version: int(r.base.replace("Zakamouline γ", "")) for r in S.itertuples()}
        if set(g) == {"收盘", "盘中"}:
            return g["收盘"], g["盘中"], True
    return 30, 30, False


def names():
    gc, gi, ok = zak_gammas()
    return dict(ZAKC=f"Zakamouline γ{gc}｜收盘", ZAKI=f"Zakamouline γ{gi}｜盘中", gc=gc, gi=gi, sel_ok=ok)


def _group(meta):
    s, k = meta["sample"].astype(str).values, meta.kind.values
    return np.where(s == "另外249", G4[3], np.where(k == "1 月起息", G4[0], np.where(k == "7 月起息", G4[1], np.where(k == "其余月份", G4[2], "其他"))))


def _sub(D, idx):
    """第 178 步 load 的结果里取一部分合约（试排版用）。"""
    it = torch.from_numpy(idx)
    out = dict(D, B=FC.sub(D["B"], it), meta=D["meta"].iloc[idx].reset_index(drop=True), I={k: v[it] for k, v in D["I"].items()},
               Z={k: v[idx] for k, v in D["Z"].items()}, idx=D["idx"][idx])
    if D.get("zak_close") is not None:
        out["zak_close"] = {k: v[idx] for k, v in D["zak_close"].items()}
    return out


def _keep(o):
    return {k: o[k].numpy().astype(np.float32) for k in ("p", "c", "c_in", "c_fee", "c_imp", "ntr", "n_in", "v_in", "v_all") if k in o}


@torch.no_grad()
def run(nsub=0):
    from . import final_intraday178 as I8
    from . import final_nn179 as FN
    from .final_eval import Ensemble, own_ret
    torch.set_num_threads(int(os.environ.get("T179R", "4")))
    OUT.mkdir(parents=True, exist_ok=True)
    nm = names()
    ZAKC, ZAKI = nm["ZAKC"], nm["ZAKI"]
    tags, mods = FN._members(NETFAM)
    assert len(mods) == 5, (NETFAM, tags)
    ens = Ensemble(mods)
    _, m2 = FN._members("v2")
    ens2 = Ensemble(m2)
    ex = json.load(open(OUTD / "final_nnreport" / "examples.json"))
    chk, shape, exs = [], [], {}
    R178 = {BASE: ("daily", {}, False), D30: ("d30", {}, True), WWC: ("ww", dict(ww_gamma=1000.0), False), WWI: ("ww", dict(ww_gamma=1000.0), True),
            ZAKC: ("zak", dict(g=nm["gc"]), False), ZAKI: ("zak", dict(g=nm["gi"]), True)}
    for name in SETS:
        t0 = time.time()
        D = I8.load("sb", name, "late", spread=True)
        if nsub:
            idx = np.unique(np.linspace(0, len(D["meta"]) - 1, nsub).astype(int))
            if name == "sb_final_real":
                idx = np.unique(np.concatenate([idx, [e["i"] for e in ex]]))
            D = _sub(D, idx)
        else:
            idx = np.arange(len(D["meta"]))
        D0 = dict(D, I=dict(D["I"], SP=torch.zeros_like(D["I"]["SP"])))
        B, I, meta = D["B"], D["I"], D["meta"]
        res = {}
        for h, (kind, prm, intra) in R178.items():
            res[h] = _keep(I8.pnl(D0, kind, prm, intra=intra))
            if intra:
                res[f"{h}#+10bp"] = _keep(I8.pnl(D0, kind, prm, intra=True, extra=0.001))
                res[f"{h}#价差"] = _keep(I8.pnl(D, kind, prm, intra=True))
            print(name, h, f"{time.time() - t0:.0f}s", flush=True)
        NETS = {NETC: (ens, dict(intra=False)), NETI: (ens, {}), NET2C: (ens2, dict(intra=False)), NET2I: (ens2, {})}
        for t_, m_ in zip(tags, mods):
            NETS[f"{t_}｜收盘"] = (m_, dict(intra=False))
            NETS[f"{t_}｜盘中"] = (m_, {})
        for h, (mdl, kw) in NETS.items():
            if h in res:                                                       # 草稿：NETFAM = v2 时跟 _v2 集成重名
                continue
            res[h] = _keep(FN.pnl_chunks(B, I, "net", mdl, spread=False, **kw))
        res[f"{NETI}#+10bp"] = _keep(FN.pnl_chunks(B, I, "net", ens, spread=False, extra=0.001))
        res[f"{NETI}#价差"] = _keep(FN.pnl_chunks(B, I, "net", ens, spread=True))
        print(name, "网络", f"{time.time() - t0:.0f}s", flush=True)
        # 自查 1：两套引擎逐份一样
        for h, rule, kw in ((BASE, "daily", dict(intra=False)), (WWC, "ww", dict(intra=False)), (WWI, "ww", {}), (D30, "d30", {})):
            o = _keep(FN.pnl_chunks(B, I, rule, None, spread=False, **kw))
            for k in ("p", "c", "c_fee", "c_imp", "ntr", "n_in"):
                chk.append(dict(set=name, check=f"两套引擎 {h} {k}（最大差；损益、成本按 bp）", value=float(np.abs(o[k] - res[h][k]).max()) * (1e4 if k.startswith(("p", "c")) else 1)))
        # 自查 2：跟第 178b 步存的逐份损益一样（全量时）
        f = P178B / f"pnl_sb_late_{name}.npz"
        if f.exists():
            z = np.load(f)
            for h in R178:
                if h in z.files:
                    chk.append(dict(set=name, check=f"{h} = 第 178b 步存的逐份损益（bp）", value=float(np.abs(z[h][idx] - res[h]["p"]).max()) * 1e4))
        own = own_ret(B)
        grp = _group(meta)
        np.savez_compressed(OUT / f"pnl_{name}.npz", own=own, grp=grp.astype(str), window=meta.window.astype(str).values, code=meta.code.astype(str).values,
                            idx=idx, **{f"{k}|{h}": v for h, o in res.items() for k, v in o.items()})
        # 合约日上的带（收盘时的状态；存续日、不含结束日和第 0 天，同第 175、177 步）和收盘持仓
        mk, rl = B["mask"].numpy() > 0, B["roll"].numpy() > 0
        ok = mk & ~rl
        ok[:, 0] = False
        d = np.clip(B["delta"].numpy(), -C.DELTA_CAP, C.DELTA_CAP)
        F = B["F"].numpy()
        zc, zh = (x.numpy() for x in I8.zak_close(D, nm["gc"]))
        P = dict(x_ln=F[..., 0][ok], tau=F[..., 1][ok], ki=F[..., 3][ok], d=d[ok], hw=(B["hs"].numpy() * WW_SCALE)[ok], zc=zc[ok], zh=zh[ok],
                 set=np.full(int(ok.sum()), SETS.index(name), dtype=np.int8))                # 0 = sb_final_real，1 = sb_final_fresh（省内存）
        pos = {}
        for h, rule, mdl, kw in ((WWC, "ww", None, dict(intra=False)), (WWI, "ww", None, {}), (NETC, "net", ens, dict(intra=False)), (NETI, "net", ens, {})):
            pos[h] = FN.pnl_chunks(B, I, rule, mdl, spread=False, ret_pos=True, **kw)["q"].numpy()
            P[f"q|{h}"] = (pos[h] - d)[ok].astype(np.float32)
        Fo, do = B["F"][torch.from_numpy(ok)], torch.from_numpy(d[ok].astype(np.float32))
        for k, mm in enumerate(mods):
            P[f"lo{k}"] = mm(Fo[:, :5], torch.full_like(do, -10.0), do).numpy() - d[ok]
            P[f"up{k}"] = mm(Fo[:, :5], torch.full_like(do, 10.0), do).numpy() - d[ok]
        shape.append(pd.DataFrame({k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in P.items()}))
        if name == "sb_final_real":
            where = {int(i): j for j, i in enumerate(idx)}
            for e in ex:
                j = where[e["i"]]
                rec = dict(S=B["S"][j].numpy(), d=d[j], hw=B["hs"][j].numpy() * WW_SCALE, zc=zc[j], zh=zh[j], ki=F[j, :, 3], mask=B["mask"][j].numpy(), roll=B["roll"][j].numpy())
                for h in pos:
                    rec[f"q|{h}"] = pos[h][j]
                Fi, di = B["F"][j], torch.from_numpy(d[j].astype(np.float32))
                for k, mm in enumerate(mods):
                    rec[f"lo{k}"] = mm(Fi[:, :5], torch.full_like(di, -10.0), di).numpy()
                    rec[f"up{k}"] = mm(Fi[:, :5], torch.full_like(di, 10.0), di).numpy()
                for h in (WWI, NETI, D30, ZAKI):
                    rec[f"nin|{h}"] = float(res[h]["n_in"][j])
                    rec[f"ntr|{h}"] = float(res[h]["ntr"][j])
                exs[e["code"]] = rec
        print(name, "完成", f"{time.time() - t0:.0f}s", flush=True)
        del D, D0, B, I, res, pos
    pd.concat(shape, ignore_index=True).to_parquet(OUT / "shape_days.parquet")
    np.savez_compressed(OUT / "examples.npz", **{f"{c}|{k}": np.asarray(v) for c, r in exs.items() for k, v in r.items()})
    json.dump(dict(netfam=NETFAM, tags=tags, nsub=nsub, **{k: v for k, v in nm.items()}), open(OUT / "run_info.json", "w"), ensure_ascii=False)
    R_ = pd.DataFrame(chk)
    R_.to_csv(OUT / "check_run.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R_.to_string(index=False))


def grid():
    """人造网格（第 175 步 grid.csv 的 _v2 那一族：同一组 S/S0、第 d 天、vol、票息）上的网络带和选中的 Zakamouline 带。"""
    from . import final_nn179 as FN
    G = pd.read_csv(OUTD / "final_nnreport" / "grid.csv")
    G = G[(G.fam == "v2") & (G.member == "theory")].copy().reset_index(drop=True)
    inp = json.load(open(OUTD / "final_nnreport" / "grid_inputs.json"))
    n = len(G)
    X = torch.tensor(np.stack([np.log(G.x.values), G.tau.values, np.full(n, inp["vol"]), G.ki.values.astype(float), (21 - G.d.values % 21) / 21.0], 1), dtype=torch.float32)
    dt = torch.tensor(G.delta.values, dtype=torch.float32)
    tags, mods = FN._members(NETFAM)
    with torch.no_grad():
        for k, mm in enumerate(mods):
            G[f"lo{k}"] = mm(X, torch.full((n,), -10.0), dt).numpy() - G.delta.values
            G[f"up{k}"] = mm(X, torch.full((n,), 10.0), dt).numpy() - G.delta.values
    nm = names()
    Z = pd.read_csv(OUTD / "final_four177" / "grid_zak.csv")
    Z = Z[Z.member == "theory"][["d", "ki", "x", "zc", "zh", "zc1k", "zh1k"]]
    G = G.merge(Z, on=["d", "ki", "x"], how="left")
    if nm["gc"] == 30:
        G["zcs"], G["zhs"] = G.zc, G.zh
    elif nm["gc"] == 1000:
        G["zcs"], G["zhs"] = G.zc1k, G.zh1k
    else:
        from . import final_four177 as F7
        from . import final_intraday178 as I8
        tab = I8._tables()
        dm, w = F7.zak_band(G.gamma.values, G.x.values, np.full(n, inp["vol"]), G.tau.values, G.ki.values > 0, G.d.values.astype(int), G.x.values,
                            np.full(n, inp["cp"]), nm["gc"], tab)
        G["zcs"], G["zhs"] = dm - G.delta.values, w
    G.to_csv(OUT / "grid.csv", index=False)
    print(G.groupby(["d", "ki"])[["hw", "zhs"] + [f"up{k}" for k in range(5)]].median().round(4).to_string())


# ───────────────────────── 表 ─────────────────────────
def _region(x_ln, tau, ki):
    tb = np.full(tau.shape, "", dtype=object)
    for a, b, lab in TAUB:
        tb[(tau >= a) & (tau < b)] = lab
    return np.where(ki > 0.5, "已敲入", "没敲入"), tb, np.floor(x_ln / XB).astype(int)


def rules_main(nm):
    return list(dict.fromkeys([BASE, D30, WWC, WWI, nm["ZAKC"], nm["ZAKI"], NETC, NETI, NET2C, NET2I]))     # 草稿（网络 = _v2）时去掉重名


def tables():
    import statsmodels.api as sm
    from . import final_mt as MT
    nm = names()
    info = json.load(open(OUT / "run_info.json"))
    assert info["gc"] == nm["gc"] and info["gi"] == nm["gi"], "选中的 Zakamouline γ 跟 run 时不一样，重跑 run"
    P = {n: dict(np.load(OUT / f"pnl_{n}.npz", allow_pickle=True)) for n in SETS}
    ruleset = sorted({k.split("|", 1)[1] for k in P[SETS[0]] if k.startswith("p|")})
    rows, ud, yrs = [], [], []
    comb = {h: {k: [] for k in ("p", "c", "c_fee", "c_imp", "c_in", "ntr", "n_in", "v_in", "v_all")} for h in ruleset}
    for g in G4:
        name = "sb_final_fresh" if g == G4[2] else "sb_final_real"
        Z = P[name]
        idx = np.where(Z["grp"] == g)[0]
        own = Z["own"][idx]
        b = Z[f"p|{BASE}"][idx].astype(np.float64) * 1e4
        cb = Z[f"c|{BASE}"][idx].astype(np.float64) * 1e4
        for h in ruleset:
            x = Z[f"p|{h}"][idx].astype(np.float64) * 1e4
            c = Z[f"c|{h}"][idx].astype(np.float64) * 1e4
            ok = np.isfinite(own)
            r = sm.OLS(x[ok], sm.add_constant(own[ok])).fit()
            va = Z[f"v_all|{h}"][idx].astype(np.float64)
            rows.append(dict(group=g, rule=h, n=len(x), mean=x.mean(), sd=x.std(), score=x.mean() - 1.5 * x.std(), d_score=(x.mean() - 1.5 * x.std()) - (b.mean() - 1.5 * b.std()),
                             cost=c.mean(), cost_fee=Z[f"c_fee|{h}"][idx].mean() * 1e4, cost_imp=Z[f"c_imp|{h}"][idx].mean() * 1e4, cost_in=Z[f"c_in|{h}"][idx].mean() * 1e4,
                             trade_days=Z[f"ntr|{h}"][idx].mean(), intra_days=Z[f"n_in|{h}"][idx].mean(),
                             intra_share=float(Z[f"v_in|{h}"][idx].sum() / max(va.sum(), 1e-12)), turnover=va.mean(),
                             imp_per_turn=float(Z[f"c_imp|{h}"][idx].sum() / max(va.sum(), 1e-12)) * 1e4,
                             cvar5=FC.cvar(x), d_cvar5=FC.cvar(x) - FC.cvar(b),
                             sav=cb.mean() - c.mean(), gross=(x.mean() - b.mean()) - (cb.mean() - c.mean()), vol=-1.5 * (x.std() - b.std()), slope=float(r.params[1])))
            for half, sel in (("上涨", own > 0), ("下跌", own <= 0)):
                ud.append(dict(group=g, rule=h, half=half, n=int(sel.sum()), d_mean=(x[sel] - b[sel]).mean()))
            if g != G4[3]:
                for k in comb[h]:
                    comb[h][k].append(Z[f"{k}|{h}"][idx].astype(np.float64))
                w = Z["window"][idx]
                yr = np.where(w == "last1y", "近 1 年", pd.Series(w).str[:4].values)
                for y in np.unique(yr):
                    s = yr == y
                    yrs.append(dict(year=y, rule=h, n=int(s.sum()), part_mean=x[s].sum(), part_sq=(x[s] ** 2).sum(), b_mean=b[s].sum(), b_sq=(b[s] ** 2).sum()))
    cat = {h: {k: np.concatenate(v) for k, v in d_.items()} for h, d_ in comb.items()}
    b, cb = cat[BASE]["p"] * 1e4, cat[BASE]["c"] * 1e4
    for h in ruleset:
        x, c = cat[h]["p"] * 1e4, cat[h]["c"] * 1e4
        rows.append(dict(group=GC, rule=h, n=len(x), mean=x.mean(), sd=x.std(), score=x.mean() - 1.5 * x.std(), d_score=(x.mean() - 1.5 * x.std()) - (b.mean() - 1.5 * b.std()),
                         cost=c.mean(), cost_fee=cat[h]["c_fee"].mean() * 1e4, cost_imp=cat[h]["c_imp"].mean() * 1e4, cost_in=cat[h]["c_in"].mean() * 1e4,
                         trade_days=cat[h]["ntr"].mean(), intra_days=cat[h]["n_in"].mean(), intra_share=float(cat[h]["v_in"].sum() / max(cat[h]["v_all"].sum(), 1e-12)),
                         turnover=cat[h]["v_all"].mean(), imp_per_turn=float(cat[h]["c_imp"].sum() / max(cat[h]["v_all"].sum(), 1e-12)) * 1e4,
                         cvar5=FC.cvar(x), d_cvar5=FC.cvar(x) - FC.cvar(b), sav=cb.mean() - c.mean(), gross=(x.mean() - b.mean()) - (cb.mean() - c.mean()), vol=-1.5 * (x.std() - b.std())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ud).to_csv(OUT / "updown.csv", index=False, encoding="utf-8-sig")
    Y = pd.DataFrame(yrs).groupby(["year", "rule"]).sum().reset_index()
    sc = lambda s, q, n: s / n - 1.5 * np.sqrt(q / n - (s / n) ** 2)
    Y["d_score"] = sc(Y.part_mean, Y.part_sq, Y.n) - sc(Y.b_mean, Y.b_sq, Y.n)
    Y[["year", "rule", "n", "d_score"]].to_csv(OUT / "years.csv", index=False, encoding="utf-8-sig")
    # 判定（第 147 步）：四组得分都赢每日 delta｜收盘；四组方向斜率 |·| 都不大于它的。另报盘中版对自己收盘版的差
    X = R[R.group != GC].set_index("group")
    bb = X[X.rule == BASE].loc[G4]
    pair = {D30: BASE, WWI: WWC, nm["ZAKI"]: nm["ZAKC"], NETI: NETC, NET2I: NET2C}
    pair.update({h: h.replace("｜盘中", "｜收盘") for h in ruleset if h.endswith("｜盘中") and h.startswith("ntb_")})
    J = []
    for h in ruleset:
        if "#" in h:
            continue
        x = X[X.rule == h].loc[G4]
        r_ = dict(rule=h, crit1=bool((x.d_score > 0).all()) if h != BASE else None, crit2=bool((x.slope.abs().values <= bb.slope.abs().values).all()) if h != BASE else None,
                  d_score=" ".join(f"{v:+.1f}" for v in x.d_score), slope=" ".join(f"{v:+.1f}" for v in x.slope))
        if h in pair:
            r0 = X[X.rule == pair[h]].loc[G4]
            r_["vs_close"] = pair[h]
            r_["d_vs_close"] = " ".join(f"{v:+.1f}" for v in (x.score.values - r0.score.values))
            r_["intra_helps"] = bool((x.score.values > r0.score.values).all())
        r_["d_vs_wwi"] = " ".join(f"{v:+.1f}" for v in (x.score.values - X[X.rule == WWI].loc[G4].score.values))
        J.append(r_)
    pd.DataFrame(J).to_csv(OUT / "judge.csv", index=False, encoding="utf-8-sig")
    # 敏感性：盘中每笔 +10bp、加回半个价差、按手取整（按手取整读 final_nn179/lots_*_ns.csv）
    S_ = []
    for h in (D30, WWI, nm["ZAKI"], NETI):
        for s_ in SENS:
            x = X[X.rule == f"{h}#{s_}"].loc[G4]
            bs = X[X.rule == BASE].loc[G4]
            S_.append(dict(rule=h, sens=s_, d_score=" ".join(f"{v:+.1f}" for v in (x.score.values - bs.score.values)), crit1=bool((x.score.values > bs.score.values).all()),
                           d_comb=float(R[(R.group == GC) & (R.rule == f"{h}#{s_}")].score.iloc[0] - R[(R.group == GC) & (R.rule == BASE)].score.iloc[0])))
    pd.DataFrame(S_).to_csv(OUT / "sens.csv", index=False, encoding="utf-8-sig")
    # 跟每日 delta 一对一的 t（同第 152 步的线性化 + Hansen 2005 studentized t；没按多重检验调整）
    mt, Xs, mon = [], [], []
    for name in SETS:
        Z = P[name]
        k711 = np.char.startswith(Z["grp"].astype(str), "711")
        meta = pd.read_csv(OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str}).iloc[np.load(OUTD / "final_intraday176" / f"intra_{name}.npz")["idx"]].reset_index(drop=True)
        meta = meta.iloc[Z["idx"]].reset_index(drop=True)
        Xs.append(np.stack([Z[f"p|{h}"] for h in [BASE] + [r for r in rules_main(nm) if r != BASE]], 1).astype(np.float64)[k711] * 1e4)
        mon.append(MT.issue_month(meta)[k711])
    Xs, mon = np.concatenate(Xs), np.concatenate(mon)
    cols = [BASE] + [r for r in rules_main(nm) if r != BASE]
    L = MT.linearize(Xs, mon)
    Lp = pd.DataFrame(L["y"], columns=cols)
    for j, h in enumerate(cols[1:], start=1):
        r_ = dict(rule=h, d_score=float(L["score"][j] - L["score"][0]), n=len(Xs), months=len(L["months"]))
        for b_ in (6, 12, 24):
            _, _, om = MT.studentized(Lp[BASE], Lp[[h]], b_)
            r_[f"t{b_}"] = float(np.sqrt(len(Lp)) * (Lp[BASE].values - Lp[h].values).mean() / om[0])
        mt.append(r_)
    pd.DataFrame(mt).to_csv(OUT / "mt.csv", index=False, encoding="utf-8-sig")
    # 合约日上的形状：Zakamouline 的判据 + 按区域 × 价格分箱的中位数
    D = pd.read_parquet(OUT / "shape_days.parquet")
    lo, up = np.stack([D[f"lo{k}"] for k in range(5)]), np.stack([D[f"up{k}"] for k in range(5)])
    rank = lambda a, b_: float(pd.Series(a).rank().corr(pd.Series(b_).rank()))
    crit = [dict(rule=WWC, inband=1.0, rho=1.0, offset=0.0, half_med=float(np.median(D.hw))),
            dict(rule=nm["ZAKC"], inband=float((np.abs(D.zc) <= D.zh + 1e-9).mean()), rho=rank(D.zh, D.hw), offset=float(np.median(np.abs(D.zc)) / np.median(D.zh)), half_med=float(np.median(D.zh)))]
    for k in range(5):
        half, mid = (up[k] - lo[k]) / 2, (up[k] + lo[k]) / 2
        crit.append(dict(rule=f"_{NETFAM} 种子 {k}", inband=float(((lo[k] <= 1e-6) & (up[k] >= -1e-6)).mean()), rho=rank(half, D.hw),
                         offset=float(np.median(np.abs(mid)) / max(np.median(half), 1e-9)), half_med=float(np.median(half))))
    ens_lo, ens_up = lo.max(0), up.min(0)
    crit.append(dict(rule=f"_{NETFAM} 集成（成员带的交集）", inband=float(((ens_lo <= 1e-6) & (ens_up >= -1e-6)).mean()), empty=float((ens_lo > ens_up + 1e-9).mean())))
    pd.DataFrame(crit).to_csv(OUT / "criteria_shape.csv", index=False, encoding="utf-8-sig")
    reg, tb, xb = _region(D.x_ln.values, D.tau.values, D.ki.values)
    D["region"], D["taub"], D["xb"] = reg, tb, xb
    D["lo_med"], D["up_med"] = np.median(lo, 0), np.median(up, 0)
    D["zlo"], D["zup"] = D.zc - D.zh, D.zc + D.zh
    cols_ = ["hw", "zlo", "zup", "lo_med", "up_med"] + [c for c in D.columns if c.startswith("q|")]
    Bn = D.groupby(["region", "taub", "xb"])[cols_].median()
    Bn["n"] = D.groupby(["region", "taub", "xb"]).size()
    Bn.reset_index().to_csv(OUT / "binned.csv", index=False, encoding="utf-8-sig")
    # 训练表（_v10：5 个种子各自的选中轮次、验证集、用时）
    from . import final_nn179 as FN
    tr = []
    for t_ in info["tags"]:
        hf = FN.CKD / f"{t_}_hist.json"
        if not hf.exists():
            continue
        h_ = json.load(open(hf))
        ep = FN.best_epoch(t_)
        v = h_["vals"][str(ep)]
        tr.append(dict(net=t_, chosen=ep, val_loss_bp=v["loss"] * 1e4, val_mean_bp=v["mean_bp"], val_sd_bp=v["sd_bp"], sec=h_["sec"], peak_mb=h_["peak_mb"],
                       **{f"val{e}": h_["vals"][e]["loss"] * 1e4 for e in h_["vals"]}))
    pd.DataFrame(tr).to_csv(OUT / "train_table.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R[R.group == GC][["rule", "d_score", "mean", "sd", "cost", "cost_fee", "cost_imp", "trade_days", "intra_share", "imp_per_turn", "sav", "gross", "vol"]].round(2).to_string(index=False))
    print(pd.DataFrame(J).to_string(index=False))
    print(pd.DataFrame(S_).to_string(index=False))
    print(pd.DataFrame(mt).round(3).to_string(index=False))
    print(pd.DataFrame(crit).round(3).to_string(index=False))
    print(pd.DataFrame(tr).round(1).to_string(index=False))


# ───────────────────────── 口径核对：各会话存的逐份损益 ─────────────────────────
# 用户 11-12 03:1x："其他两个窗口好像也在跑吧，你到时候别忘了整合最新的东西，然后你也要检查，确保口径一致，就是盘中对冲，不考虑那个什么spread"
# 办法：各来源都存了几条同样的规则（每日 delta、每 30 分钟调到 delta、WW γ1000 收盘 / 盘中），逐份跟第 178b 步比。
# WW γ1000｜盘中对价差很敏感（加不加差平均约 26bp），逐份一样就说明检查点、成本（不加价差、冲击按全天成交额）、涨跌停、7 天规则都一样。
SHARED = {BASE: ("每日 delta｜收盘", "每日 delta"), D30: ("每 30 分钟调到 delta｜盘中", "每 30 分钟调到 delta"), WWC: ("WW γ1000｜收盘", "对称 WW 带"),
          WWI: ("WW γ1000｜盘中", "WW γ1000 + 盘中")}


def _sources():
    from . import final_nn179 as FN
    out = [("第 178c 步（最小方差 delta）", OUTD / "final_mv178c", "pnl_{name}.npz"), ("第 181 步（雪球 3 个回归）", OUTD / "final_mv181", "pnl_{name}.npz"),
           ("第 179 步（网络评价，eval）", FN.OUT, "pnl_real_v2_v10_ns_{name}.npz"), ("第 179 步（A 不加价差）", FN.OUT, "pnl_real_v2_ns_{name}.npz"),
           ("本报告（final_four179 run）", OUT, "pnl_{name}.npz")]
    return out


def consistency():
    rows = []
    for name in SETS:
        ref = np.load(P178B / f"pnl_sb_late_{name}.npz")
        for src, d, pat in _sources():
            f = d / pat.format(name=name)
            if not f.exists():
                rows.append(dict(set=name, source=src, rule="—", n=0, max_diff_bp=np.nan, note="还没有输出"))
                continue
            z = np.load(f, allow_pickle=True)
            sel = z["idx"] if "idx" in z.files else None
            for h, alts in SHARED.items():
                key = next((k for k in (alts + (f"p|{h}",)) if k in z.files), None)
                if key is None:
                    continue
                x = z[key]
                y = ref[h] if sel is None else ref[h][sel]
                rows.append(dict(set=name, source=src, rule=h, n=len(x), max_diff_bp=float(np.abs(x - y).max()) * 1e4 if len(x) == len(y) else np.nan,
                                 note="" if len(x) == len(y) else f"份数不同 {len(x)} vs {len(y)}"))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "consistency.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R.to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    elif cmd == "grid":
        grid()
    elif cmd == "tables":
        tables()
    elif cmd == "consistency":
        consistency()
