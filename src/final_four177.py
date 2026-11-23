"""第 177 步：四种方法的对比——local vol 神经网络（_v2 不交易带 5 种子集成）、local vol delta（每日 delta）、对称 WW 带、Zakamouline 带
（研究日志第 177 步登记；只描述，不计入试验次数）。

S122_MODEL=lv S122_CAP=1 python -m src.final_four177 run       # 真实合约：逐份损益（自查跟 final/pnl、eval_v7 对上）、合约日上带的位置、示例合约 → p3/final_four177/
S122_MODEL=lv S122_CAP=1 python -m src.final_four177 grid      # 人造网格上的 Zakamouline 带（跟第 175 步 grid.csv 同一组输入；先自查公式跟 final/rules/zak_*.npz 一样）
python -m src.final_four177 tables                             # 成绩表、判定、按年份、上涨 / 下跌、好处拆分、多重检验 → p3/final_four177/*.csv
"""
import json
import sys

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_core as FC
from .p3 import OUTD

OUT = OUTD / "final_four177"
BASE, WW, ZAK, ZAK1K, NET = "每日 delta", "对称 WW 带", "Zakamouline γ30", "Zakamouline γ1000", "不交易带 _v2 集成"
METHODS = [BASE, WW, ZAK, NET]
SETS = ("sb_final_real", "sb_final_fresh")
GROUPS = [("711 1 月起息", "sb_final_real"), ("711 7 月起息", "sb_final_real"), ("711 其余月份", "sb_final_fresh"), ("另外 249 只 1 月起息", "sb_final_real")]
WW_SCALE = (FC.LAM_BAR / C.FEE_SELL) ** (1.0 / 3.0)
XB = 0.02
TAUB = [(0.5, 1.01, "剩余 > 0.5 年"), (0.25, 0.5, "剩余 0.25–0.5 年"), (0.0, 0.25, "剩余 < 0.25 年")]


def _load(name):
    """真实合约：sb_final_real 全部；sb_final_fresh 只留 2021 年以后起息的其余月份（同第 175 步 final_nnreport._sets）。"""
    from .final_eval import zak_arrays
    B, meta = FC.load(name)
    Z = zak_arrays(name)
    if name == "sb_final_fresh":
        keep = np.where(((meta.kind == "其余月份") & (meta.window.astype(str) >= "2021-01")).values)[0]
        B = FC.sub(B, torch.from_numpy(keep))
        meta = meta.iloc[keep].reset_index(drop=True)
        Z = {k: v[keep] for k, v in Z.items()}
    else:
        keep = np.arange(len(meta))
    return B, meta, Z, keep


def _group_of(name, meta):
    s, k = meta["sample"].astype(str).values, meta.kind.values
    if name == "sb_final_fresh":
        return np.full(len(meta), "711 其余月份", dtype=object)
    return np.where(s == "另外249", "另外 249 只 1 月起息", np.where(k == "1 月起息", "711 1 月起息", np.where(k == "7 月起息", "711 7 月起息", "其他")))


def _net():
    from . import final_nnreport as NR
    from .final_eval import Ensemble
    ntb, _ = NR._models(NR.FAMD["v2"])
    return ntb, Ensemble(ntb)


@torch.no_grad()
def run():
    from .final_eval import own_ret
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    ntb, ens = _net()
    ex = json.load(open(OUTD / "final_nnreport" / "examples.json"))
    chk, shape, exs = [], [], {}
    for name in SETS:
        B, meta, Z, keep = _load(name)
        zb = lambda g: dict(B, zc=torch.from_numpy(Z[f"zc{g}"]), zh=torch.from_numpy(Z[f"zh{g}"]))
        res = {BASE: FC.pnl(B, "daily", main=True, ret_pos=True, ret_daily=True), WW: FC.pnl(B, "ww", main=True, ret_pos=True, ret_daily=True),
               ZAK: FC.pnl(zb(30), "zak", main=True, ret_pos=True, ret_daily=True), ZAK1K: FC.pnl(zb(1000), "zak", main=True),
               NET: FC.pnl(B, "net", ens, main=True, ret_pos=True, ret_daily=True)}
        ref = np.load(OUTD.parent / "final" / "pnl" / f"{name}.npz")
        for h in (BASE, WW, ZAK, ZAK1K):
            chk.append(dict(check=f"{name}：{h} vs final/pnl，逐份最大差", value=float(np.abs(res[h]["p"].numpy() - ref[h][keep]).max())))
        own = own_ret(B)
        grp = _group_of(name, meta)
        np.savez_compressed(OUT / f"pnl_{name}.npz", own=own, grp=grp.astype(str), window=meta.window.astype(str).values,
                            **{f"p|{h}": o["p"].numpy() for h, o in res.items()}, **{f"c|{h}": o["c"].numpy() for h, o in res.items()},
                            **{f"ntr|{h}": o["ntr"].numpy() for h, o in res.items()})
        # 方向斜率要的逐日损益：只存每组合计需要的量（同 final_eval._daily_slope 的合并回归）
        S, m = B["S"].numpy(), B["mask"].numpy()
        okd = (m[:, 1:] * m[:, :-1]) > 0
        dS = (S[:, 1:] - S[:, :-1])
        for g in np.unique(grp):
            ii = np.where(grp == g)[0]
            x = dS[ii][okd[ii]]
            for h, o in res.items():
                if "pd" not in o:
                    continue
                y = o["pd"].numpy()[ii][:, 1:][okd[ii]]
                xc = x - x.mean()
                chk.append(dict(check=f"slope|{name}|{g}|{h}", value=float((xc * (y - y.mean())).sum() / (xc * xc).sum())))
        # 合约日上带的位置（存续日、不含结束日和第 0 天，同第 175 步）
        mk, rl = B["mask"].numpy() > 0, B["roll"].numpy() > 0
        ok = mk & ~rl
        ok[:, 0] = False
        d = np.clip(B["delta"].numpy(), -C.DELTA_CAP, C.DELTA_CAP)
        F = B["F"].numpy()
        P = dict(x_ln=F[..., 0][ok], tau=F[..., 1][ok], ki=F[..., 3][ok], d=d[ok], hw=(B["hs"].numpy() * WW_SCALE)[ok],
                 zc=Z["zc30"][ok], zh=Z["zh30"][ok], zc1k=Z["zc1000"][ok], zh1k=Z["zh1000"][ok], set=np.full(int(ok.sum()), name))
        for h in (BASE, WW, ZAK, NET):
            P[f"q|{h}"] = res[h]["q"].numpy()[ok] - d[ok]
        Fo, do = B["F"][torch.from_numpy(ok)], torch.from_numpy(d[ok].astype(np.float32))
        for k, mm in enumerate(ntb):
            P[f"lo{k}"] = mm(Fo[:, :mm.n_feat], torch.full_like(do, -10.0), do).numpy() - d[ok]
            P[f"up{k}"] = mm(Fo[:, :mm.n_feat], torch.full_like(do, 10.0), do).numpy() - d[ok]
        shape.append(pd.DataFrame({k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in P.items()}))
        if name == "sb_final_real":
            for e in ex:
                i = e["i"]
                rec = dict(S=B["S"][i].numpy(), d=d[i], hw=(B["hs"][i].numpy() * WW_SCALE), zc=Z["zc30"][i], zh=Z["zh30"][i], ki=F[i, :, 3], mask=B["mask"][i].numpy(),
                           roll=B["roll"][i].numpy())
                for h in (BASE, WW, ZAK, NET):
                    rec[f"q|{h}"] = res[h]["q"].numpy()[i]
                Fi, di = B["F"][i], torch.from_numpy(d[i].astype(np.float32))
                for k, mm in enumerate(ntb):
                    rec[f"lo{k}"] = mm(Fi[:, :mm.n_feat], torch.full_like(di, -10.0), di).numpy()
                    rec[f"up{k}"] = mm(Fi[:, :mm.n_feat], torch.full_like(di, 10.0), di).numpy()
                exs[e["code"]] = rec
        print(name, "完成", flush=True)
        del B, res
    D = pd.concat(shape, ignore_index=True)
    D.to_parquet(OUT / "shape_days.parquet")
    np.savez_compressed(OUT / "examples.npz", **{f"{c}|{k}": v for c, r in exs.items() for k, v in r.items()})
    pd.DataFrame(chk).to_csv(OUT / "check_run.csv", index=False)
    print(pd.DataFrame(chk[:8]).to_string(index=False))


# ───────────────────────── Zakamouline 带（同 final_rulefam.zak 的公式）─────────────────────────
def zak_band(gx, S, vol, tau, ki, day, x, cp, gam, tab):
    """返回 (中心 − local vol delta 用的调过波动的 delta, 半宽)。公式逐行同 final_rulefam.zak（Zakamouline 2006 的回归式；|Γ|、按 gamma 符号调波动）。"""
    from .final_rulefam import LAM, sb_delta
    vol = np.maximum(vol, 0.05)
    Gm = np.abs(gx)
    zh = 1.08 * LAM ** 0.31 / vol ** 0.25 * (Gm / gam) ** 0.5 + LAM / (gam * S * vol ** 2 * tau)
    Kk = 6.85 * LAM ** 0.78 / vol ** 0.25 * (gam * S ** 2 * Gm) ** 0.15
    vm = np.where(gx < 0, vol * np.sqrt(np.maximum(1 - Kk, 0.25)), vol * np.sqrt(1 + Kk))
    dm = sb_delta(tab, ki, vm, day, x, cp)
    return np.clip(dm, -C.DELTA_CAP, C.DELTA_CAP), zh


def grid():
    """第 175 步人造网格（grid.csv 的 _v2 那一族：同一组 S/S0、第 d 天、vol、票息）上补 Zakamouline γ30 的带；先在真实合约日上自查公式。"""
    from . import final_b as FB
    from . import final_dh as DH
    from . import stock_pipeline as P
    DH._init_real()
    tab = P._G["tables"]["snowball"]
    # 自查：真实合约日 500 个点，跟 final/rules/zak_real.npz 比
    g, meta = FB.load("real")
    rm = pd.read_csv(OUTD / "dl9_sb_final_real_meta.csv", dtype={"code": str, "window": str, "sample": str})
    key = lambda mm: mm["sample"] + "|" + mm["kind"] + "|" + mm["code"] + "|" + mm["window"]
    pos = pd.Series(np.arange(len(rm)), index=key(rm)).loc[key(meta)].values           # FB 的第 j 份 → dl9 的第 pos[j] 份
    with np.load(OUTD.parent / "final" / "rules" / "zak_real.npz") as z:
        zc, zh = z["zc30"], z["zh30"]
    T = g["S"].shape[1]
    live = (g["mask"] > 0) & ~((g["roll"] > 0) & (np.arange(T)[None, :] > 0))
    i, t = np.where(live)
    rng = np.random.default_rng(1)
    s = rng.choice(len(i), 500, replace=False)
    i, t = i[s], t[s]
    tau = np.maximum((C.SB_T * C.DAYS - g["d"][i, t]) / C.DAYS, 1.0 / C.DAYS)
    dm, w = zak_band(g["gx"][i, t].astype(np.float64), g["S"][i, t].astype(np.float64), g["vol"][i, t].astype(np.float64), tau, g["ki"][i, t] > 0,
                     g["d"][i, t], g["x"][i, t].astype(np.float64), g["cp"][i, t].astype(np.float64), 30, tab)
    q = np.clip(g["dx"][i, t], -C.DELTA_CAP, C.DELTA_CAP)
    e1 = float(np.abs((dm - q) - zc[pos[i], t]).max())
    e2 = float(np.abs(w - zh[pos[i], t]).max())
    print("自查（500 个真实合约日）：中心偏移最大差", e1, "；半宽最大差", e2, flush=True)
    assert e1 < 1e-4 and e2 < 1e-4
    G = pd.read_csv(OUTD / "final_nnreport" / "grid.csv")
    G = G[(G.fam == "v2") & (G.member == "theory")].copy()
    inp = json.load(open(OUTD / "final_nnreport" / "grid_inputs.json"))
    n = len(G)
    for gam, tag in ((30, ""), (1000, "1k")):
        dm, w = zak_band(G.gamma.values, G.x.values, np.full(n, inp["vol"]), G.tau.values, G.ki.values > 0, G.d.values.astype(int), G.x.values,
                         np.full(n, inp["cp"]), gam, tab)
        G[f"zc{tag}"] = dm - G.delta.values
        G[f"zh{tag}"] = w
    G.to_csv(OUT / "grid_zak.csv", index=False)
    print(G.groupby(["d", "ki"])[["zc", "zh", "hw"]].median().round(4).to_string())


# ───────────────────────── 表 ─────────────────────────
def _region(x_ln, tau, ki):
    tb = np.full(tau.shape, "", dtype=object)
    for a, b, lab in TAUB:
        tb[(tau >= a) & (tau < b)] = lab
    return np.where(ki > 0.5, "已敲入", "没敲入"), tb, np.floor(x_ln / XB).astype(int)


def tables():
    import statsmodels.api as sm
    from . import final_mt as MT
    P = {n: dict(np.load(OUT / f"pnl_{n}.npz", allow_pickle=True)) for n in SETS}
    CK = pd.read_csv(OUT / "check_run.csv")
    slope = {tuple(r.check.split("|")[1:]): r.value for r in CK.itertuples() if r.check.startswith("slope|")}
    rows, ud, yrs = [], [], []
    comb = {h: [] for h in METHODS + [ZAK1K]}
    combc = {h: [] for h in METHODS + [ZAK1K]}
    combn = {h: [] for h in METHODS + [ZAK1K]}
    for g, name in GROUPS:
        Z = P[name]
        idx = np.where(Z["grp"] == g)[0]
        own = Z["own"][idx]
        b = Z[f"p|{BASE}"][idx].astype(np.float64) * 1e4
        cb = Z[f"c|{BASE}"][idx].astype(np.float64) * 1e4
        for h in METHODS + [ZAK1K]:
            x = Z[f"p|{h}"][idx].astype(np.float64) * 1e4
            c = Z[f"c|{h}"][idx].astype(np.float64) * 1e4
            ok = np.isfinite(own)
            r = sm.OLS(x[ok], sm.add_constant(own[ok])).fit()
            rows.append(dict(group=g, rule=h, n=len(x), mean=x.mean(), sd=x.std(), score=x.mean() - 1.5 * x.std(), d_score=(x.mean() - 1.5 * x.std()) - (b.mean() - 1.5 * b.std()),
                             cost=c.mean(), trade_days=Z[f"ntr|{h}"][idx].mean(), cvar5=FC.cvar(x), d_cvar5=FC.cvar(x) - FC.cvar(b),
                             sav=cb.mean() - c.mean(), gross=(x.mean() - b.mean()) - (cb.mean() - c.mean()), vol=-1.5 * (x.std() - b.std()),
                             slope=float(r.params[1]), slope_daily=slope.get((name, g, h), np.nan)))
            for half, sel in (("上涨", own > 0), ("下跌", own <= 0)):
                ud.append(dict(group=g, rule=h, half=half, n=int(sel.sum()), d_mean=(x[sel] - b[sel]).mean()))
            if g.startswith("711"):
                comb[h].append(x)
                combc[h].append(c)
                combn[h].append(Z[f"ntr|{h}"][idx])
                w = Z["window"][idx]
                yr = np.where(w == "last1y", "近 1 年", pd.Series(w).str[:4].values)
                for y in np.unique(yr):
                    s = yr == y
                    yrs.append(dict(year=y, rule=h, n=int(s.sum()), part_mean=x[s].sum(), part_sq=(x[s] ** 2).sum(), b_mean=b[s].sum(), b_sq=(b[s] ** 2).sum()))
    b = np.concatenate(comb[BASE])
    cb = np.concatenate(combc[BASE])
    for h in METHODS + [ZAK1K]:
        x, c = np.concatenate(comb[h]), np.concatenate(combc[h])
        rows.append(dict(group="711 只三组合起来", rule=h, n=len(x), mean=x.mean(), sd=x.std(), score=x.mean() - 1.5 * x.std(), d_score=(x.mean() - 1.5 * x.std()) - (b.mean() - 1.5 * b.std()),
                         cost=c.mean(), trade_days=np.concatenate(combn[h]).mean(), cvar5=FC.cvar(x), d_cvar5=FC.cvar(x) - FC.cvar(b),
                         sav=cb.mean() - c.mean(), gross=(x.mean() - b.mean()) - (cb.mean() - c.mean()), vol=-1.5 * (x.std() - b.std())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ud).to_csv(OUT / "updown.csv", index=False, encoding="utf-8-sig")
    Y = pd.DataFrame(yrs).groupby(["year", "rule"]).sum().reset_index()
    sc = lambda s, q, n: s / n - 1.5 * np.sqrt(q / n - (s / n) ** 2)
    Y["d_score"] = sc(Y.part_mean, Y.part_sq, Y.n) - sc(Y.b_mean, Y.b_sq, Y.n)
    Y[["year", "rule", "n", "d_score"]].to_csv(OUT / "years.csv", index=False, encoding="utf-8-sig")
    # 判定（第 147 步）：四组得分都赢；四组方向斜率 |·| 都不大于每日 delta 的（斜率 = 每份合约损益对自身对数涨跌的回归，同 final_eval）
    J = []
    for h in METHODS + [ZAK1K]:
        x = R[(R.rule == h) & (R.group != "711 只三组合起来")].set_index("group").loc[[g for g, _ in GROUPS]]
        bb = R[(R.rule == BASE) & (R.group != "711 只三组合起来")].set_index("group").loc[[g for g, _ in GROUPS]]
        J.append(dict(rule=h, crit1=bool((x.d_score > 0).all()) if h != BASE else None, crit2=bool((x.slope.abs().values <= bb.slope.abs().values).all()) if h != BASE else None,
                      d_score=" ".join(f"{v:+.1f}" for v in x.d_score), slope=" ".join(f"{v:+.1f}" for v in x.slope)))
    pd.DataFrame(J).to_csv(OUT / "judge.csv", index=False, encoding="utf-8-sig")
    # 多重检验：第 152b 步的结果（网络集成不在全集里，另算它跟每日 delta 的 t，没按多重检验调整）
    M = MT.OUT / "mt152b"
    S = pd.read_csv(M / "scores.csv").set_index("method")
    st = {b_: pd.read_csv(M / f"stepm_l{b_}.csv").set_index("method") for b_ in (12, 6, 24)}
    sd = pd.read_csv(M / "stepm_direct_l24.csv").set_index("method")
    mc = pd.read_csv(M / "mcs_l12.csv").set_index("method")
    mt = []
    for h in (WW, ZAK, ZAK1K, "ntb_cao_s0_v2", "ntb_cao_s1_v2"):
        mt.append(dict(rule=h, d_score=S.loc[h, "d_score"], t12=S.loc[h, "t_l12"], t6=S.loc[h, "t_l6"], t24=S.loc[h, "t_l24"], stepm12=bool(st[12].loc[h, "superior"]),
                       stepm6=bool(st[6].loc[h, "superior"]), stepm24_direct=bool(sd.loc[h, "superior"]), mcs_R=bool(mc.loc[h, "in_R"]), p_R=mc.loc[h, "p_R"], adjusted=True))
    # 网络集成：跟每日 delta 一对一（同第 152 步的线性化 + Hansen 2005 studentized t）
    X, mon = [], []
    for name in SETS:
        Z = P[name]
        meta = pd.read_csv(OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        X.append(np.stack([Z[f"p|{BASE}"], Z[f"p|{NET}"]], 1).astype(np.float64)[np.char.startswith(Z["grp"].astype(str), "711")] * 1e4)
        if name == "sb_final_fresh":
            meta = meta[((meta.kind == "其余月份") & (meta.window.astype(str) >= "2021-01")).values].reset_index(drop=True)
        mo = MT.issue_month(meta)
        mon.append(mo[np.char.startswith(Z["grp"].astype(str), "711")])
    X, mon = np.concatenate(X), np.concatenate(mon)
    L = MT.linearize(X, mon)
    Lp = pd.DataFrame(L["y"], columns=[BASE, NET])
    r = dict(rule=NET, d_score=float(L["score"][1] - L["score"][0]), adjusted=False, n=len(X), months=len(L["months"]))
    for b_ in (12, 6, 24):
        _, _, om = MT.studentized(Lp[BASE], Lp[[NET]], b_)
        r[f"t{b_}"] = float(np.sqrt(len(Lp)) * (Lp[BASE].values - Lp[NET].values).mean() / om[0])
    mt.append(r)
    pd.DataFrame(mt).to_csv(OUT / "mt.csv", index=False, encoding="utf-8-sig")
    # 合约日上的形状：判据 + 按区域 × 价格分箱的中位数
    D = pd.read_parquet(OUT / "shape_days.parquet")
    mem = [k for k in range(5)]
    lo, up = np.stack([D[f"lo{k}"] for k in mem]), np.stack([D[f"up{k}"] for k in mem])
    crit = []
    rank = lambda a, b_: float(pd.Series(a).rank().corr(pd.Series(b_).rank()))
    crit.append(dict(rule=WW, inband=1.0, rho=1.0, offset=0.0, half_med=float(np.median(D.hw)), note="按构造"))
    for tag, zc_, zh_ in (("Zakamouline γ30", D.zc, D.zh), ("Zakamouline γ1000", D.zc1k, D.zh1k)):
        crit.append(dict(rule=tag, inband=float((np.abs(zc_) <= zh_ + 1e-9).mean()), rho=rank(zh_, D.hw), offset=float(np.median(np.abs(zc_)) / np.median(zh_)), half_med=float(np.median(zh_))))
    for k in mem:
        half, mid = (up[k] - lo[k]) / 2, (up[k] + lo[k]) / 2
        crit.append(dict(rule=f"_v2 种子 {k}", inband=float(((lo[k] <= 1e-6) & (up[k] >= -1e-6)).mean()), rho=rank(half, D.hw), offset=float(np.median(np.abs(mid)) / max(np.median(half), 1e-9)),
                         half_med=float(np.median(half))))
    pd.DataFrame(crit).to_csv(OUT / "criteria.csv", index=False, encoding="utf-8-sig")
    reg, tb, xb = _region(D.x_ln.values, D.tau.values, D.ki.values)
    D["region"], D["taub"], D["xb"] = reg, tb, xb
    D["lo_med"], D["up_med"] = np.median(lo, 0), np.median(up, 0)
    D["zlo"], D["zup"] = D.zc - D.zh, D.zc + D.zh
    cols = ["hw", "zlo", "zup", "lo_med", "up_med"] + [c for c in D.columns if c.startswith("q|")]
    Bn = D.groupby(["region", "taub", "xb"])[cols].median()
    Bn["n"] = D.groupby(["region", "taub", "xb"]).size()
    Bn.reset_index().to_csv(OUT / "binned.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(R[R.group == "711 只三组合起来"][["rule", "d_score", "mean", "sd", "cost", "trade_days", "sav", "gross", "vol", "d_cvar5"]].round(2).to_string(index=False))
    print(pd.DataFrame(J).to_string(index=False))
    print(pd.DataFrame(mt).round(3).to_string(index=False))
    print(pd.DataFrame(crit).round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "grid": grid, "tables": tables}[sys.argv[1]]()
