"""第 165 步：学出来的带、学出来的 delta 平滑吗、合理吗（研究日志第 165 步；描述性，不计入试验次数）。

照 Imaki 等 2021 图 3（不交易带对对数价格，跟 Whalley–Wilmott 渐近带比）、Buehler 等 2019 图 3（学出来的持仓跟模型 delta 比）。
对象：不交易带集成 ntb_cao_ens5_v5、前馈集成 ffn_cao_ens5_v5 和各自 5 个成员（评价时的检查点）。参照：局部波动 delta δ、对称 WW 带。
状态："2021 年以后"四组真实合约的每一天；训练覆盖用去漂移真实行情（dl9_sb_realdr_train）。

S122_MODEL=lv S122_CAP=1 python -m src.final_shape run [最多份数]     # → outputs/stocks/grid711/final/shape/
S122_MODEL=lv S122_CAP=1 python -m src.final_shape figs
S122_MODEL=lv S122_CAP=1 python -m src.final_shape hw          # 第 165b 步：跟 Hull–White 回归的修正比 → vs_hullwhite.csv
S122_MODEL=lv S122_CAP=1 python -m src.final_shape report_fig  # 报告第九节的图 → final/figs/shape.png
S122_MODEL=lv S122_CAP=1 python -m src.final_shape dev_pnl     # 第 165c 步：偏离每日 delta 的持仓在各区域赚了多少 → dev_pnl.csv
"""
import sys

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_core as FC
from . import final_dh as DH
from .final_eval import OUT as FOUT, Ensemble

OUT = FOUT / "shape"
NTB = [f"ntb_cao_s{k}_v5" for k in range(5)]
FFN = [f"ffn_cao_s{k}_v5" for k in range(5)]
WW_SCALE = (FC.LAM_BAR / C.FEE_SELL) ** (1.0 / 3.0)       # final_core.pnl 的 WW 带：hs（按万 7 算的）× (平均费率 / 万 7)^{1/3}，γ = 1000
BIG = 1e6
XB = 0.02                                                 # ln(S/S0) 分箱宽
TAU = [(0.5, 1.01, "剩余 > 0.5 年"), (0.25, 0.5, "剩余 0.25–0.5 年"), (0.0, 0.25, "剩余 < 0.25 年")]
KI_LN = np.log(C.SB_KI)                               # 敲入线 75%


def _late_sets():
    """"2021 年以后"四组：sb_final_real 全部（711 只 1 月、7 月，另外 249 只 1 月，2021 起）+ sb_final_fresh 里 2021-01 起息的其余月份。"""
    out = []
    for name in ("sb_final_real", "sb_final_fresh"):
        meta = pd.read_csv(FC.OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        keep = np.ones(len(meta), bool) if name == "sb_final_real" else ((meta.kind == "其余月份") & (meta.window >= "2021-01")).values
        out.append((name, np.where(keep)[0]))
    return out


def _models():
    ntb = [DH.load_model(m, DH.best_epoch(m)) for m in NTB]
    ffn = [DH.load_model(m, DH.best_epoch(m)) for m in FFN]
    return ntb, ffn


@torch.no_grad()
def _edges(m, X, d):
    """不交易带成员的上下沿：用模型自己的 forward，昨天持仓取 ±很大，clamp 出来的就是上 / 下沿（不重写结构）。"""
    lo = m(X, torch.full_like(d, -BIG), d)
    up = m(X, torch.full_like(d, BIG), d)
    return lo, up


@torch.no_grad()
def _ffn_dev(m, X, d):
    """前馈成员"学出来的 delta"：昨天持仓 = δ 时的持仓（= δ + tanh(...)）。"""
    return m(X, d, d)


def _state_arrays(B, ntb, ffn, chunk=400000):
    """每个合约日：δ（截到 2 倍）、WW 半宽、5 个输入；5 个不交易带成员的上下沿、5 个前馈成员在昨天持仓 = δ 时的持仓。返回 (N, T) 的数组。"""
    N, T = B["S"].shape
    d = B["delta"].clamp(-C.DELTA_CAP, C.DELTA_CAP)
    F = B["F"][:, :, :5].reshape(-1, 5)
    dd = d.reshape(-1)
    lo = np.zeros((5, N * T), np.float32)
    up = np.zeros((5, N * T), np.float32)
    fq = np.zeros((5, N * T), np.float32)
    for s in range(0, N * T, chunk):
        X, x = F[s:s + chunk], dd[s:s + chunk]
        for k, m in enumerate(ntb):
            a, b = _edges(m, X, x)
            lo[k, s:s + chunk], up[k, s:s + chunk] = a.numpy(), b.numpy()
        for k, m in enumerate(ffn):
            fq[k, s:s + chunk] = _ffn_dev(m, X, x).numpy()
    r = lambda a: a.reshape(-1, N, T)
    return dict(d=d.numpy(), hw=(B["hs"] * WW_SCALE).numpy(), F=B["F"].numpy(), lo=r(lo), up=r(up), fq=r(fq),
                mask=(B["mask"] > 0).numpy(), roll=(B["roll"] > 0).numpy())


def _positions(B, ntb, ffn):
    """实际持仓（final_core.pnl，主口径，含 7 天规则、2 倍上限、涨跌停）：两个集成、WW 带、每日 delta。"""
    H = {"不交易带集成": ("net", Ensemble(ntb)), "前馈集成": ("net", Ensemble(ffn)), "对称 WW 带": ("ww", None), "每日 delta": ("daily", None)}
    with torch.no_grad():
        return {h: FC.pnl(B, k, m, main=True, ret_pos=True)["q"].numpy() for h, (k, m) in H.items()}


def _tau_lab(tau):
    out = np.full(tau.shape, "", dtype=object)
    for a, b, lab in TAU:
        out[(tau >= a) & (tau < b)] = lab
    return out


def _cells(F, mask):
    """覆盖格子：ln(S/S0) 分箱 × 剩余期限 3 档 × 已敲入。"""
    x, tau, ki = F[..., 0][mask], F[..., 1][mask], F[..., 3][mask]
    xb = np.floor(x / XB).astype(int)
    tb = np.digitize(tau, [0.25, 0.5])
    return xb, tb, (ki > 0.5).astype(int)


def coverage():
    B, _ = FC.load("sb_realdr_train")
    F, m = B["F"].numpy(), (B["mask"] > 0).numpy()
    xb, tb, ki = _cells(F, m)
    c = pd.DataFrame(dict(xb=xb, tb=tb, ki=ki)).value_counts().rename("n_train").reset_index()
    return c


def run(nmax=None):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    ntb, ffn = _models()
    cov = coverage()
    cov.to_csv(OUT / "coverage_train.csv", index=False)
    rows, sym, smooth, spread_rows, pos_rows = [], [], [], [], []
    for name, idx in _late_sets():
        if nmax:
            idx = idx[:nmax]
        B, meta = FC.load(name, idx)
        A = _state_arrays(B, ntb, ffn)
        P = _positions(B, ntb, ffn)
        m = A["mask"] & ~A["roll"]
        d, hw, F = A["d"], A["hw"], A["F"]
        lo, up, fq = A["lo"], A["up"], A["fq"]
        # 集成：真正不交易的区间 = 5 个带的交集；前馈集成的"学出来的 delta" = 5 个成员平均（昨天持仓 = δ）
        lo_e, up_e = lo.max(0), up.min(0)
        fq_e = fq.mean(0)
        xb, tb, ki = _cells(F, m)
        base = pd.DataFrame(dict(data=name, xb=xb, tb=tb, ki=ki, ln_x=F[..., 0][m], tau=F[..., 1][m], vol=F[..., 2][m], ko=F[..., 4][m],
                                 d=d[m], hw=hw[m], lo_e=lo_e[m], up_e=up_e[m], fq_e=fq_e[m]))
        for k in range(5):
            base[f"lo{k}"], base[f"up{k}"], base[f"fq{k}"] = lo[k][m], up[k][m], fq[k][m]
        for h, q in P.items():
            base[f"q_{h}"] = q[m]
        rows.append(base)
        # 沿真实路径的每日变动（相邻两天都在存续、都不是 roll 日）
        mm = m[:, 1:] & m[:, :-1]
        tv = lambda a: float(np.abs(np.diff(a, axis=1))[mm].sum())
        smooth.append(dict(data=name, days=int(mm.sum()),
                           tv_delta=tv(d), tv_ww_lo=tv(d - hw), tv_ww_up=tv(d + hw),
                           tv_ntb_lo=tv(lo_e), tv_ntb_up=tv(up_e), tv_ffn=tv(fq_e),
                           **{f"tv_ntb_lo{k}": tv(lo[k]) for k in range(5)}, **{f"tv_ntb_up{k}": tv(up[k]) for k in range(5)},
                           **{f"tv_ffn{k}": tv(fq[k]) for k in range(5)},
                           **{f"tv_q_{h}": tv(q) for h, q in P.items()}))
        print(name, len(idx), "份", int(m.sum()), "个合约日", flush=True)
    S = pd.concat(rows, ignore_index=True)
    S = S.merge(cov, on=["xb", "tb", "ki"], how="left").fillna({"n_train": 0})
    S.to_parquet(OUT / "states.parquet")
    pd.DataFrame(smooth).to_csv(OUT / "smooth_path.csv", index=False)
    summarize(S, pd.DataFrame(smooth))


def _div(a, b):
    return float(a) / float(b) if float(b) != 0 else np.nan


def _stats(S):
    """事先登记第 2–6 条的数。成员的下沿高于上沿时，模型（torch.clamp）直接取上沿，带缩成一个点：这里上下沿都等于上沿，半宽 = 0（inverted 记这种天的占比）。"""
    from scipy.stats import spearmanr
    hl, hu = S.d - S.lo_e, S.up_e - S.d                          # 集成交集带两边离 δ 的距离（可以为负：带整个在 δ 一侧）
    half = (S.up_e - S.lo_e) / 2
    off = (S.up_e + S.lo_e) / 2 - S.d
    out = dict(days=len(S), empty_band=float((S.up_e < S.lo_e).mean()),
               half_med=float(half.median()), off_med=float(off.median()), off_over_half=_div(off.median(), half.median()),
               share_off_neg=float((off < 0).mean()), share_off_pos=float((off > 0).mean()),
               rho_half_ww=float(spearmanr(half, S.hw).correlation), ratio_half_ww=float((half / S.hw).median()),
               hl_med=float(hl.median()), hu_med=float(hu.median()))
    for k in range(5):
        h_k = (S[f"up{k}"] - S[f"lo{k}"]) / 2
        o_k = (S[f"up{k}"] + S[f"lo{k}"]) / 2 - S.d
        out[f"off_over_half{k}"] = _div(o_k.median(), h_k.median())
        out[f"point{k}"] = float((h_k <= 1e-9).mean())
        out[f"share_off_neg{k}"] = float((o_k < 0).mean())
        out[f"rho_half_ww{k}"] = float(spearmanr(h_k, S.hw).correlation)
    # 种子分歧：5 个成员上下沿 / 学出来的 delta 的标准差 ÷ WW 半宽
    sp_lo = S[[f"lo{k}" for k in range(5)]].std(axis=1) / S.hw
    sp_up = S[[f"up{k}" for k in range(5)]].std(axis=1) / S.hw
    sp_f = S[[f"fq{k}" for k in range(5)]].std(axis=1) / S.hw
    out.update(spread_ntb_med=float(np.maximum(sp_lo, sp_up).median()), spread_ntb_gt1=float((np.maximum(sp_lo, sp_up) > 1).mean()),
               spread_ffn_med=float(sp_f.median()), spread_ffn_gt1=float((sp_f > 1).mean()))
    # 前馈"学出来的 delta"偏离
    fd = (S.fq_e - S.d) / S.hw
    out.update(ffn_dev_med=float(fd.median()), ffn_share_neg=float((S.fq_e < S.d).mean()))
    # 实际持仓 − δ（÷ WW 半宽）
    for h in ("不交易带集成", "前馈集成", "对称 WW 带", "每日 delta"):
        r = (S[f"q_{h}"] - S.d) / S.hw
        out[f"pos_med[{h}]"] = float(r.median())
        out[f"pos_mean[{h}]"] = float(r.mean())
        out[f"pos_share_neg[{h}]"] = float((S[f"q_{h}"] < S.d - 1e-9).mean())
        out[f"pos_share_pos[{h}]"] = float((S[f"q_{h}"] > S.d + 1e-9).mean())
    # 训练覆盖
    out.update(share_uncovered=float((S.n_train < 100).mean()),
               spread_ntb_gt1_uncovered=float((np.maximum(sp_lo, sp_up) > 1)[S.n_train < 100].mean()) if (S.n_train < 100).any() else np.nan)
    return out


def _region(S):
    S = S.assign(region=np.where(S.ki > 0, "已敲入", "没敲入"), taub=_tau_lab(S.tau.values),
                 near_ki=(np.abs(S.ln_x - KI_LN) < 0.03))
    S["xcoarse"] = (np.floor(S.ln_x / 0.05) * 0.05).round(2)
    return S


def region_table(S):
    """按区域的表（delta 单位，不除 WW 半宽）→ region_table.csv；报告第九节的表从这里读。成员上下沿的分歧取上下沿两者中较大的标准差。"""
    def row(g):
        r = {"合约日": len(g)}
        r["成员带含δ"] = np.mean([((g[f"lo{k}"] <= g.d + 1e-7) & (g[f"up{k}"] >= g.d - 1e-7)).mean() for k in range(5)])
        r["成员带整个在δ上方"] = np.mean([(g[f"lo{k}"] > g.d + 1e-7).mean() for k in range(5)])
        r["成员带整个在δ下方"] = np.mean([(g[f"up{k}"] < g.d - 1e-7).mean() for k in range(5)])
        r["5个带无交集"] = (g.up_e < g.lo_e).mean()
        r["成员上下沿分歧中位数"] = np.maximum(g[[f"lo{k}" for k in range(5)]].std(axis=1), g[[f"up{k}" for k in range(5)]].std(axis=1)).median()
        r["WW半宽中位数"] = g.hw.median()
        r["前馈成员分歧中位数"] = g[[f"fq{k}" for k in range(5)]].std(axis=1).median()
        for h, lab in (("不交易带集成", "NTB集成"), ("前馈集成", "前馈集成"), ("对称 WW 带", "WW")):
            x = g[f"q_{h}"] - g.d
            r[f"{lab} 持仓−δ 中位数"] = x.median()
            r[f"{lab} 少拿天数"] = (x < -1e-9).mean()
        r["前馈学出的δ−δ 中位数"] = (g.fq_e - g.d).median()
        return pd.Series(r)
    parts = ([("全部", S)] + [(f"{a} · {b}", g) for (a, b), g in S.groupby(["region", "taub"])]
             + [("敲入线 ±3%", S[S.near_ki]), ("离敲入线 > 3%", S[~S.near_ki])])
    T = pd.DataFrame({k: row(g) for k, g in parts}).T
    T.to_csv(OUT / "region_table.csv", encoding="utf-8-sig")
    return T


def summarize(S=None, SM=None):
    S = pd.read_parquet(OUT / "states.parquet") if S is None else S
    SM = pd.read_csv(OUT / "smooth_path.csv") if SM is None else SM
    S = _region(S)
    allst = _stats(S)
    tab = [dict(subset="全部", **allst)]
    for (reg, taub), g in S.groupby(["region", "taub"]):
        tab.append(dict(subset=f"{reg} · {taub}", **_stats(g)))
    tab.append(dict(subset="敲入线 ±3%", **_stats(S[S.near_ki])))
    tab.append(dict(subset="离敲入线 > 3%", **_stats(S[~S.near_ki])))
    T = pd.DataFrame(tab)
    T.to_csv(OUT / "summary_shape.csv", index=False, encoding="utf-8-sig")
    region_table(S)
    # 按价格分箱的中位数（形状图用）
    g = S.groupby(["region", "taub", "xb"])
    med = g[["ln_x", "d", "hw", "lo_e", "up_e", "fq_e"] + [f"{a}{k}" for a in ("lo", "up", "fq") for k in range(5)]
            + [c for c in S.columns if c.startswith("q_")]].median()
    med["n"] = g.size()
    med["n_train"] = g.n_train.first()
    med.reset_index().to_csv(OUT / "binned_shape.csv", index=False, encoding="utf-8-sig")
    # 沿真实路径的平滑
    sm = SM.sum(numeric_only=True)
    ratio = dict(ntb_lo_vs_ww=sm.tv_ntb_lo / sm.tv_ww_lo, ntb_up_vs_ww=sm.tv_ntb_up / sm.tv_ww_up, ffn_vs_delta=sm.tv_ffn / sm.tv_delta,
                 **{f"ntb_lo{k}_vs_ww": sm[f"tv_ntb_lo{k}"] / sm.tv_ww_lo for k in range(5)},
                 **{f"ntb_up{k}_vs_ww": sm[f"tv_ntb_up{k}"] / sm.tv_ww_up for k in range(5)},
                 **{f"ffn{k}_vs_delta": sm[f"tv_ffn{k}"] / sm.tv_delta for k in range(5)})
    pd.Series(ratio).to_csv(OUT / "smooth_path_ratio.csv", header=["ratio"], encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    cols = ["subset", "days", "empty_band", "half_med", "off_med", "off_over_half", "share_off_neg", "rho_half_ww", "ratio_half_ww",
            "spread_ntb_med", "spread_ntb_gt1", "spread_ffn_med", "spread_ffn_gt1", "ffn_dev_med", "ffn_share_neg", "share_uncovered"]
    print(T[cols].round(3).to_string(index=False))
    pc = ["subset"] + [c for c in T.columns if c.startswith("pos_")]
    print(T[pc].round(3).to_string(index=False))
    print(T[["subset"] + [f"off_over_half{k}" for k in range(5)] + [f"share_off_neg{k}" for k in range(5)] + [f"rho_half_ww{k}" for k in range(5)]].round(3).to_string(index=False))
    print(pd.Series(ratio).round(3).to_string())


@torch.no_grad()
def grid_curves():
    """人造网格：只改 ln(S/S0)，其余输入固定（vol = 真实状态中位数，离观察日 = 0.5），看半宽 w₀、w₁（跟 δ 无关）和前馈偏离（昨天持仓 = δ 取 0.5）。
    只在训练覆盖到（格子里 ≥ 100 个训练合约日）的地方算平滑指标；敲入线 ±3% 单独列。"""
    ntb, ffn = _models()
    S = pd.read_parquet(OUT / "states.parquet", columns=["vol", "ko"])
    vol, ko = float(S.vol.median()), 0.5
    cov = pd.read_csv(OUT / "coverage_train.csv").set_index(["xb", "tb", "ki"]).n_train
    xs = np.arange(np.log(0.6), np.log(1.10) + 1e-9, 0.005)
    rows = []
    for tau, tb in ((0.75, 2), (0.375, 1), (0.125, 0)):
        for ki in (0, 1):
            X = torch.tensor(np.stack([xs, np.full_like(xs, tau), np.full_like(xs, vol), np.full_like(xs, ki), np.full_like(xs, ko)], 1), dtype=torch.float32)
            d0 = torch.zeros(len(xs))
            for k, m in enumerate(ntb):
                lo, up = _edges(m, X, d0)                       # δ = 0 时上下沿就是 −w_l、+w_u
                for j, x in enumerate(xs):
                    rows.append(dict(net=f"ntb{k}", tau=tau, ki=ki, ln_x=x, wl=float(-lo[j]), wu=float(up[j])))
            for k, m in enumerate(ffn):
                dv = m(X, torch.full((len(xs),), 0.5), torch.full((len(xs),), 0.5)) - 0.5
                for j, x in enumerate(xs):
                    rows.append(dict(net=f"ffn{k}", tau=tau, ki=ki, ln_x=x, dev=float(dv[j])))
    G = pd.DataFrame(rows)
    G["xb"] = np.floor(G.ln_x / XB).astype(int)
    G["tb"] = G.tau.map({0.75: 2, 0.375: 1, 0.125: 0})
    G["n_train"] = [int(cov.get((a, b, c), 0)) for a, b, c in zip(G.xb, G.tb, G.ki)]
    G.to_csv(OUT / "grid_curves.csv", index=False)
    out = []
    for (net, tau, ki), g in G.groupby(["net", "tau", "ki"]):
        g = g[(g.n_train >= 100) & (np.abs(g.ln_x - KI_LN) >= 0.03)].sort_values("ln_x")
        for c in ("wl", "wu", "dev"):
            if c not in g or g[c].isna().all() or len(g) < 5:
                continue
            y = g[c].values
            dy = np.diff(y)
            rng = y.max() - y.min()
            ext = int(((np.sign(dy[1:]) * np.sign(dy[:-1])) < 0).sum())
            out.append(dict(net=net, tau=tau, ki=ki, curve=c, points=len(y), tv_over_range=float(np.abs(dy).sum() / rng) if rng > 0 else 1.0,
                            extrema=ext, lo=float(y.min()), hi=float(y.max())))
    R = pd.DataFrame(out)
    R.to_csv(OUT / "grid_roughness.csv", index=False, encoding="utf-8-sig")
    print(R.groupby(["curve", "tau", "ki"])[["tv_over_range", "extrema"]].agg(["median", "max"]).round(2).to_string())
    return G, R


def figs():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .final_figs import _font
    _font()
    M = pd.read_csv(OUT / "binned_shape.csv")
    for net, fn_ in (("ntb", "fig_band.png"), ("ffn", "fig_ffn.png")):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for i, reg in enumerate(("没敲入", "已敲入")):
            for j, (_, _, taub) in enumerate(TAU):
                ax = axes[i, j]
                g = M[(M.region == reg) & (M.taub == taub) & (M.n >= 200)].sort_values("ln_x")
                if g.empty:
                    ax.set_visible(False)
                    continue
                x = np.exp(g.ln_x)
                ax.plot(x, g.d, color="black", lw=1.2, label="局部波动 delta")
                ax.plot(x, g.d - g.hw, color="#0072B2", ls="--", lw=1, label="对称 WW 带")
                ax.plot(x, g.d + g.hw, color="#0072B2", ls="--", lw=1)
                ax.axhline(2.0, color="#D55E00", ls=":", lw=0.9, label="2 倍上限")
                if net == "ntb":
                    for k in range(5):
                        ax.plot(x, g[f"lo{k}"], color="#56B4E9", lw=0.6, alpha=0.8, label="5 个种子的下沿" if k == 0 else None)
                        ax.plot(x, g[f"up{k}"], color="#E69F00", lw=0.6, alpha=0.8, label="5 个种子的上沿" if k == 0 else None)
                    ax.plot(x, g["q_不交易带集成"], color="#D55E00", lw=1.5, label="集成的实际持仓")          # 5 个带多数天没有交集，交集线没有意义
                else:
                    for k in range(5):
                        ax.plot(x, g[f"fq{k}"], color="#CC79A7", lw=0.5, alpha=0.6)
                    ax.plot(x, g.fq_e, color="#CC79A7", lw=1.5, label="集成：学出来的 delta")
                thin = g[g.n_train < 100]
                for xv in np.exp(thin.ln_x):
                    ax.axvspan(xv * np.exp(-XB / 2), xv * np.exp(XB / 2), color="0.9", lw=0)
                ax.axvline(0.75, color="0.6", lw=0.8, ls=":")
                ax.set_title(f"{reg} · {taub}", fontsize=9)
                if i == 1:
                    ax.set_xlabel("S / S0")
                if j == 0:
                    ax.set_ylabel("持仓（delta 单位）")
        axes[0, 0].legend(fontsize=7, loc="best")
        fig.suptitle(("不交易带集成：5 个种子学出来的下沿（浅蓝细线）、上沿（橙色细线）、集成的实际持仓（粗线）vs 局部波动 delta 和对称 WW 带" if net == "ntb" else
                      "前馈集成：学出来的 delta（昨天持仓 = δ 时）vs 局部波动 delta 和对称 WW 带") +
                     "；真实合约日按价格分箱的中位数，灰底 = 训练没见过（< 100 个合约日）", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUT / fn_, dpi=150)
        plt.close(fig)
    G = pd.read_csv(OUT / "grid_curves.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
    for i, ki in enumerate((0, 1)):
        for j, tau in enumerate((0.75, 0.375, 0.125)):
            ax = axes[i, j]
            for k in range(5):
                g = G[(G.net == f"ntb{k}") & (G.ki == ki) & (G.tau == tau)].sort_values("ln_x")
                x = np.exp(g.ln_x)
                ax.plot(x, g.wu, color="#D55E00", lw=0.8, label="上沿 - δ" if k == 0 else None)
                ax.plot(x, -g.wl, color="#0072B2", lw=0.8, label="下沿 - δ" if k == 0 else None)
            thin = g[g.n_train < 100]
            for xv in np.exp(thin.ln_x):
                ax.axvspan(xv * np.exp(-0.0025), xv * np.exp(0.0025), color="0.9", lw=0)
            ax.axhline(0, color="black", lw=0.6)
            ax.axvline(0.75, color="0.6", lw=0.8, ls=":")
            ax.set_title(f"{'已敲入' if ki else '没敲入'} · 剩余 {tau:g} 年", fontsize=9)
            if not ki:
                ax.text(0.62, ax.get_ylim()[1] * 0.92, "灰底：没敲入时\n股价不会低于 75%", fontsize=7, color="#666666", va="top")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("不交易带 5 个成员的上下沿减 δ（只依赖输入，跟 δ 无关；正常的带应该下沿 < 0 < 上沿；vol 取中位数、离观察日取 0.5；灰底 = 训练没见过）", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_halfwidth_grid.png", dpi=150)
    plt.close(fig)


def report_fig(out=None, tag=None):
    """报告第九节的图（final/figs/shape.png）：已敲入、剩余 0.25–0.5 年这一档（两个网络偏离 δ 最明显的地方之一）。
    左：不交易带 5 个成员的上下沿、集成的实际持仓（真实合约日按价格分箱的中位数）；中：同一档人造网格上 5 个成员的上下沿 − δ；右：前馈学出来的 delta。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .final_figs import _font
    _font()
    M = pd.read_csv(OUT / "binned_shape.csv")
    G = pd.read_csv(OUT / "grid_curves.csv")
    g = M[(M.region == "已敲入") & (M.taub == "剩余 0.25–0.5 年") & (M.n >= 200)].sort_values("ln_x")
    x = np.exp(g.ln_x)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.0))
    for a, net in ((ax[0], "ntb"), (ax[2], "ffn")):
        a.plot(x, g.d, color="black", lw=1.3, label="局部波动 delta")
        a.plot(x, g.d - g.hw, color="#0072B2", ls="--", lw=1, label="对称 WW 带")
        a.plot(x, g.d + g.hw, color="#0072B2", ls="--", lw=1)
        if net == "ntb":
            for k in range(5):
                a.plot(x, g[f"lo{k}"], color="#56B4E9", lw=0.7, alpha=0.9, label="5 个种子的下沿" if k == 0 else None)
                a.plot(x, g[f"up{k}"], color="#E69F00", lw=0.7, alpha=0.9, label="5 个种子的上沿" if k == 0 else None)
            a.plot(x, g["q_不交易带集成"], color="#D55E00", lw=1.8, label="集成的实际持仓")
            a.set_title("不交易带：学出来的带和实际持仓", fontsize=9)
        else:
            for k in range(5):
                a.plot(x, g[f"fq{k}"], color="#CC79A7", lw=0.6, alpha=0.8, label="5 个种子" if k == 0 else None)
            a.plot(x, g.fq_e, color="#CC79A7", lw=1.8, label="集成")
            a.set_title("前馈：学出来的 delta（昨天持仓 = δ 时）", fontsize=9)
        a.axvline(0.75, color="0.6", lw=0.8, ls=":")
        a.set_xlabel("S / S0（真实合约日按价格分箱的中位数）")
        a.legend(fontsize=7, loc="lower left")
    ax[0].set_ylabel("持仓（delta 单位）")
    b = ax[1]
    for k in range(5):
        h = G[(G.net == f"ntb{k}") & (G.ki == 1) & (G.tau == 0.375)].sort_values("ln_x")
        xx = np.exp(h.ln_x)
        b.plot(xx, h.wu, color="#D55E00", lw=0.9, label="上沿 - δ" if k == 0 else None)
        b.plot(xx, -h.wl, color="#0072B2", lw=0.9, label="下沿 - δ" if k == 0 else None)
    thin = h[h.n_train < 100]
    for xv in np.exp(thin.ln_x):
        b.axvspan(xv * np.exp(-0.0025), xv * np.exp(0.0025), color="0.9", lw=0)
    b.axhline(0, color="black", lw=0.7)
    b.axvline(0.75, color="0.6", lw=0.8, ls=":")
    b.set_title("不交易带 5 个种子：上下沿 - δ（人造网格，剩余 0.375 年）", fontsize=9)
    b.set_xlabel("S / S0（vol 取中位数、离观察日 0.5；灰底 = 训练没见过）")
    b.legend(fontsize=7, loc="lower right")
    fig.suptitle((f"{tag}。" if tag else "") + "已敲入、剩余 0.25–0.5 年；虚线竖线是敲入线 75%。WW 带按构造围着 δ（下沿 < δ < 上沿）", fontsize=9)
    fig.tight_layout()
    path = out or (FOUT / "figs" / "shape.png")              # 默认（_v5，报告第九节）不变；out 给 _v6 等另存
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(path)


def dev_pnl():
    """第 165c 步：偏离每日 delta 的持仓在各个区域赚了多少（不含成本）。
    恒等式：两个对冲者不含成本的损益差 = Σ_t (q_{t−1} − q^daily_{t−1})·(S_t − S_{t−1}) − r·dt·(q_{t−1} − q^daily_{t−1})·S_{t−1}（同 final_core.pnl 的 hed 项，
    期权那一块两边一样）。按 t−1 那天的状态分区域，存每份合约每个区域的和（bp）→ dev_pnl.parquet。
    核对：711 只三组 2021–2025 起息（含 1 月起息的近 1 年一批，同主表的 42,657 份）加总，应等于主表的"不含成本的均值差"。"""
    ntb, ffn = _models()
    H = {"不交易带集成": ("net", Ensemble(ntb)), "前馈集成": ("net", Ensemble(ffn)), "对称 WW 带": ("ww", None), "每日 delta": ("daily", None)}
    REG = ["没敲入 · S/S0 ≥ 1.0", "没敲入 · S/S0 0.9–1.0", "没敲入 · S/S0 0.78–0.9", "没敲入 · 敲入线 ±3%", "已敲入 · S/S0 ≥ 1.0", "已敲入 · S/S0 0.7–1.0", "已敲入 · S/S0 < 0.7"]
    out = []
    for name, idx in _late_sets():
        B, meta = FC.load(name, idx)
        with torch.no_grad():
            Q = {h: FC.pnl(B, k, m, main=True, ret_pos=True)["q"].numpy().astype(np.float64) for h, (k, m) in H.items()}
        S = B["S"].numpy().astype(np.float64)
        mk = B["mask"].numpy() > 0
        msk = mk[:, 1:]
        F = B["F"].numpy()
        x, tau, ki = np.exp(F[:, :-1, 0]), F[:, :-1, 1], F[:, :-1, 3] > 0.5
        lx = np.log(x)
        reg = np.full(x.shape, -1, dtype=np.int8)
        reg[~ki & (x >= 1.0)] = 0
        reg[~ki & (x >= 0.9) & (x < 1.0)] = 1
        reg[~ki & (x < 0.9)] = 2
        reg[~ki & (np.abs(lx - KI_LN) < 0.03)] = 3
        reg[ki & (x >= 1.0)] = 4
        reg[ki & (x >= 0.7) & (x < 1.0)] = 5
        reg[ki & (x < 0.7)] = 6
        ne = tau < 0.25
        dS = S[:, 1:] - S[:, :-1]
        fin = C.R * FC.DT * S[:, :-1]
        from .final_eval import own_ret
        own = own_ret(B)                                                     # 报告"上涨 / 下跌"的口径：起息日到结束日的对数涨跌，≤ 0 算下跌
        base = pd.DataFrame(dict(data=name, sample=meta["sample"].astype(str).values, kind=meta.kind.values, window=meta.window.astype(str).values, own=own))
        for h in ("不交易带集成", "前馈集成", "对称 WW 带"):
            dq = Q[h][:, :-1] - Q["每日 delta"][:, :-1]
            g = (dq * dS - dq * fin) * msk
            d = base.copy()
            d["rule"] = h
            d["total"] = g.sum(1) * 1e4
            for r_, lab in enumerate(REG):
                for e_, el in ((False, ""), (True, "（< 0.25 年）")):
                    d[lab + el] = (g * ((reg == r_) & (ne == e_))).sum(1) * 1e4
            out.append(d)
        print(name, len(idx), flush=True)
    D = pd.concat(out, ignore_index=True)
    D.to_parquet(OUT / "dev_pnl.parquet")
    return D


def vs_hw():
    """第 165b 步：网络的偏离跟 Hull–White 最小方差回归的修正比（final/b/targets_{real,fresh}.npz，第 148b 步滚动拟合）。
    回归的对冲比例先截到 ±2 倍上限（评价时 final_eval 也这样截，跟 δ 的截法一致）。顺序同 states.parquet（每个数据集 mask & ~roll 的 C 顺序）。"""
    from scipy.stats import spearmanr
    cols = ["Delta-Vega-Gamma-Vanna", "Relaxed Hull-White"]
    add = {c: [] for c in cols}
    for name, idx in _late_sets():
        B, _ = FC.load(name, idx)
        m = ((B["mask"] > 0) & ~(B["roll"] > 0)).numpy()
        with np.load(FOUT / "b" / f"targets_{name.replace('sb_final_', '')}.npz") as z:
            for c in cols:
                add[c].append(np.clip(z[c][idx], -C.DELTA_CAP, C.DELTA_CAP)[m])
    S = _region(pd.read_parquet(OUT / "states.parquet", columns=["d", "ki", "tau", "ln_x", "q_不交易带集成", "fq_e", "hw"]))
    for c in cols:
        S[c] = np.concatenate(add[c])
    rows = []
    parts = ([("全部", S)] + [(f"{a} · {b}", g) for (a, b), g in S.groupby(["region", "taub"])] + [("已敲入（全部）", S[S.ki > 0])]
             + [("敲入线 ±3%", S[S.near_ki]), ("离敲入线 > 3%", S[~S.near_ki])])
    for lab, g in parts:
        r = dict(subset=lab, days=len(g), at_cap=float((g.d >= C.DELTA_CAP - 1e-6).mean()))
        f, n = g.fq_e - g.d, g["q_不交易带集成"] - g.d
        r["前馈偏离 中位数"], r["NTB集成偏离 中位数"] = float(f.median()), float(n.median())
        r["NTB集成 少拿天数"] = float((n < -1e-9).mean())
        for c, lab2 in zip(cols, ["DVGV", "RHW"]):
            h = g[c] - g.d
            r[f"{lab2} 修正 中位数"] = float(h.median())
            for other, o in (("前馈", f), ("NTB", n)):
                big = (h.abs() > 0.005) & (o.abs() > 0.005)
                r[f"{lab2}×{other} 两边都>0.005 占比"] = float(big.mean())
                r[f"{lab2}×{other} 符号一致"] = float((np.sign(h[big]) == np.sign(o[big])).mean()) if big.any() else np.nan
                r[f"{lab2}×{other} 秩相关"] = float(spearmanr(h, o).correlation)
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "vs_hullwhite.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(T.round(3).to_string(index=False))
    return T


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "hw":
        vs_hw()
    elif cmd == "report_fig":
        report_fig()
    elif cmd == "dev_pnl":
        dev_pnl()
    elif cmd == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else None)
        grid_curves()
        figs()
    elif cmd == "summary":
        summarize()
    elif cmd == "grid":
        grid_curves()
    elif cmd == "figs":
        figs()
