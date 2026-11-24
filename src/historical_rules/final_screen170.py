"""第 170 步（研究日志第 170 步登记）：全部 65 个对冲网络 + 4 个集成，学出来的持仓 / 带合不合理。只描述。

python -m src.final_screen170 hstar     # 各训练集上一天的方差最小修正 h*（同第 169 步 optleg，h* = −斜率）
python -m src.final_screen170 run       # 2021 年以后真实合约日：每个网络的实际持仓 − δ、带、种子分歧 → p3/final_screen170/
"""
import re
import sys
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from . import final_core as FC
from .final_diag169 import XB_KI, XB_NK, _region_days, _slope
from .p3 import OUTD

OUT = OUTD / "final_screen170"
TAUB = ([0.25, 0.5], ["< 0.25 年", "0.25–0.5 年", "> 0.5 年"])


def _labels(x, tau, ki):
    tb = np.array(TAUB[1])[np.digitize(tau, TAUB[0])]
    xb = np.where(ki, pd.cut(x, XB_KI, right=False).astype(str), pd.cut(x, XB_NK, right=False).astype(str))
    return np.char.add(np.char.add(np.where(ki, "已敲入|", "没敲入|"), tb.astype(str)), np.char.add("|", xb.astype(str)))


def hstar():
    """训练集（和 2021 年以后真实）上每个区域一天的方差最小修正 h* = −（每日 delta 对冲误差对 ΔS 的斜率），不加权。"""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("sb_LVtilt_train", "sb_realdr_train", "sb_boot_train", "sb_final_real", "sb_final_fresh"):
        B, meta = FC.load(name)
        idx = None
        if name == "sb_final_fresh":
            idx = np.where(((meta.kind == "其余月份") & (meta.window.astype(str) >= "2021-01")).values)[0]
        D = _region_days(B, idx)
        del B
        D["region"] = _labels(D.x.values, D.tau.values, D.ki.values)
        for reg, g in D.groupby("region"):
            if len(g) < 500:
                continue
            rows.append(dict(data=name, region=reg, n=len(g), hstar=-_slope(g.e.values, g.dS.values)))
        print(name, "完成", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "hstar.csv", index=False, encoding="utf-8-sig")
    print(R.pivot_table(index="region", columns="data", values="hstar").round(3).to_string())


def _config(tg):
    return re.sub(r"_s\d(?=_|$)", "", tg)


def _train_set(tg):
    if re.search(r"_v6$", tg):
        return "sb_boot_train"
    if re.search(r"_(v[345][abc]?|ft)$", tg) or "ens5_v5" in tg:
        return "sb_realdr_train"
    return "sb_LVtilt_train"


def run():
    from . import final_dh as DH
    from .final_eval import Ensemble
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    tags = sorted(f.stem[: -len("_e1000")] for f in DH.OUT.glob("*_e1000.pt"))
    tags = [t_ for t_ in tags if not (t_.startswith("_") or t_.endswith("_long") or re.search(r"_sa\d?$", t_))]
    sel = lambda t_: DH.best_epoch(t_) if re.search(r"_(v[23456][abc]?|ft)$", t_) else 1000
    M = {t_: DH.load_model(t_, sel(t_)) for t_ in tags}
    for cfg in ("ntb_cao", "ffn_cao"):
        for v in ("v5", "v6"):
            M[f"{cfg}_ens5_{v}"] = Ensemble([M[f"{cfg}_s{k}_{v}"] for k in range(5)])
    print(len(M), "个网络", flush=True)
    # 状态
    sets = []
    for name in ("sb_final_real", "sb_final_fresh"):
        B, meta = FC.load(name)
        if name == "sb_final_fresh":
            idx = np.where(((meta.kind == "其余月份") & (meta.window.astype(str) >= "2021-01")).values)[0]
            B = FC.sub(B, torch.from_numpy(idx))
        m, r, F = B["mask"].numpy() > 0, B["roll"].numpy() > 0, B["F"].numpy()
        ok = m & ~r
        ok[:, 0] = False
        d = np.clip(B["delta"].numpy(), -C.DELTA_CAP, C.DELTA_CAP)
        hw = (B["hs"].numpy() * (FC.LAM_BAR / C.FEE_SELL) ** (1 / 3))[ok]
        lab = _labels(np.exp(F[..., 0][ok]), F[..., 1][ok], F[..., 3][ok] > 0.5)
        sets.append(dict(B=B, ok=ok, d=d[ok], hw=hw, lab=lab, F5=torch.from_numpy(F[ok][:, :5].copy()), dt=torch.from_numpy(d[ok].copy())))
    lab = np.concatenate([s["lab"] for s in sets])
    hw = np.concatenate([s["hw"] for s in sets])
    dd = np.concatenate([s["d"] for s in sets])
    print("合约日", len(lab), flush=True)
    regs, inv = np.unique(lab, return_inverse=True)
    def region_median(v):
        return pd.Series(v).groupby(inv).median().reindex(range(len(regs))).values
    dev, band = {}, {}
    t0 = time.time()
    with torch.no_grad():
        for h in ["每日 delta", "对称 WW 带"] + list(M):
            kind, mdl = ("daily", None) if h == "每日 delta" else ("ww", None) if h == "对称 WW 带" else ("net", M[h])
            qs = [FC.pnl(s["B"], kind, mdl, main=True, ret_pos=True)["q"].numpy()[s["ok"]] for s in sets]
            dev[h] = (np.concatenate(qs) - dd).astype(np.float32)
            if h.startswith("ntb") and "ens5" not in h:
                lo = np.concatenate([mdl(s["F5"][:, :mdl.n_feat], torch.full_like(s["dt"], -10.0), s["dt"]).numpy() for s in sets])
                up = np.concatenate([mdl(s["F5"][:, :mdl.n_feat], torch.full_like(s["dt"], 10.0), s["dt"]).numpy() for s in sets])
                band[h] = (lo.astype(np.float32), up.astype(np.float32))
            print(f"{h} 完成 {time.time() - t0:.0f}s", flush=True)
    # 区域中位数
    med = pd.DataFrame({h: region_median(v) for h, v in dev.items()}, index=regs)
    med.insert(0, "n", pd.Series(inv).value_counts().sort_index().values)
    med.to_csv(OUT / "region_median_dev.csv", encoding="utf-8-sig")
    # h*
    HS = pd.read_csv(OUT / "hstar.csv")
    hs_real = HS[HS.data.isin(["sb_final_real", "sb_final_fresh"])].groupby("region").apply(lambda g: np.average(g.hstar, weights=g.n))
    # 每个网络的指标
    from .final_eval import OUT as FO
    J = pd.read_csv(FO / "judge_late.csv").set_index("rule")
    S = pd.read_csv(FO / "summary.csv")
    sim = S[(S.conv == "主口径") & (S.data == "模拟检验集")]
    simd = sim.pivot_table(index="rule", columns=["sample", "kind"], values="score")
    lin = np.array([r.startswith("已敲入|") and r.endswith("[0.0, 0.6)") for r in regs])
    nday = med.n.values
    rows = []
    for h in dev:
        mdv = med[h].values
        row = dict(method=h, config=_config(h) if h not in ("每日 delta", "对称 WW 带") else h,
                   linear_dev=float(np.average(mdv[lin], weights=nday[lin])), abs_dev_med=float(np.median(np.abs(dev[h]))))
        for lab_, hsv in (("train", None), ("real", hs_real)):
            if lab_ == "train":
                if h in ("每日 delta", "对称 WW 带"):
                    continue
                hh = HS[HS.data == _train_set(h)].set_index("region").hstar
            else:
                hh = hsv
            hv = hh.reindex(regs).values
            use = np.isfinite(hv) & (np.abs(hv) >= 0.02) & np.isfinite(mdv)
            row[f"same_sign_{lab_}"] = float(np.average(np.sign(mdv[use]) == np.sign(hv[use]), weights=nday[use])) if use.any() else np.nan
            row[f"n_regions_{lab_}"] = int(use.sum())
        if h in band:
            lo, up = band[h]
            half = (up - lo) / 2
            mid = (up + lo) / 2
            row.update(delta_in_band=float(np.mean((lo <= dd + 1e-6) & (dd <= up + 1e-6))),
                       rho_half_ww=float(pd.Series(half).rank().corr(pd.Series(hw).rank())),
                       offset_over_half=float(np.median(np.abs(mid - dd)) / max(np.median(half), 1e-9)), half_med=float(np.median(half)))
        if h in J.index:
            j = J.loc[h]
            row.update(groups=j.d_score, crit1=bool(j.crit1_score), crit2=bool(j.crit2_direction))
        if h in simd.index:
            base = simd.loc["每日 delta"]
            row["sim_d_score"] = " ".join(f"{v:+.1f}" for v in (simd.loc[h] - base).values)
        rows.append(row)
    R = pd.DataFrame(rows)
    # 种子分歧（同一配置 ≥ 2 个单种子网络）
    for cfg, g in R[~R.method.str.contains("ens5|每日|WW")].groupby("config"):
        mem = list(g.method)
        if len(mem) < 2:
            continue
        sd = np.std(np.stack([dev[x] for x in mem]), axis=0)
        r_ = sd / np.maximum(hw, 1e-6)
        R.loc[R.config == cfg, "seed_spread_med"] = float(np.median(r_))
        R.loc[R.config == cfg, "seed_spread_gt1"] = float(np.mean(r_ > 1))
        R.loc[R.config == cfg, "n_seeds"] = len(mem)
    # 判据
    def ok(r):
        if r.method in ("每日 delta", "对称 WW 带"):
            return np.nan
        c = abs(r.linear_dev) <= 0.03 and (np.isnan(r.get("same_sign_train", np.nan)) or r.same_sign_train >= 0.6)
        if not np.isnan(r.get("seed_spread_gt1", np.nan)):
            c = c and r.seed_spread_gt1 <= 0.2
        if r.method.startswith("ntb") and "ens5" not in r.method:
            c = c and r.delta_in_band >= 0.5 and r.rho_half_ww >= 0.3 and r.offset_over_half <= 0.25
        return c
    R["reasonable"] = R.apply(ok, axis=1)
    R.to_csv(OUT / "screen.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 100)
    pd.set_option("display.max_columns", 30)
    cols = ["method", "linear_dev", "same_sign_train", "same_sign_real", "seed_spread_gt1", "delta_in_band", "rho_half_ww", "offset_over_half", "groups", "crit1", "crit2", "sim_d_score", "reasonable"]
    print(R[[c for c in cols if c in R.columns]].round(3).to_string(index=False))


def _fband_medians(h):
    """固定带宽 ±h（final_core.pnl kind = fband）在 2021 年以后真实合约日上的"持仓 − δ"按区域的中位数。"""
    out = []
    for name in ("sb_final_real", "sb_final_fresh"):
        B, meta = FC.load(name)
        if name == "sb_final_fresh":
            B = FC.sub(B, torch.from_numpy(np.where(((meta.kind == "其余月份") & (meta.window.astype(str) >= "2021-01")).values)[0]))
        ok = (B["mask"].numpy() > 0) & (B["roll"].numpy() <= 0)
        ok[:, 0] = False
        F = B["F"].numpy()
        d = np.clip(B["delta"].numpy(), -C.DELTA_CAP, C.DELTA_CAP)
        with torch.no_grad():
            q = FC.pnl(B, "fband", None, main=True, h=h, ret_pos=True)["q"].numpy()
        out.append(pd.DataFrame(dict(lab=_labels(np.exp(F[..., 0][ok]), F[..., 1][ok], F[..., 3][ok] > 0.5), dev=(q - d)[ok])))
        del B
    D = pd.concat(out, ignore_index=True)
    return D.groupby("lab").dev.median()


def figs():
    """fig_dev_vs_hstar.png：各区域"持仓 − δ"的中位数 vs 一天方差最小修正 h*（重抽样训练集、2021 年以后真实），去掉顶在 2 倍上限的格子；
    fig_band_v2.png：模拟器训的不交易带（_v2 两个种子）在真实状态上的带，跟 δ、WW 带、_v6 集成实际持仓比（按价格分箱的中位数）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import final_dh as DH
    from .final_figs import _font
    _font()
    M = pd.read_csv(OUT / "region_median_dev.csv", index_col=0)
    H = pd.read_csv(OUT / "hstar.csv")
    hp = H.pivot_table(index="region", columns="data", values="hstar")
    real = H[H.data.isin(["sb_final_real", "sb_final_fresh"])].groupby("region")[["hstar", "n"]].apply(lambda g: np.average(g.hstar, weights=g.n))
    cap = [r for r in M.index if r.startswith("没敲入|< 0.25 年") or r.startswith("没敲入|0.25–0.5 年|[0.75")]
    keep = [r for r in M.index if r not in cap and M.loc[r, "n"] >= 20000]
    lab = [r.replace("|", " ").replace("[", "S/S0 [") for r in keep]
    fb = _fband_medians(0.035).reindex(keep)                 # 核对时加的不学习对照：围着 δ 的固定带宽 ±0.035（v6 成员半宽中位数）
    y = np.arange(len(keep))
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    ser = [("h*：重抽样训练集（v6 的训练数据）", hp["sb_boot_train"].reindex(keep), "#56B4E9", "s", 46),
           ("h*：2021 年以后真实合约", real.reindex(keep), "#0072B2", "D", 40),
           ("不交易带 v6 集成：持仓 - δ", M.loc[keep, "ntb_cao_ens5_v6"], "#D55E00", "o", 52),
           ("不交易带 v5 集成：持仓 - δ", M.loc[keep, "ntb_cao_ens5_v5"], "#E69F00", "^", 44),
           ("对称 WW 带：持仓 - δ", M.loc[keep, "对称 WW 带"], "#7f7f7f", "x", 40),
           ("固定带宽 ±0.035（什么都不学）：持仓 - δ", fb, "#000000", "+", 60)]
    for i, (nm, v, col, mk, sz) in enumerate(ser):
        ax.scatter(v.values, y + (i - 2.5) * 0.12, color=col, marker=mk, s=sz, label=nm, zorder=3, linewidths=1.2)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(lab, fontsize=8)
    ax.invert_yaxis()
    ax.grid(axis="x", color="0.9")
    ax.set_xlabel("比局部波动 delta 多拿（+）/ 少拿（-），delta 单位")
    ax.set_title("学出来的偏离 vs 数据里\"一天波动最小\"的修正 h*\n（各区域中位数；去掉了顶在 2 倍上限的格子和合约日 < 2 万的格子，这两条是看了结果后定的）", fontsize=9.5)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "fig_dev_vs_hstar.png", dpi=160)
    plt.close(fig)
    # 模拟器训的带
    torch.set_num_threads(6)
    nets = {k: DH.load_model(f"ntb_cao_s{k}_v2", DH.best_epoch(f"ntb_cao_s{k}_v2")) for k in (0, 1)}
    from .final_eval import Ensemble
    ens6 = Ensemble([DH.load_model(f"ntb_cao_s{k}_v6", DH.best_epoch(f"ntb_cao_s{k}_v6")) for k in range(5)])
    rows = []
    for name in ("sb_final_real", "sb_final_fresh"):
        B, meta = FC.load(name)
        if name == "sb_final_fresh":
            B = FC.sub(B, torch.from_numpy(np.where(((meta.kind == "其余月份") & (meta.window.astype(str) >= "2021-01")).values)[0]))
        ok = (B["mask"].numpy() > 0) & (B["roll"].numpy() <= 0)
        ok[:, 0] = False
        F = B["F"].numpy()
        d = np.clip(B["delta"].numpy(), -C.DELTA_CAP, C.DELTA_CAP)
        hw = B["hs"].numpy() * (FC.LAM_BAR / C.FEE_SELL) ** (1 / 3)
        with torch.no_grad():
            q6 = FC.pnl(B, "net", ens6, main=True, ret_pos=True)["q"].numpy()
            X = torch.from_numpy(F[ok][:, :5].copy())
            dt = torch.from_numpy(d[ok].copy())
            e = {}
            for k, m in nets.items():
                e[f"lo{k}"] = m(X, torch.full_like(dt, -10.0), dt).numpy()
                e[f"up{k}"] = m(X, torch.full_like(dt, 10.0), dt).numpy()
        rows.append(pd.DataFrame(dict(lnx=F[..., 0][ok], tau=F[..., 1][ok], ki=F[..., 3][ok] > 0.5, d=d[ok], hw=hw[ok], q6=q6[ok], **e)))
        del B
    D = pd.concat(rows, ignore_index=True)
    D["xb"] = np.floor(D.lnx / 0.02).astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for a, (ki, lo_t, hi_t, ttl) in zip(ax, ((True, 0.25, 0.5, "已敲入、剩余 0.25–0.5 年"), (False, 0.5, 1.01, "没敲入、剩余 > 0.5 年"))):
        s = D[(D.ki == ki) & (D.tau >= lo_t) & (D.tau < hi_t)]
        g = s.groupby("xb").median()
        g = g[s.groupby("xb").size() >= 200]
        x = np.exp(g.lnx)
        a.plot(x, g.d, color="black", lw=1.4, label="局部波动 delta")
        a.plot(x, g.d - g.hw, color="#0072B2", ls="--", lw=1, label="对称 WW 带")
        a.plot(x, g.d + g.hw, color="#0072B2", ls="--", lw=1)
        for k, col in ((0, "#009E73"), (1, "#66c2a5")):
            a.plot(x, g[f"lo{k}"], color=col, lw=1, label=f"模拟器训的不交易带（种子 {k}）上下沿")
            a.plot(x, g[f"up{k}"], color=col, lw=1)
        a.plot(x, g.q6, color="#D55E00", lw=1.8, label="v6 不交易带集成的实际持仓")
        a.axvline(0.75, color="0.6", lw=0.8, ls=":")
        a.grid(color="0.93")
        a.set_title(ttl, fontsize=10)
        a.set_xlabel("S / S0（2021 年以后真实合约日，按价格分箱的中位数）")
    ax[0].set_ylabel("持仓（delta 单位）")
    ax[0].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("模拟器里训的不交易带：带围着 delta、跟 WW 带像（但在真实数据上不赢每日 delta）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig_band_v2.png", dpi=160)
    plt.close(fig)
    print(OUT / "fig_dev_vs_hstar.png", OUT / "fig_band_v2.png")


if __name__ == "__main__":
    {"hstar": hstar, "run": run, "figs": figs}[sys.argv[1]]()
