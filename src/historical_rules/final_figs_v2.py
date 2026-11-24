"""详细版报告（report/build_final_report_v2.py）的图 → outputs/stocks/grid711/final/figs_v2/。只读已有的输出，不跑新的对冲。

S122_MODEL=lv S122_CAP=1 python -m src.final_figs_v2 [图名 ...]     # 不给图名就全画
数据：final/summary.csv、table_main.csv、pnl/*.npz（每份合约的损益）、mt/、robust/、c/、shape/（第 165 步）、p3/final_dh/*_hist.json（训练记录）、
p3/dl9_sb_final_*（真实路径）、final/b/（回归的对冲比例、日期）。
"""
import json
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch

from . import config as C
from . import final_core as FC
from .final_eval import OUT
from .final_figs import INK, MUTED, GRID, OI, _font

FIG = OUT / "figs_v2"
DH = OUT.parent / "p3" / "final_dh"
BASE = "每日 delta"
ENS_N, ENS_F = "ntb_cao_ens5_v5", "ffn_cao_ens5_v5"
G4 = [("sb_final_real", "711", "1 月起息", "A：711 只 1 月起息"), ("sb_final_real", "711", "7 月起息", "B：711 只 7 月起息"),
      ("sb_final_real", "另外249", "1 月起息", "C：另外 249 只 1 月起息"), ("sb_final_fresh", "711", "其余月份（2021 起）", "D：711 只其余月份")]
GRP3 = {"711 1 月起息": "A 组", "711 7 月起息": "B 组", "另外249 1 月起息": "C 组"}
NAME = {BASE: "每日 delta", "对称 WW 带": "对称 WW 带", "LMKW 带 + 有限速度": "LMKW 带", ENS_N: "不交易带网络（集成）", ENS_F: "前馈网络（集成）",
        "B Delta-Vega-Gamma-Vanna": "回归 DVGV", "B Relaxed Hull-White": "回归 Relaxed HW", "B HedgeNet-3": "HedgeNet-3", "每日 BS delta": "每日 BS delta",
        "每 2 天": "每 2 天", "固定带宽 H0.03": "固定带宽 H0.03", "Zakamouline γ30": "Zakamouline γ30", "HAR 波动 delta + WW 带": "HAR + WW 带",
        "ntb_cao_s2_v5": "不交易带（种子 2）", "WW γ300": "WW γ300"}
COL = {BASE: INK, "对称 WW 带": OI["blue"], "LMKW 带 + 有限速度": OI["verm"], ENS_N: OI["orange"], ENS_F: OI["purple"],
       "B Delta-Vega-Gamma-Vanna": OI["green"], "B Relaxed Hull-White": OI["sky"], "每日 BS delta": OI["grey"]}


VER = {"": "第 1 版·模拟器", "_v2": "第 2 版·模拟器", "_v3": "第 3 版·去漂移真实", "_v4": "第 4 版·再加权一次", "_v5": "第 5 版",
       "_v5a": "第 5 版·学习率 3e-4", "_v5b": "第 5 版·学习率 3e-3", "_v5c": "第 5 版·宽度 64", "_ft": "预训练 + 微调", "_v6": "第 6 版·重抽样真实"}
NAME2 = {"WW 带 + MMS 速度": "WW 带 + Moreau 等的速度", "LMKW 带，调到带边": "LMKW 带（直接调到带边）"}


def nm(m):
    """方法的中文名；网络的标签（如 ntb_cao_s1_ft）拆成"不交易带（种子 1，预训练 + 微调）"。"""
    if m in NAME:
        return NAME[m]
    if m in NAME2:
        return NAME2[m]
    if re.match(r"^(LMKW η|WW γ)\d+$", m):
        return m.replace("LMKW η", "LMKW 带（η = ").replace("WW γ", "WW 带（γ = ") + "）"
    r = re.match(r"^(ntb|ffn|lstm|ddpg6?)_(cao[\d.]*|ent[\d.]*)_(s\d|ens5)(_v\d[abc]?|_ft)?(（第 1000 轮）)?$", m)
    if not r:
        return m
    kind = {"ntb": "不交易带", "ffn": "前馈", "lstm": "LSTM", "ddpg": "DDPG", "ddpg6": "DDPG（6 输入）"}[r.group(1)]
    seed = "5 种子集成" if r.group(3) == "ens5" else f"种子 {r.group(3)[1]}"
    loss = "" if r.group(2) == "cao" else f"，损失 {r.group(2)}"
    ep = "，第 1000 轮" if r.group(5) else ""
    return f"{kind}（{seed}，{VER.get(r.group(4) or '', r.group(4) or '')}{loss}{ep}）"


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(FIG / name, flush=True)


def _ax(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def _summary():
    """同 final_table：几份汇总合起来（主表、LMKW、BS delta、规则族、HAR），同一个 (set, sample, kind, rule, conv, data) 只留一行。"""
    from .final_table import SUMMARIES
    parts = []
    for f in SUMMARIES + ("b/summary_b.csv",):
        if (OUT / f).exists():
            d = pd.read_csv(OUT / f)
            for c, v in (("conv", "主口径"), ("data", "真实")):
                if c not in d:
                    d[c] = v
            parts.append(d)
    s = pd.concat(parts, ignore_index=True)
    s["sample"] = s["sample"].astype(str)
    s = s.drop_duplicates(["set", "sample", "kind", "rule", "conv", "data"])
    return s[(s.conv == "主口径")]


def group_dscore(rules, data="真实"):
    """每组得分差（方法 - 每日 delta），groups = G4（"2021 年以后"四组）。"""
    s = _summary()
    s = s[s.data == data]
    out = {}
    for st, smp, knd, lab in G4:
        g = s[(s.set == st) & (s["sample"].astype(str) == smp) & (s.kind == knd)].set_index("rule")
        if BASE not in g.index:
            continue
        out[lab] = {r: float(g.loc[r, "score"] - g.loc[BASE, "score"]) if r in g.index else np.nan for r in rules}
    return pd.DataFrame(out)


def _pnl711():
    """711 只三组（1 月、7 月起息 2021–2025 + 近 1 年；其余月份 2021–2025）的每份合约损益（bp），按主表口径。"""
    parts = []
    for name in ("sb_final_real", "sb_final_fresh"):
        meta = pd.read_csv(FC.OUTD / f"dl9_{name}_meta.csv", dtype={"code": str, "window": str, "sample": str})
        z = dict(np.load(OUT / "pnl" / f"{name}.npz"))
        w = meta.window
        keep = (meta["sample"] == "711") & ((w == "last1y") | ((w.str[:4] >= "2021") & (w.str[:4] <= "2025")))
        if name == "sb_final_fresh":
            keep &= meta.kind == "其余月份"
        d = pd.DataFrame({k: v[keep.values] * 1e4 for k, v in z.items()})
        d["year"] = np.where(w[keep] == "last1y", "近 1 年", w[keep].str[:4]).astype(str)
        d["kind"] = meta.kind[keep].values
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def _score(x):
    return float(x.mean() - 1.5 * x.std(ddof=1))


# ───────────────────────── 第一部分：雪球、对冲、评价 ─────────────────────────
def _real(name="sb_final_real"):
    B, meta = FC.load(name)
    g = np.load(OUT / "b" / f"greeks_{name.replace('sb_final_', '')}.npz", allow_pickle=True)
    gm = pd.read_csv(OUT / "b" / f"greeks_{name.replace('sb_final_', '')}_meta.csv", dtype=str)
    key = ["sample", "kind", "code", "window"]
    pos = pd.Series(np.arange(len(gm)), index=pd.MultiIndex.from_frame(gm[key]))
    row = pos.reindex(pd.MultiIndex.from_frame(meta[key].astype(str))).values          # greeks 文件的行顺序跟 dl9 不一样，按合约对上
    assert not np.isnan(row.astype(float)).any()
    d = g["date"][row.astype(int)]
    Sg = g["S"][row.astype(int)]
    mk = B["mask"].numpy() > 0
    assert np.nanmax(np.abs(np.where(mk, Sg[:, :mk.shape[1]] - B["S"].numpy(), 0))) < 1e-4      # 对上以后股价逐日一致
    return B, meta, d


def _dt(x):
    return pd.to_datetime(pd.Series(np.asarray(x).astype(np.int64).astype(str)), format="%Y%m%d", errors="coerce")


def _end(roll, n):
    """合约结束日：起息日以后第一个 roll > 0 的日子（敲出或到期），没有就是最后一个存续日。"""
    r = np.where(roll[1:n] > 0)[0]
    return int(r[0] + 1) if len(r) else n - 1


def fig_paths():
    """三份真实合约的三种结局：提前敲出、一年都没敲入没敲出、敲入后到期低于期初价。"""
    _font()
    B, meta, dates = _real()
    S, m, F = B["S"].numpy(), B["mask"].numpy() > 0, B["F"].numpy()
    ki = (F[:, :, 3] > 0.5) & m
    n = m.sum(1)
    last = np.array([S[i, n[i] - 1] for i in range(len(S))])
    sel = (meta["sample"] == "711") & (meta.kind == "1 月起息") & (meta.window.isin(["2021", "2022", "2023"]))
    cand = {
        "提前敲出": np.where(sel & (meta.end == "KO") & (n > 60) & (n < 130) & ~ki.any(1))[0],
        "一年没敲入、没敲出": np.where(sel & (meta.end == "MAT") & ~ki.any(1))[0],
        "敲入，到期低于期初价": np.where(sel & (meta.end == "MAT") & ki.any(1) & (last < 0.85) & (last > 0.6))[0],
    }
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    roll = B["roll"].numpy()
    for a, (lab, idx) in zip(ax, cand.items()):
        i = int(idx[len(idx) // 2])
        e = _end(roll[i], n[i])
        t = np.arange(e + 1)
        a.plot(t, S[i, :e + 1], color=INK, lw=1.2)
        obs = np.where(np.diff(F[i, :e + 1, 4]) > 0)[0] + 1                # "离下一个观察日"跳回 1 个月的那天 = 观察日（前一天是 1 天）
        a.plot(obs, S[i, obs], "o", ms=3.5, color=OI["blue"], label="每月敲出观察日")
        a.axhline(1.0, color=OI["blue"], ls="--", lw=1, label="敲出线 100%")
        a.axhline(0.75, color=OI["verm"], ls="--", lw=1, label="敲入线 75%（每天看）")
        kt = np.where(ki[i, :e + 1])[0]
        if len(kt):
            a.plot(kt[0], S[i, kt[0]], "x", ms=8, color=OI["verm"], mew=2)
            a.annotate("这天敲入", (kt[0], S[i, kt[0]]), textcoords="offset points", xytext=(6, -14), fontsize=8, color=OI["verm"])
        d0 = _dt(dates[i, :1]).iloc[0].strftime("%Y-%m-%d")
        if lab == "提前敲出":
            a.annotate("这天敲出", (e, S[i, e]), textcoords="offset points", xytext=(-40, 8), fontsize=8, color=OI["blue"])
        a.set_title(f"{lab}（{meta.code[i]}，{d0} 起息）", fontsize=9)
        a.set_xlabel("起息后的交易日")
        _ax(a)
    ax[0].set_ylabel("股价 ÷ 期初价")
    ax[0].legend(fontsize=7, loc="lower left")
    _save(fig, "paths.png")


def fig_example():
    """一份敲入的真实合约：每日 delta、对称 WW 带、不交易带集成每天拿多少股，累计成交量和累计对冲损益。"""
    _font()
    from .final_shape import _models
    from .final_eval import Ensemble
    B, meta, dates = _real()
    S, m, F = B["S"].numpy(), B["mask"].numpy() > 0, B["F"].numpy()
    n = m.sum(1)
    ki = ((F[:, :, 3] > 0.5) & m).any(1)
    last = np.array([S[i, n[i] - 1] for i in range(len(S))])
    sel = np.where((meta["sample"] == "711") & (meta.kind == "1 月起息") & (meta.window == "2023") & (meta.end == "MAT") & ki & (last > 0.7) & (last < 0.95))[0]
    i = int(sel[len(sel) // 2])
    Bi = FC.sub(B, torch.tensor([i]))
    ntb, ffn = _models()
    H = {"每日 delta": ("daily", None), "对称 WW 带": ("ww", None), "不交易带网络（集成）": ("net", Ensemble(ntb))}
    with torch.no_grad():
        R = {h: FC.pnl(Bi, k, mm, main=True, ret_pos=True, ret_daily=True) for h, (k, mm) in H.items()}
    T = _end(Bi["roll"].numpy()[0], int(n[i])) + 1
    t = _dt(dates[i, :T]).values
    d = Bi["delta"].numpy()[0, :T].clip(-C.DELTA_CAP, C.DELTA_CAP)
    h = Bi["hs"].numpy()[0, :T] * FC.WW_SCALE if hasattr(FC, "WW_SCALE") else Bi["hs"].numpy()[0, :T] * (FC.LAM_BAR / C.FEE_SELL) ** (1 / 3)
    fig, ax = plt.subplots(4, 1, figsize=(11, 10.5), sharex=True, gridspec_kw=dict(height_ratios=[1.1, 1.6, 0.9, 0.9]))
    ax[0].plot(t, S[i, :T], color=INK, lw=1.2)
    obs = np.where(np.diff(Bi["F"].numpy()[0, :T, 4]) > 0)[0] + 1
    ax[0].plot(t[obs], S[i, obs], "o", ms=3.5, color=OI["blue"], label="每月敲出观察日（敲入以后，到观察日收盘 ≥ 期初价才敲出）")
    ax[0].legend(fontsize=7.5, loc="lower right")
    ax[0].axhline(1.0, color=OI["blue"], ls="--", lw=1)
    ax[0].axhline(0.75, color=OI["verm"], ls="--", lw=1)
    ax[0].set_ylabel("股价 ÷ 期初价")
    ax[0].set_title(f"一份真实合约（{meta.code[i]}，{pd.Timestamp(t[0]):%Y-%m-%d} 起息，敲入后到期）", fontsize=10)
    ax[1].fill_between(t, d - h, d + h, color=OI["blue"], alpha=0.35, label="对称 WW 带（不交易的范围）")
    ax[1].axhline(2.0, color=OI["verm"], ls=":", lw=1.2, label="2 倍上限")
    ax[1].plot(t, d, color=INK, lw=1.1, label="局部波动 delta（每天调到这里 = 每日 delta）")
    cs = {"每日 delta": INK, "对称 WW 带": OI["blue"], "不交易带网络（集成）": OI["orange"]}
    for hname in ("对称 WW 带", "不交易带网络（集成）"):
        ax[1].step(t, R[hname]["q"].numpy()[0, :T], where="post", color=cs[hname], lw=1.2, label=f"{hname}：实际持仓")
    ax[1].set_ylabel("持仓（delta 单位）")
    ax[1].legend(fontsize=7.5, loc="upper left")
    for hname, r in R.items():
        q = r["q"].numpy()[0, :T]
        ax[2].plot(t, np.cumsum(np.abs(np.diff(q, prepend=0.0))), color=cs[hname], lw=1.2, label=hname)
        ax[3].plot(t, np.cumsum(r["pd"].numpy()[0, :T]) * 1e4, color=cs[hname], lw=1.2, label=hname)
    ax[2].set_ylabel("累计成交量\n（delta 单位）")
    ax[2].legend(fontsize=7.5, loc="upper left")
    ax[3].set_ylabel("累计损益（bp）\n期权 + 股票 - 成本")
    ax[3].axhline(0, color=MUTED, lw=0.6)
    for a in ax:
        _ax(a)
    fig.align_ylabels(ax)
    _save(fig, "example.png")
    return dict(code=meta.code[i], start=f"{pd.Timestamp(t[0]):%Y-%m-%d}", end_pnl={k: float(r["p"][0]) * 1e4 for k, r in R.items()},
                trades={k: int(r["ntr"][0]) for k, r in R.items()}, cost={k: float(r["c"][0]) * 1e4 for k, r in R.items()})


def fig_hist():
    """每日 delta 每份合约损益的分布：均值、标准差、最差 5%、得分。"""
    _font()
    P = _pnl711()
    x = P[BASE]
    mu, sd = x.mean(), x.std(ddof=1)
    q5 = np.quantile(x, 0.05)
    cv = x[x <= q5].mean()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    lo, hi = np.quantile(x, [0.002, 0.998])
    ax.hist(x.clip(lo, hi), bins=120, color=OI["sky"], alpha=0.8)
    for v, lab, c in ((mu, f"均值 {mu:.1f}（标准差 {sd:.0f}）", INK), (mu - 1.5 * sd, f"得分 = 均值 - 1.5 × 标准差 = {mu - 1.5 * sd:.0f}", OI["verm"]),
                      (q5, f"最差 5% 的门槛 {q5:.0f}；门槛以下的平均 = CVaR5 {cv:.0f}", OI["purple"])):
        ax.axvline(v, color=c, lw=1.4, ls="-" if c == INK else "--", label=lab)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlabel("每份合约到结束时的损益（bp，占名义本金；正 = 卖方赚）")
    ax.set_ylabel("合约份数")
    ax.set_title(f"每日 delta 对冲：711 只、2021–2025 起息三组合起来 {len(x):,} 份合约（两端各截掉 0.2% 只为画图）", fontsize=9)
    _ax(ax)
    _save(fig, "hist.png")
    return dict(n=len(x), mean=mu, sd=sd, score=mu - 1.5 * sd, q5=q5, cvar5=cv, share_neg=float((x < 0).mean()))


def fig_timeline():
    """起息月份：哪些合约用来训练 / 选参数，哪些用来评价。"""
    _font()
    rows = []
    for name in ("sb_final_real", "sb_final_fresh", "sb_final_h1617", "sb_realdr_train", "sb_realdr_val"):
        m = pd.read_csv(FC.OUTD / f"dl9_{name}_meta.csv", dtype={"window": str, "sample": str})
        if name == "sb_final_real":
            m = m.assign(mon=np.where(m.window == "last1y", "2025-10", np.where(m.kind == "1 月起息", m.window + "-01", m.window.str[:4] + "-07")))
        else:
            m = m.assign(mon=m.window.str[:7])
        lab = {"sb_final_real": "评价：1 月 / 7 月起息", "sb_final_fresh": "评价：其余月份", "sb_final_h1617": "评价：2016–2017（不进判定）",
               "sb_realdr_train": "网络训练（去漂移的真实行情）", "sb_realdr_val": "网络验证（去漂移的真实行情）"}[name]
        c = m.groupby("mon").size()
        rows += [dict(mon=k, n=v, set=lab) for k, v in c.items()]
    D = pd.DataFrame(rows)
    D["t"] = pd.to_datetime(D.mon + "-01", errors="coerce")
    fig, ax = plt.subplots(figsize=(12, 3.6))
    cols = {"评价：1 月 / 7 月起息": OI["blue"], "评价：其余月份": OI["sky"], "评价：2016–2017（不进判定）": OI["grey"],
            "网络训练（去漂移的真实行情）": OI["orange"], "网络验证（去漂移的真实行情）": OI["verm"]}
    bottom = pd.Series(0.0, index=sorted(D.t.dropna().unique()))
    for lab, c in cols.items():
        v = D[D.set == lab].groupby("t").n.sum().reindex(bottom.index, fill_value=0)
        ax.bar(bottom.index, v.values, width=25, bottom=bottom.values, color=c, label=lab)
        bottom += v
    ax.axvspan(pd.Timestamp("2021-01-01"), pd.Timestamp("2026-01-01"), color=OI["green"], alpha=0.07)
    ax.text(pd.Timestamp("2021-02-01"), bottom.max() * 0.95, "判定、推荐只看 2021 年以后起息的合约", fontsize=8, color=OI["green"])
    ax.set_ylabel("每个起息月的合约份数")
    ax.set_ylim(0, bottom.max() * 1.08)
    ax.legend(fontsize=7.5, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12))
    _ax(ax)
    _save(fig, "timeline.png")


# ───────────────────────── 第二部分：方法 ─────────────────────────
def fig_regression():
    """回归（只拟合方差）的对冲比例 - 局部波动 delta，按股价分箱的中位数。"""
    _font()
    from .final_shape import _late_sets
    cols = ["Delta-Vega-Gamma-Vanna", "Relaxed Hull-White", "Hull-White"]
    rows = []
    for name, idx in _late_sets():
        B, _ = FC.load(name, idx)
        mk = ((B["mask"] > 0) & ~(B["roll"] > 0)).numpy()
        F = B["F"].numpy()
        d = B["delta"].numpy().clip(-2, 2)
        with np.load(OUT / "b" / f"targets_{name.replace('sb_final_', '')}.npz") as z:
            T = {c: np.clip(z[c][idx], -2, 2) for c in cols}
        df = pd.DataFrame(dict(x=np.exp(F[..., 0][mk]), ki=F[..., 3][mk] > 0.5, tau=F[..., 1][mk], d=d[mk], **{c: T[c][mk] for c in cols}))
        rows.append(df)
    D = pd.concat(rows)
    D["xb"] = (np.floor(D.x / 0.025) * 0.025 + 0.0125).round(4)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for a, (k, lab) in zip(ax, ((False, "还没敲入"), (True, "已敲入"))):
        g = D[(D.ki == k) & (D.x > 0.45) & (D.x < 1.25)].groupby("xb")
        cnt = g.size()
        for c, col in zip(cols, (OI["green"], OI["sky"], OI["purple"])):
            v = g.apply(lambda z: (z[c] - z.d).median())[cnt >= 500]
            a.plot(v.index, v.values, color=col, lw=1.5, label=c)
        a.axhline(0, color=INK, lw=0.8)
        a.axvline(0.75, color=MUTED, ls=":", lw=0.8, label="敲入线 75%")
        a.set_title(f"{lab}：回归的对冲比例 - 局部波动 delta（中位数）", fontsize=9)
        a.set_xlabel("股价 ÷ 期初价")
        _ax(a)
    ax[0].set_ylabel("差（delta 单位）")
    ax[0].legend(fontsize=7.5)
    _save(fig, "regression.png")


def _box(ax, x, y, w, h, text, fc="#f2f4f6", ec=MUTED, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))


def fig_arch():
    """两种网络的结构示意（Imaki 等 2021 的官方结构）。"""
    _font()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    inp = "5 个输入：\nln(S/S0)\n剩余期限、vol\n是否已敲入\n离下一个观察日几天"
    for a, kind in zip(ax, ("ffn", "ntb")):
        a.set_xlim(0, 10)
        a.set_ylim(0, 6)
        a.axis("off")
        _box(a, 0.1, 2.9, 2.6, 2.3, inp, fc="#e3f1ef")
        if kind == "ffn":
            _box(a, 0.1, 1.0, 2.6, 1.0, "昨天的持仓", fc="#e3f1ef")
            _box(a, 3.6, 2.2, 2.2, 2.0, "4 层神经网络\n（每层 32 个节点）", fc="#fdf1ea")
            _arrow(a, 2.7, 4.0, 3.6, 3.5)
            _arrow(a, 2.7, 1.5, 3.6, 2.8)
            _box(a, 6.5, 2.4, 1.4, 1.6, "tanh\n（限制在\n±1 以内）")
            _arrow(a, 5.8, 3.2, 6.5, 3.2)
            _box(a, 8.45, 2.2, 1.5, 2.0, "今天持仓\n= delta\n+ 修正", fc="#fde8dd")
            _arrow(a, 7.9, 3.2, 8.5, 3.2)
            a.set_title("前馈网络（Buehler 等 2019、Imaki 等 2021）：直接学\"在 delta 上加多少\"", fontsize=9.5)
        else:
            _box(a, 3.6, 2.6, 2.2, 2.0, "4 层神经网络\n（每层 32 个节点）", fc="#fdf1ea")
            _arrow(a, 2.7, 4.0, 3.6, 3.6)
            _box(a, 6.3, 3.4, 1.7, 1.2, "下沿\n= delta - w0")
            _box(a, 6.3, 1.9, 1.7, 1.2, "上沿\n= delta + w1")
            _arrow(a, 5.8, 3.9, 6.3, 4.0)
            _arrow(a, 5.8, 3.3, 6.3, 2.5)
            _box(a, 0.1, 0.4, 2.6, 1.0, "昨天的持仓（不进网络）", fc="#e3f1ef")
            _box(a, 8.35, 1.4, 1.65, 3.0, "今天持仓\n= 把昨天\n持仓夹到\n[下沿, 上沿]\n里", fc="#fde8dd", fs=8)
            a.text(5.0, 0.15, "w0、w1 是网络输出，可以是负数（leaky ReLU），所以带可以整个偏到 delta 一侧", fontsize=7.5, color=MUTED, ha="center")
            _arrow(a, 8.0, 4.0, 8.4, 3.4)
            _arrow(a, 8.0, 2.5, 8.4, 2.6)
            _arrow(a, 2.7, 0.9, 8.4, 1.8)
            a.set_title("不交易带网络（Imaki 等 2021）：学\"不交易的范围\"，在范围里就不动", fontsize=9.5)
    fig.text(0.5, 0.01, "训练：在几千份历史合约上反复模拟整段对冲（成本、2 倍上限、7 天规则、涨跌停都算），调网络参数，让\"损益均值 - 1.5 × 标准差\"最大（Cao 等 2021 的目标）。",
             ha="center", fontsize=8.5, color=MUTED)
    _save(fig, "arch.png")


DAILY_VAL = 0.0911          # 每日 delta 在第 158 步验证集上的损失（成本均值 + 1.5 × 标准差；研究日志 M3c 结果、报告草稿 D4）


def fig_training():
    """5 个种子的训练曲线（每轮的训练损失）和验证集损失，标出评价用的检查点。"""
    _font()
    from .final_dh import best_epoch
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), sharey=False)
    for a, kind, lab in zip(ax, ("ntb", "ffn"), ("不交易带网络", "前馈网络")):
        for k in range(5):
            tg = f"{kind}_cao_s{k}_v5"
            h = json.load(open(DH / f"{tg}_hist.json"))
            y = pd.Series(h["hist"]).rolling(20, min_periods=1).mean() * 1e4
            c = plt.cm.viridis(k / 5)
            a.plot(np.arange(1, len(y) + 1), y, color=c, lw=0.9, alpha=0.8, label=f"种子 {k}（训练，20 轮平均）")
            ep = sorted(int(e) for e in h["vals"])
            a.plot(ep, [h["vals"][str(e)]["loss"] * 1e4 for e in ep], "o--", color=c, ms=4, lw=0.8)
            be = best_epoch(tg)
            a.plot([be], [h["vals"][str(be)]["loss"] * 1e4], "*", color=c, ms=12, mec=INK, mew=0.5)
        a.axhline(DAILY_VAL * 1e4, color=OI["verm"], ls=":", lw=1.4, label="每日 delta 在同一验证集上")
        a.set_title(f"{lab}（第 5 版即最终版，5 个种子）", fontsize=9)
        a.set_xlabel("训练轮数")
        _ax(a)
    ax[0].set_ylabel("损失（bp，越小越好）")
    ax[0].legend(fontsize=7)
    fig.text(0.5, -0.03, "损失 = 每份合约成本的均值 + 1.5 × 标准差 = - 得分（bp）。细实线 = 训练损失（每轮一批训练合约，20 轮滑动平均）；圆点 = 验证集（只存了第 200 / 500 / 1000 轮）；星 = 评价用的检查点；红虚线 = 每日 delta 在同一验证集上",
             ha="center", fontsize=8, color=MUTED)
    _save(fig, "training.png")


def fig_versions():
    """网络一路怎么改过来的：每一版训练数据 / 设定下的得分差（每个点一个种子），横线是集成。"""
    _font()
    T = pd.read_csv(OUT / "table_main.csv").set_index("method")
    V = [("第 1 版\n模拟器", ""), ("第 2 版\n模拟器\n+ 敲入输入", "_v2"), ("第 3 版\n去漂移的\n真实行情", "_v3"), ("第 4 版\n再加权一次", "_v4"),
         ("第 5 版（最终）\n再加权两次", "_v5"), ("模拟器预训练\n+ 真实微调", "_ft")]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
    for a, kind, lab, col in zip(ax, ("ntb", "ffn"), ("不交易带网络", "前馈网络"), (OI["orange"], OI["purple"])):
        for j, (vl, suf) in enumerate(V):
            ys = [T.loc[f"{kind}_cao_s{k}{suf}", "d_score"] for k in range(5) if f"{kind}_cao_s{k}{suf}" in T.index]
            a.plot([j] * len(ys), ys, "o", color=col, ms=6, alpha=0.8)
        e = T.loc[f"{kind}_cao_ens5_v5", "d_score"]
        a.hlines(e, 3.6, 4.4, color=INK, lw=2)
        a.text(4.45, e, f" 5 种子集成 {e:+.1f}", va="center", fontsize=8)
        a.axhline(0, color=MUTED, lw=0.8)
        a.set_xticks(range(len(V)))
        a.set_xticklabels([v for v, _ in V], fontsize=7.5)
        a.set_title(f"{lab}：每个点一个种子（得分差，711 只三组合起来）", fontsize=9)
        a.set_ylim(-30, 30)
        _ax(a)
        lowv = [(j, T.loc[f"{kind}_cao_s{k}{suf}", "d_score"]) for j, (_, suf) in enumerate(V) for k in range(5)
                if f"{kind}_cao_s{k}{suf}" in T.index and T.loc[f"{kind}_cao_s{k}{suf}", "d_score"] < -30]
        for j, y in lowv:
            a.annotate(f"{y:.0f}", (j, -29), fontsize=7, ha="center", color=col)
            a.plot([j], [-29.5], "v", color=col, ms=6)
    ax[0].set_ylabel("得分差 = 方法 - 每日 delta（bp / 份）")
    _save(fig, "versions.png")


# ───────────────────────── 第三部分：结果 ─────────────────────────
MAIN = [("A 按时间", ["每 2 天", "每日 BS delta"]), ("B 条带", ["固定带宽 H0.03", "WW γ300", "Zakamouline γ30", "对称 WW 带", "LMKW 带 + 有限速度"]),
        ("C 回归", ["B Delta-Vega-Gamma-Vanna", "B Relaxed Hull-White", "B HedgeNet-3"]), ("D 网络", [ENS_N, ENS_F, "ntb_cao_s2_v5"]),
        ("E 宏观", ["HAR 波动 delta + WW 带"])]


def fig_main():
    """主要方法的得分差：条 = 711 只三组合起来，点 = "2021 年以后"四组各自。"""
    _font()
    T = pd.read_csv(OUT / "table_main.csv").set_index("method")
    rules = [r for _, rs in MAIN for r in rs]
    G = group_dscore(rules)
    for r in ["HAR 波动 delta + WW 带"]:
        pass
    fig, ax = plt.subplots(figsize=(10, 6.2))
    y = 0
    yt, yl = [], []
    mk = ["o", "s", "^", "D"]
    for fam, rs in MAIN:
        for r in rs:
            v = T.loc[r, "d_score"] if r in T.index else np.nan
            ax.barh(y, v, color=COL.get(r, "#bfc8d0"), alpha=0.6, height=0.7)
            for j, g in enumerate(G.columns):
                if r in G.index and np.isfinite(G.loc[r, g]):
                    ax.plot(G.loc[r, g], y, mk[j], color=INK, ms=4.5, mfc="white", label=g if (fam, r) == (MAIN[0][0], MAIN[0][1][0]) else None)
            yt.append(y)
            yl.append(f"{NAME.get(r, r)}")
            y += 1
        y += 0.6
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("得分差 = 方法的得分 - 每日 delta 的得分（bp / 份；右边更好）")
    ax.legend(fontsize=7.5, loc="lower right", title="\"2021 年以后\"四组", title_fontsize=7.5)
    ax.set_xlim(-70, 50)
    _ax(ax)
    _save(fig, "main.png")
    return G


def fig_years():
    """按起息年份：每年的得分差（每年的合约单独算均值 - 1.5 × 标准差）。"""
    _font()
    P = _pnl711()
    rules = ["对称 WW 带", "LMKW 带 + 有限速度", ENS_N, ENS_F, "B Delta-Vega-Gamma-Vanna", "每日 BS delta"]
    yrs = ["2021", "2022", "2023", "2024", "2025", "近 1 年"]
    rows = []
    for yv in yrs:
        g = P[P.year == yv]
        b = _score(g[BASE])
        for r in rules:
            rows.append(dict(year=yv, rule=r, d=_score(g[r]) - b, dm=float((g[r] - g[BASE]).mean()), n=len(g)))
    D = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.0))
    for r in rules:
        g = D[D.rule == r]
        ax[0].plot(g.year, g.d, "o-", color=COL.get(r, MUTED), lw=1.4, ms=4, label=NAME.get(r, r))
        ax[1].plot(g.year, g.dm, "o-", color=COL.get(r, MUTED), lw=1.4, ms=4)
    for a, t in zip(ax, ("得分差（每年单独算）", "均值差（每年单独算）")):
        a.axhline(0, color=INK, lw=0.8)
        a.set_title(t + "，711 只三组按起息年份", fontsize=9)
        a.set_ylabel("bp / 份")
        _ax(a)
    ax[0].legend(fontsize=7.5)
    n = D.groupby("year").n.first()
    ax[0].set_xticks(range(len(yrs)))
    ax[0].set_xticklabels([f"{y}\n({n[y]:,} 份)" for y in yrs], fontsize=7.5)
    ax[1].set_xticks(range(len(yrs)))
    ax[1].set_xticklabels([f"{y}\n({n[y]:,} 份)" for y in yrs], fontsize=7.5)
    _save(fig, "years.png")
    D.to_csv(FIG / "years.csv", index=False, encoding="utf-8-sig")
    return D


def fig_stepm():
    """多重检验：t 值最大的 25 个方法；标出 StepM 显著、在 MCS 里的。第 152b 步起读 final/mt152b/（190 个方法），
    临界值 = 块长 12 arch 版 StepM 最后一步（mt152b/stepm_crit.csv，独立核对的重算）。"""
    _font()
    D = OUT / "mt152b"
    S = pd.read_csv(D / "scores.csv").set_index("method")
    ST = pd.read_csv(D / "stepm_l12.csv").set_index("method")
    M = pd.read_csv(D / "mcs_l12.csv").set_index("method")
    CR = pd.read_csv(D / "stepm_crit.csv")
    crit = float(CR[(CR.universe == "new") & (CR.block == 12) & (CR.kind == "arch") & (CR.n_new == 0)].crit_t.iloc[0])
    top = S.t_l12.sort_values(ascending=False).head(25)
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for y, (m, t) in enumerate(top.items()):
        fam = "D" if re.match(r"^(ntb|ffn|lstm|ddpg|不交易带 _v)", m) else ("C" if m.startswith("B ") else ("E" if m.startswith(("HAR", "期限结构")) else "B"))
        col = {"D": OI["orange"], "C": OI["green"], "B": OI["blue"], "E": OI["grey"]}[fam]
        ax.barh(y, t, color=col, alpha=0.85 if ST.loc[m, "superior"] else 0.3, height=0.7)
        ax.text(max(t, 2.95) + 0.1, y, f"得分差 {S.loc[m, 'd_score']:+.1f}bp" + ("，在 MCS 里" if M.loc[m, "in_R"] else ""), va="center", fontsize=8)
    ax.axvline(crit, color=OI["verm"], ls="--", lw=1.2)
    ax.text(crit + 0.03, -1.2, f"StepM 最后一步的临界值 {crit:.2f}", color=OI["verm"], fontsize=8)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([nm(m) for m in top.index], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 11)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=OI["blue"], alpha=0.85, label="条带（深色 = StepM 显著）"), Patch(color=OI["orange"], alpha=0.85, label="网络（深色 = StepM 显著）"),
                       Patch(color=OI["grey"], alpha=0.85, label="换 vol（HAR、期限结构）"), Patch(color=OI["orange"], alpha=0.3, label="浅色 = 不显著")], fontsize=8, loc="lower right")
    ax.set_xlabel("t 值（得分差 ÷ 按起息月重抽的标准误，块长 12 个月）")
    _ax(ax)
    _save(fig, "stepm.png")


def fig_sim_vs_real():
    """同一批方法在"没有漂移的模拟检验集"和真实行情上的得分差（三组）。"""
    _font()
    rules = ["对称 WW 带", "LMKW 带 + 有限速度", ENS_N, ENS_F, "ntb_cao_s1_v5", "ntb_cao_s2_v5", "ffn_cao_s1_v5"]
    s = _summary()
    out = []
    for data, st in (("真实", "sb_final_real"), ("模拟检验集", "sb_LVtilt_test")):
        g0 = s[(s.data == data) & (s.set == st)]
        for (smp, knd), g in g0.groupby(["sample", "kind"]):
            if "（" in knd:
                continue
            g = g.set_index("rule")
            for r in rules:
                if r in g.index and BASE in g.index:
                    out.append(dict(data=data, grp=GRP3.get(f"{smp} {knd}", f"{smp} {knd}"), rule=r, d=float(g.loc[r, "score"] - g.loc[BASE, "score"])))
    D = pd.DataFrame(out)
    fig, ax = plt.subplots(figsize=(11, 4.0))
    grps = sorted(D.grp.unique())
    w = 0.38
    for j, r in enumerate(rules):
        for k, (data, col) in enumerate((("真实", OI["blue"]), ("模拟检验集", OI["verm"]))):
            v = D[(D.rule == r) & (D.data == data)].set_index("grp").d.reindex(grps)
            xs = j + (k - 0.5) * w + np.linspace(-0.12, 0.12, len(grps))
            ax.plot(xs, v.values, "o", color=col, ms=5, label=(data if j == 0 else None))
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(rules)))
    ax.set_xticklabels([nm(r).replace("（", "\n（") for r in rules], fontsize=8)
    ax.set_ylabel("得分差（bp / 份）")
    ax.set_title("每个点是一组（A、B、C 组）：蓝 = 真实行情，橙红 = 没有漂移的模拟检验集", fontsize=9)
    ax.legend(fontsize=8)
    _ax(ax)
    _save(fig, "sim_vs_real.png")
    D.to_csv(FIG / "sim_vs_real.csv", index=False, encoding="utf-8-sig")
    return D


def fig_seeds():
    """5 个种子各自、集成，在"2021 年以后"四组的得分差。"""
    _font()
    rules = [f"ntb_cao_s{k}_v5" for k in range(5)] + [ENS_N] + [f"ffn_cao_s{k}_v5" for k in range(5)] + [ENS_F]
    G = group_dscore(rules)
    T = pd.read_csv(OUT / "table_main.csv").set_index("method")
    G["A + B + D 合起来"] = [T.loc[r, "d_score"] for r in G.index]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.8), sharey=True)
    for a, kind, col, lab in zip(ax, ("ntb", "ffn"), (OI["orange"], OI["purple"]), ("不交易带网络", "前馈网络")):
        for j, g in enumerate(G.columns):
            v = [G.loc[f"{kind}_cao_s{k}_v5", g] for k in range(5)]
            a.plot([j] * 5 + np.linspace(-0.12, 0.12, 5), v, "o", color=col, ms=6, alpha=0.75, label="5 个种子各自" if j == 0 else None)
            a.plot([j], [G.loc[f"{kind}_cao_ens5_v5", g]], "D", color=INK, ms=7, label="5 种子集成" if j == 0 else None)
        a.axhline(0, color=MUTED, lw=0.8)
        a.set_xticks(range(len(G.columns)))
        a.set_xticklabels([c.split("：")[0] for c in G.columns], fontsize=9)
        a.set_xlabel("A = 711 只 1 月起息，B = 711 只 7 月起息，C = 另外 249 只 1 月起息，D = 711 只其余月份", fontsize=7.5)
        a.set_title(f"{lab}：\"2021 年以后\"四组的得分差", fontsize=9)
        _ax(a)
    ax[0].set_ylabel("得分差（bp / 份）")
    ax[0].legend(fontsize=7.5)
    _save(fig, "seeds.png")
    return G


def fig_spread():
    """种子分歧按股价分箱：5 个成员上下沿 / 学出来的 delta 的标准差，跟 WW 半宽比。"""
    _font()
    sh = OUT / "shape"
    cols = ["d", "hw", "ki", "ln_x"] + [f"lo{k}" for k in range(5)] + [f"up{k}" for k in range(5)] + [f"fq{k}" for k in range(5)]
    S = pd.read_parquet(sh / "states.parquet", columns=cols)
    S["x"] = np.exp(S.ln_x)
    S["sn"] = np.maximum(S[[f"lo{k}" for k in range(5)]].std(axis=1), S[[f"up{k}" for k in range(5)]].std(axis=1))
    S["sf"] = S[[f"fq{k}" for k in range(5)]].std(axis=1)
    S["xb"] = (np.floor(S.x / 0.025) * 0.025 + 0.0125).round(4)
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for a, k, lab in zip(ax, (0, 1), ("还没敲入", "已敲入")):
        g = S[(S.ki == k) & (S.x > 0.45) & (S.x < 1.25)].groupby("xb")
        cnt = g.size()
        ok = cnt[cnt >= 1000].index
        a.plot(ok, g.sn.median()[ok], color=OI["orange"], lw=1.6, label="不交易带：5 个种子上下沿的分歧")
        a.plot(ok, g.sf.median()[ok], color=OI["purple"], lw=1.6, label="前馈：5 个种子学出来的 delta 的分歧")
        a.plot(ok, g.hw.median()[ok], color=OI["blue"], lw=1.4, ls="--", label="对称 WW 带的半宽（参照）")
        a.axvline(0.75, color=MUTED, ls=":", lw=0.8)
        a.set_title(f"{lab}（中位数；种子分歧 = 5 个种子的标准差）", fontsize=9)
        a.set_xlabel("股价 ÷ 期初价")
        _ax(a)
    ax[0].set_ylabel("delta 单位")
    ax[0].legend(fontsize=7.5)
    _save(fig, "spread.png")


def fig_dev():
    """第 165c 步：偏离每日 delta 的持仓在各区域赚了多少（不含成本），全部合约平均 + 下跌 - 上涨。"""
    _font()
    D = pd.read_parquet(OUT / "shape" / "dev_pnl.parquet")
    w = D.window
    D = D[(D["sample"] == "711") & ((w == "last1y") | ((w.str[:4] >= "2021") & (w.str[:4] <= "2025")))].copy()
    regs = [c for c in D.columns if c.startswith("没敲入") or c.startswith("已敲入")]
    REG = [("没敲入 · S/S0 ≥ 1.0", "还没敲入\nS/S0 ≥ 1"), ("没敲入 · S/S0 0.9–1.0", "还没敲入\n0.9–1"), ("没敲入 · S/S0 0.78–0.9", "还没敲入\n0.77–0.9\n（快到敲入线）"),
           ("没敲入 · 敲入线 ±3%", "敲入线\n±3%"), ("已敲入 · S/S0 0.7–1.0", "已敲入\n0.7–1\n（驼峰）"), ("已敲入 · S/S0 < 0.7", "已敲入\n< 0.7\n（深跌）"), ("已敲入 · S/S0 ≥ 1.0", "已敲入\n≥ 1")]
    for b, _ in REG:
        D["整段 " + b] = D[[c for c in regs if c.replace("（< 0.25 年）", "") == b]].sum(1)
    dn = D.own <= 0
    rules = [("不交易带集成", OI["orange"]), ("前馈集成", OI["purple"]), ("对称 WW 带", OI["blue"])]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    w_ = 0.27
    for j, (r, col) in enumerate(rules):
        g, d_ = D[D.rule == r], dn[D.rule == r]
        a1 = [g["整段 " + b].mean() for b, _ in REG]
        a2 = [g[d_]["整段 " + b].mean() - g[~d_]["整段 " + b].mean() for b, _ in REG]
        xs = np.arange(len(REG)) + (j - 1) * w_
        ax[0].bar(xs, a1, width=w_, color=col, label=f"{r}（合计 {g.total.mean():+.1f}）")
        ax[1].bar(xs, a2, width=w_, color=col, label=f"{r}（合计 {g[d_].total.mean() - g[~d_].total.mean():+.1f}）")
    for a, t in zip(ax, ("全部合约平均：持仓偏离每日 delta 在各区域赚的钱", "下跌合约 - 上涨合约：\"偏向下跌\"从哪来")):
        a.axhline(0, color=INK, lw=0.8)
        a.set_xticks(range(len(REG)))
        a.set_xticklabels([l for _, l in REG], fontsize=7.5)
        a.set_title(t + "（不含成本，bp / 份）", fontsize=9)
        a.legend(fontsize=7.5)
        _ax(a)
    ax[0].set_ylabel("bp / 份（按前一天所在的区域）")
    _save(fig, "dev.png")


def fig_dev_years():
    """快到敲入线、敲入后驼峰两段，按起息年份（全部合约平均）。"""
    _font()
    D = pd.read_parquet(OUT / "shape" / "dev_pnl.parquet")
    w = D.window
    D = D[(D["sample"] == "711") & ((w == "last1y") | ((w.str[:4] >= "2021") & (w.str[:4] <= "2025")))].copy()
    D["yr"] = np.where(D.window == "last1y", "近 1 年", D.window.str[:4])
    A = ["没敲入 · S/S0 0.78–0.9", "没敲入 · S/S0 0.78–0.9（< 0.25 年）"]
    Hm = ["已敲入 · S/S0 0.7–1.0", "已敲入 · S/S0 0.7–1.0（< 0.25 年）"]
    yrs = ["2021", "2022", "2023", "2024", "2025", "近 1 年"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for a, cols, t in zip(ax, (A, Hm), ("还没敲入、快到敲入线（0.77–0.9）少拿", "已敲入、驼峰（0.7–1.0）少拿")):
        for r, col in (("不交易带集成", OI["orange"]), ("前馈集成", OI["purple"]), ("对称 WW 带", OI["blue"])):
            v = D[D.rule == r].assign(v=lambda z: z[cols].sum(1)).groupby("yr").v.mean().reindex(yrs)
            a.plot(yrs, v.values, "o-", color=col, lw=1.4, ms=4, label=r)
        a.axhline(0, color=INK, lw=0.8)
        a.set_title(t + "：按起息年份（不含成本，bp / 份）", fontsize=9)
        _ax(a)
    ax[0].legend(fontsize=7.5)
    _save(fig, "dev_years.png")


def fig_robust():
    """稳健性：vol 估错 ±10%、只算手续费、不加涨跌停时，三个候选在四组的得分差。"""
    _font()
    R = pd.read_csv(OUT / "robust" / "judge_robust.csv")
    J = pd.read_csv(OUT / "judge_late.csv").set_index("rule")
    rules = [(ENS_N, OI["orange"]), ("对称 WW 带", OI["blue"]), ("LMKW 带 + 有限速度", OI["verm"])]
    vars_ = ["主口径", "vol × 0.9", "vol × 1.1", "只算手续费", "不加涨跌停"]
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for j, (r, col) in enumerate(rules):
        for k, v in enumerate(vars_):
            s = J.loc[r, "d_score"] if v == "主口径" and r in J.index else None
            if v == "主口径" and s is None:
                s = pd.read_csv(OUT / "lmkw" / "judge_lmkw.csv").set_index("rule").loc[r, "d_score"]
            if v != "主口径":
                s = R[(R.rule == r) & (R.variant == v)].d_score.iloc[0]
            vals = [float(x) for x in str(s).split()]
            xs = k + (j - 1) * 0.25 + np.linspace(-0.08, 0.08, len(vals))
            ax.plot(xs, vals, "o", color=col, ms=5, label=NAME.get(r, r) if k == 0 else None)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(vars_)))
    ax.set_xticklabels(vars_)
    ax.set_ylabel("得分差（bp / 份）")
    ax.set_title("每个点是\"2021 年以后\"四组里的一组；网络不重训、规则不重选参数", fontsize=9)
    ax.legend(fontsize=8)
    _ax(ax)
    _save(fig, "robust.png")


def fig_c():
    """c（看重标准差的程度）取不同值时，三个候选四组得分差的最小值。"""
    _font()
    Cc = pd.read_csv(OUT / "c" / "score_by_c.csv")
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for r, col in ((ENS_N, OI["orange"]), ("对称 WW 带", OI["blue"]), ("LMKW 带 + 有限速度", OI["verm"]), (ENS_F, OI["purple"])):
        g = Cc[Cc.rule == r].sort_values("c")
        if g.empty:
            continue
        mn = [min(float(x) for x in s.split()) for s in g.d_score]
        mx = [max(float(x) for x in s.split()) for s in g.d_score]
        ax.fill_between(g.c, mn, mx, color=col, alpha=0.15)
        ax.plot(g.c, mn, "o-", color=col, lw=1.4, ms=4, label=f"{NAME.get(r, r)}：四组里最差的一组（阴影 = 最差到最好）")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(1.5, color=MUTED, ls=":", lw=1)
    ax.text(1.52, ax.get_ylim()[1] * 0.85, "主口径 c = 1.5", fontsize=8, color=MUTED)
    ax.set_xlabel("c（得分 = 均值 - c × 标准差）")
    ax.set_ylabel("得分差（bp / 份）")
    ax.legend(fontsize=7)
    _ax(ax)
    _save(fig, "c.png")


ALL = ["paths", "example", "hist", "timeline", "regression", "arch", "training", "versions", "main", "years", "stepm", "sim_vs_real", "seeds",
       "spread", "dev", "dev_years", "robust", "c"]

if __name__ == "__main__":
    names = sys.argv[1:] or ALL
    res = {}
    for fname in names:
        r = globals()[f"fig_{fname}"]()
        if isinstance(r, dict):
            res[fname] = r
    if res:
        prev = json.load(open(FIG / "facts.json")) if (FIG / "facts.json").exists() else {}
        prev.update({k: {kk: (vv if not isinstance(vv, (np.floating, np.integer)) else float(vv)) for kk, vv in v.items()} for k, v in res.items()})
        json.dump(prev, open(FIG / "facts.json", "w"), ensure_ascii=False, indent=1, default=float)
