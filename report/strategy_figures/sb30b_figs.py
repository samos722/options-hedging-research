"""卖出雪球每 30 分钟版报告（report/build_sb30b.py，照 report/build_snowball_report.py 11-05 版）的图。
读 outputs/report_sb30/tables（S122_MODEL=lv S122_CAP=1 python -m src.final_report30 greeks / nolim / tables）；网络的三张图（nets_*）另读 p3/final_nnreport、final_four179、final_nn179、final_v6i183、final_dh，
示例合约读 outputs/stocks/grid711/p3/final_report30/example_paths.npz，不交易带查倾斜曲面的定价表（同 final_dh._init_real）。
    S122_MODEL=lv S122_CAP=1 /Users/yrx/opt/anaconda3/bin/python -m report.sb30b_figs   → outputs/report_sb30/figs/
"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "report_sb30"
TAB, FIG = OUT / "tables", OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)
P30 = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_report30"

for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 100})
NAVY, ORANGE, TEAL, GREY, RED, GREEN, PURPLE, BLUE, MUTED = "#1b2a3a", "#e07a3f", "#2a9d8f", "#9aa5b1", "#b3261e", "#3d7a3d", "#7b5ea7", "#2f6db5", "#52514e"
DAILY = "每日 delta（基准）｜收盘"
A, B = "WW γ100｜每 30 分钟", "WW γ1000｜收盘"                          # 11-14：A = 盘中推荐（原来 WW γ1000｜每 30 分钟），B = 收盘推荐
LA, LB = "盘中推荐：WW 带 γ100，每 30 分钟可以调", "收盘推荐：WW 带 γ1000，只在收盘调"
GR = (1000.0 / 100.0) ** (1.0 / 3.0)                                   # WW 半宽 ∝ γ^(-1/3)：γ100 的带是 γ1000 的 2.15 倍
KO_EVERY = 21                                                         # 敲出每 21 个交易日观察一次（第 21、42、…、252 天）


def ko_left(d):
    """第 d 天离下一个敲出观察日还有几个交易日（第 0 天 → 21）。"""
    return KO_EVERY - d % KO_EVERY


def ko_lines(axes, dates, n, label=True):
    """时间轴的图上标出敲出观察日（起息后第 21、42、… 个交易日）。11-14 用户：画图时说明离敲出观察日的天数。"""
    for k in range(KO_EVERY, n, KO_EVERY):
        for a_ in axes:
            a_.axvline(dates[k], color=GREY, lw=0.5, ls=(0, (1, 2)), zorder=0,
                       label="敲出观察日（每 21 个交易日）" if (label and k == KO_EVERY and a_ is axes[0]) else None)
OUTC = ["第 1 个月敲出", "第 2–3 个月敲出", "第 4–6 个月敲出", "第 7–12 个月敲出", "敲入后敲出", "到期：没敲入也没敲出", "到期：敲入后没敲出", "数据结束时还没了结"]


def daily_rebal(name):
    """每期都调到目标、没有不交易带的方法：前馈、LSTM、DDPG，不加 WW 带的回归和 HedgeNet。11-14 用户："把这里面那种就是每天调仓的去掉，比如前馈啊，
    比如什么回归的每天调仓版本"，并选了"全部不带带的都去"（保留两个基准：每日对冲、每 30 分钟调到 delta）。同 report/report30_figs.py、report/build_sb30b.py。"""
    base = str(name).split("｜")[0]
    if base.startswith(("前馈", "LSTM", "DDPG")):
        return True
    return base.startswith(("HedgeNet", "Delta-only", "Delta-Vega", "Hull-White", "Relaxed Hull-White")) and "+ WW 带" not in base


def dropped_net(name):
    """训练时 vol 整条路径固定在起息日的值、不按天更新的网络：_v2（模拟训·收盘）、_v10（模拟训·30 分钟），以及用 _v2 的模拟行情预训练的 _ft（预训练 + 真实微调）。
    11-14 用户："把神经网络里面不是每天更新vol的删掉"。11-15 用户："把期限结构vol和多曲面vol从pdf里去掉"：_v7（期限结构 σ_ts 当 vol 输入和带中心）、_v8r（多种曲面形状，同样用 σ_ts）也不放。
    其余族训练时 vol 每天算：_v11 模拟里按 blended HV，
    _v5、_v6 是真实路径（研究日志"11 月 11 日 00:30 记"、第 173b、174、185 步）。同 report/build_sb30b.py、report/sb30b_figs.py、report/report30_figs.py。"""
    import re as _re
    return _re.search(r"\s_(v2|v10|ft|v7|v8r|v6)(\s|$)", str(name).split("｜")[0]) is not None       # 11-16 用户："把分块重抽样相关的从pdf中去掉"：_v6 也不放       # 11-14 用户："也删掉"：_ft（用 _v2 的模拟行情预训练）也不放


def zoom(ax, draw, x0, x1, ys, rect, dates=False):
    """在 ax 里加一个放大框：draw(axi) 在框里重画同样的东西，横轴取 [x0, x1]，纵轴按 ys（这一段要看的曲线）定。
    11-13：带只有几个百分点宽，绝对坐标里看不出来，放大一段看 δ 曲线和带。"""
    axi = ax.inset_axes(rect)
    draw(axi)
    axi.set_xlim(x0, x1)
    lo, hi = min(np.nanmin(y) for y in ys), max(np.nanmax(y) for y in ys)
    pad = (hi - lo) * 0.12 + 0.2
    axi.set_ylim(lo - pad, hi + pad)
    axi.tick_params(labelsize=7)
    title = "放大"
    if dates:                                                          # 日期不标刻度（免得跟主图的日期混），窗口写在标题里
        axi.set_xticks([])
        title = f"放大：{pd.Timestamp(x0):%m-%d} 到 {pd.Timestamp(x1):%m-%d}"
    for sp in axi.spines.values():
        sp.set_visible(True); sp.set_color(GREY); sp.set_linewidth(0.6)
    axi.set_title(title, fontsize=7.5, fontweight="normal", pad=2)
    ax.indicate_inset_zoom(axi, edgecolor=GREY, alpha=0.8)
    return axi


def quiet_window(y, k):
    """y 里连续 k 个点、极差最小的那一段的起点（放大框用）。"""
    r = [np.nanmax(y[j: j + k]) - np.nanmin(y[j: j + k]) for j in range(len(y) - k + 1)]
    return int(np.argmin(r))


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)



def fig_band_static():
    """vol 35%、公允票息，三个时点 × 没敲入 / 已敲入，只画"带 − 目标"（目标 = 查表 delta δ，按股数：股数 ÷ (名义本金 ÷ 起息价)，%），带按 2 倍上限截。
    11-15 用户："不交易带这页改一下，图就留和bs差就行了，然后就是zak和ww就行了，你现在太多了，太乱"（参考 call 报告第 4 页下排）：
    去掉绝对位置的两排和放大框，只留 WW 带（γ100 盘中推荐、γ1000 收盘推荐）和 Zakamouline 带 γ30（报告里收盘、每 30 分钟两个版本选出的都是 γ30）。
    WW 半宽同 final_nn179：hs = (3/2·万 7·S·Γ²/1000)^(1/3)（p3_dl6.halfwidths），再乘 (平均费率 / 万 7)^(1/3)；γ100 再乘 10^(1/3)。
    Zakamouline 的中心偏移、半宽用回测引擎的同一个函数（final_intraday178.zak_pts，S 用 S/S0，同 final_four177.grid）。"""
    from src import config as C
    from src import final_dh as FD
    from src import final_intraday176 as FI
    from src import final_intraday178 as F8
    from src import final_core as FC
    from src import p3_dl6 as D6
    from src import stock_pipeline as P
    FD._init_real()
    tab = P._G["tables"]["snowball"]
    vol, ZG = 0.35, 30
    cp = float(tab.fair_coupon(vol))
    x = np.linspace(0.62, 1.12, 501)
    n = len(x)
    scale = (FC.LAM_BAR / C.FEE_SELL) ** (1 / 3)
    cap = C.DELTA_CAP
    YB = 10.0                                                           # 障碍处的尖刺截在 ±10%
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.0), sharex=True, sharey=True, gridspec_kw=dict(hspace=0.36, wspace=0.08))
    rows = []
    for j, (day, lab) in enumerate(((0, "起息当天（剩余 252 天）"), (136, "第 136 天（剩余 116 天）"), (241, "第 241 天（剩余 11 天）"))):
        lab = f"{lab}\n离下一个敲出观察日 {ko_left(day)} 个交易日"            # 11-14 用户：画图时说明离敲出观察日的天数
        for r, ki in enumerate((False, True)):
            d, g = FI._greeks("sb", np.full(1, vol), np.full(1, day), x[None, :], np.array([ki]), np.array([cp]))
            d, g = d[0], g[0]
            dc = np.clip(d, -cap, cap)
            H, _ = D6.halfwidths(x, -g)
            H = H * scale
            zc, zh = F8.zak_pts("sb", np.full(n, vol), np.full(n, day), x, np.full(n, ki), np.full(n, cp), x, d, g, ZG)
            cut = lambda v: (np.clip(v, -cap, cap) - dc) * 100                  # 截过 2 倍上限以后的"带 − 目标"（%）
            wlo, wup = cut(dc - H), cut(dc + H)
            wlo2, wup2 = cut(dc - H * GR), cut(dc + H * GR)
            zlo, zup, zmid = cut(dc + zc - zh), cut(dc + zc + zh), cut(dc + zc)
            atcap = np.abs(d) >= cap
            hide = atcap | ((not ki) & (x < C.SB_KI))                         # 不画：δ 顶在上限那段（上沿截在 200%、下沿离得很远）；没敲入时敲入线以下（收盘跌破就敲入了）
            wlo, wup, wlo2, wup2, zlo, zup, zmid = (np.where(hide, np.nan, v) for v in (wlo, wup, wlo2, wup2, zlo, zup, zmid))
            ax = axes[r, j]
            if atcap.any():
                ax.fill_between(x, -YB, YB, where=atcap, color=GREY, alpha=0.18, lw=0, label="δ 顶在 2 倍上限（200%），不画带")
            ax.fill_between(x, zlo, zup, color=TEAL, alpha=0.22, lw=0, label=f"Zakamouline 带 γ{ZG}（对照）")
            ax.plot(x, zmid, color=TEAL, lw=1.1, ls="--", label="Zakamouline 带中心（偏离 δ）")
            ax.plot(x, wup2, color=PURPLE, lw=1.1, label="WW 带 γ100（盘中推荐）")
            ax.plot(x, wlo2, color=PURPLE, lw=1.1)
            ax.plot(x, wup, color=ORANGE, lw=1.5, label="WW 带 γ1000（收盘推荐）")
            ax.plot(x, wlo, color=ORANGE, lw=1.5)
            ax.axhline(0, color=GREY, lw=0.6)
            ax.axvline(1.0, color=GREY, lw=0.6, ls=":")
            ax.axvline(C.SB_KI, color=GREY, lw=0.6, ls=":")
            ax.set_ylim(-YB, YB)
            rows += [dict(day=day, ki=int(ki), x=float(xx), tgt=float(t_ * 100), gam=float(gg), at_cap=int(c_), hidden=int(hd_), half=float(h_ * 100), half100=float(h_ * GR * 100),
                          wlo=float(a1), wup=float(a2), wlo100=float(b1), wup100=float(b2), zak_half=float(zh_ * 100), zak_shift=float(zs), zlo=float(z1), zup=float(z2))
                     for xx, t_, gg, c_, hd_, h_, a1, a2, b1, b2, zh_, zs, z1, z2 in zip(x, dc, g, atcap, hide, H, wlo, wup, wlo2, wup2, zh, zmid, zlo, zup)]
        axes[0, j].set_title(lab)
        axes[1, j].set_xlabel("S / S0")
    axes[0, 0].set_ylabel("没敲入：带 - δ（持股数量 %）")
    axes[1, 0].set_ylabel("已敲入：带 - δ（持股数量 %）")
    hs, ls_ = [], []
    for a_ in axes.ravel():
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            if l_ not in ls_:
                hs.append(h_); ls_.append(l_)
    order = [l_ for l_ in ("Zakamouline 带 γ30（对照）", "Zakamouline 带中心（偏离 δ）", "WW 带 γ100（盘中推荐）", "WW 带 γ1000（收盘推荐）", "δ 顶在 2 倍上限（200%），不画带") if l_ in ls_]
    fig.legend([hs[ls_.index(l_)] for l_ in order], order, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.075))
    save(fig, "band_static.png")
    pd.DataFrame(rows).to_csv(TAB / "band_static_curves.csv", index=False, encoding="utf-8-sig")
    return cp


def fig_vol_pnl():
    """11-15 用户："归因什么的，报价vol和realized vol也没写吧"。711 只 1 月起息的 4266 份（同归因表）：
    左 = 报价 vol（起息日定票息用的 σ0，contracts.csv 的 sigma0）对实现 vol（存续期内日对数收益的年化标准差，rv）；
    右 = 每日对冲每份总盈亏（base_decomp.csv 的 total，bp）对"实现 − 报价"，折线 = 按横轴分 20 档的平均。"""
    C = pd.read_csv(P30 / "contracts.csv", dtype={"window": str, "code": str})
    D = pd.read_csv(P30 / "base_decomp.csv")
    assert len(C) == len(D) and (C.set.values == D.set.values).all()
    m = (C.grp == "711 1 月起息").values
    s0, rv, tot = C.sigma0.values[m] * 100, C.rv.values[m] * 100, D.total.values[m]
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.5), gridspec_kw=dict(wspace=0.32))
    a = ax[0]
    a.scatter(s0, rv, s=3, color=NAVY, alpha=0.25, lw=0)
    lim = [0, max(np.percentile(s0, 99.5), np.percentile(rv, 99.5)) * 1.05]
    a.plot(lim, lim, color=ORANGE, lw=1.2, label="实现 = 报价")
    a.set_xlim(lim); a.set_ylim(lim)
    a.set_xlabel("报价 vol（起息日，%）"); a.set_ylabel("实现 vol（存续期内，%）")
    a.set_title(f"每份合约一个点：{np.mean(rv > s0):.0%} 的合约实现 vol 高于报价", fontsize=9)
    a.legend(fontsize=8, loc="upper left")
    a = ax[1]
    dv = rv / s0                                                         # 11-15：跟归因表的分档一致，用比值
    a.scatter(dv, tot, s=3, color=NAVY, alpha=0.2, lw=0, label="每份合约")
    q = pd.qcut(dv, 20, labels=False)
    g = pd.DataFrame(dict(q=q, dv=dv, t=tot)).groupby("q").mean()
    a.plot(g.dv, g.t, color=ORANGE, lw=1.6, marker="o", ms=3, label="按横轴分 20 档的平均")
    a.axhline(0, color=GREY, lw=0.6); a.axvline(1, color=GREY, lw=0.6)
    a.set_xlim(np.percentile(dv, [0.5, 99.5])); a.set_ylim(np.percentile(tot, [1, 99.5]))
    a.set_xlabel("实现 vol ÷ 报价 vol"); a.set_ylabel("每日对冲：每份总盈亏（bp）")
    a.set_title("实现波动高于报价就多赚", fontsize=9)
    a.legend(fontsize=8, loc="upper left")
    save(fig, "vol_pnl.png")
    return dict(share_above=float(np.mean(rv > s0)), s0=float(s0.mean()), rv=float(rv.mean()))


def tab_delta_cap():
    """11-15 用户："基准为什么还有净delta？"→"拆成这两项吧"。每日对冲的 delta 净额 = Σ（昨天收盘的持仓 − 期权真实 delta）× 今天 Δ(S/S0)。
    持仓 = 截在 ±2 倍的 δ，除了涨跌停、停牌那几天；这里算"截在 2 倍"那一部分：Σ（clip(δ, ±2) − δ）× Δx（期权 delta 用 final_b 数据里没截的 dx），
    其余（涨跌停、停牌等）= 报告里的 delta 净额 − 这一部分。只算 711 只 1 月起息（结局表的样本）。
    11-15 晚用户："delta净额我之前说了拆成2倍cap和涨跌停"：改成两项都直接算，并逐份核对 上限 + 涨跌停 = base_decomp 的 delta 净额。
    同时修正一处错误：原来 Δx 用 final_b 的 x，敲出当天 x 被重置成 1（第二天以后又接着走），敲出当天的涨跌算错了，
    敲出前一天顶在 2 倍上限的 68 份上限那部分算错（例：000021 2024 年，敲出日真实 S/S0 = 1.0606，x 记成 1.0000）。现在价格、目标、涨跌停、mask
    都用回测引擎的数组（final_nn179.load_real，跟 base_decomp 同一份），只从 final_b 取没截过的 delta（dx）。
    上限 = Σ（截过的 δ − 没截的 δ）× ΔS；涨跌停 = Σ（实际持仓 − 截过的 δ）× ΔS，实际持仓按 final_intraday178.pnl 的 daily 逐日推（涨停不加仓、跌停不减仓）。
    停牌：回测按股票自己的交易日计时，停牌期间没有行，不单独产生 delta 净额。"""
    from src import final_b as FB
    from src import final_nn179 as NN
    from src import final_core as FCo
    from src import config as C
    assert FCo.LIMITS
    g, meta = FB.load("real")
    B, mB, _ = NN.load_real("sb_final_real")
    key = lambda m_: (m_["sample"].astype(str) + "|" + m_.kind.astype(str) + "|" + m_.code.astype(str).str.zfill(6) + "|" + m_.window.astype(str)).values
    selB = ((mB["sample"].astype(str) == "711") & (mB.kind == "1 月起息")).values
    pos = pd.Series(np.arange(len(meta)), index=key(meta))
    assert pos.index.is_unique
    j = pos.reindex(key(mB)[selB]).values
    assert not np.isnan(j).any()
    j = j.astype(int)
    S, tgt, lim, msk = (B[k].numpy()[selB].astype(np.float64) for k in ("S", "delta", "lim", "mask"))
    T = min(S.shape[1], g["dx"].shape[1])
    S, tgt, lim, msk = S[:, :T], tgt[:, :T], lim[:, :T], msk[:, :T]
    dx = g["dx"][j][:, :T].astype(np.float64)
    live = msk > 0
    assert np.abs(np.where(live, tgt - np.clip(dx, -C.DELTA_CAP, C.DELTA_CAP), 0)).max() < 1e-5       # 引擎的目标就是截过的 delta
    q = np.zeros_like(S); qin = np.zeros(len(S))
    for t in range(T):                                                    # 同 final_intraday178.pnl 的 daily（只在收盘、调到截过的 δ）
        qq = np.clip(tgt[:, t], -C.DELTA_CAP, C.DELTA_CAP)
        qq = np.where(lim[:, t] > 0, np.minimum(qq, qin), qq)
        qq = np.where(lim[:, t] < 0, np.maximum(qq, qin), qq)
        qq = np.where(live[:, t], qq, qin)
        q[:, t] = qq; qin = qq
    dS = np.zeros_like(S); dS[:, 1:] = S[:, 1:] - S[:, :-1]
    prev = lambda a_: np.concatenate([np.zeros((len(a_), 1)), a_[:, :-1]], 1)
    cap_g, lim_g = prev(tgt - dx), prev(q - tgt)
    out = pd.DataFrame(dict(code=mB.code.astype(str).str.zfill(6).values[selB], window=mB.window.astype(str).values[selB],
                            cap_part=np.where(live, cap_g * dS, 0.0).sum(1) * 1e4, cap_days=np.where(live, np.abs(cap_g) > 1e-9, False).sum(1),
                            lim_part=np.where(live, lim_g * dS, 0.0).sum(1) * 1e4, lim_days=np.where(live, np.abs(lim_g) > 1e-9, False).sum(1)))
    # 核对：上限 + 涨跌停 = final_report30 的 base_decomp 里每日对冲的 delta 净额（同一份合约）
    BD = pd.read_csv(P30 / "base_decomp.csv")
    bd = BD[BD.set == "sb_final_real"].sort_values("i")
    assert (bd.i.values == np.arange(len(mB))).all()
    out["delta_net"] = bd.delta_net.values[selB]
    res = out.delta_net - out.cap_part - out.lim_part
    print(f"711 只 1 月起息 {len(out)} 份：delta 净额 {out.delta_net.mean():+.3f} = 上限 {out.cap_part.mean():+.3f} + 涨跌停 {out.lim_part.mean():+.3f}；"
          f"逐份剩余最大 {res.abs().max():.4f}bp")
    assert res.abs().max() < 0.05, res.abs().max()
    out.to_csv(TAB / "delta_cap.csv", index=False, encoding="utf-8-sig")
    return out


def fig_gain195():
    """第 195 步（11-15 用户："加一页"）：两条推荐的偏离盈亏按起息批次拆开。左 = 盘中推荐：昨天收盘带过来的持仓差、开盘那一笔、10:00–14:30 各笔；
    右 = 收盘推荐（只在收盘调，全是带过来的持仓差）。读 p3/final_gain195/extra.csv。"""
    X = pd.read_csv(P3 / "final_gain195" / "extra.csv")
    W = ["2021", "2022", "2023", "2024", "2025", "last1y"]
    lab = [w if w != "last1y" else "近 1 年" for w in W]
    g = lambda rr, part: X[(X.rule == rr) & (X.what == "按成交时点") & (X.part == part) & (X.state == "全部")].iloc[0][W].values.astype(float)
    xx = np.arange(len(W))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), gridspec_kw=dict(wspace=0.25))
    ax = axes[0]
    parts = [("开盘那一笔", ORANGE), ("10:00–14:30 各笔", PURPLE), ("带过来的差（昨天收盘持仓的差）", NAVY)]
    pos, neg = np.zeros(len(W)), np.zeros(len(W))
    tot = np.zeros(len(W))
    for pn, col in parts:
        v = g("A", pn)
        ax.bar(xx, v, 0.6, bottom=np.where(v >= 0, pos, neg), color=col, label={"带过来的差（昨天收盘持仓的差）": "前一天收盘留下的持仓差"}.get(pn, pn + "调仓" if pn == "开盘那一笔" else pn.replace("各笔", "各笔调仓")))
        pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0); tot += v
    ax.scatter(xx, tot, color="black", s=14, zorder=4, label="合计（不含资金成本差）")
    ax.set_title("盘中推荐（WW γ100）的偏离盈亏，按起息批次")
    ax = axes[1]
    v = g("B", "带过来的差（昨天收盘持仓的差）")
    ax.bar(xx, v, 0.6, color=TEAL, label="前一天收盘留下的持仓差（只在收盘调）")
    ax.set_title("收盘推荐（WW γ1000）的偏离盈亏，按起息批次")
    for a_ in axes:
        a_.axhline(0, color=GREY, lw=0.6)
        a_.set_xticks(xx); a_.set_xticklabels(lab, fontsize=8)
        a_.set_ylabel("bp / 份，相对每日对冲", fontsize=8)
        a_.legend(fontsize=7, loc="upper left", frameon=False)
        lo_, hi_ = a_.get_ylim(); a_.set_ylim(lo_, hi_ + (hi_ - lo_) * 0.35)
    save(fig, "gain195.png")



def fig_gain_parts():
    """11-15 晚用户："后几页讲的很乱……方法没讲清楚……文字没有跟图"：两条推荐的多赚拆成五块（偏离盈亏按持仓差什么时候产生拆三块，加省下的手续费、冲击）。
    偏离盈亏三块读 p3/final_gain195/extra.csv（711 只 1 月起息）；省下的手续费、冲击读 rule_attrib.csv。资金成本差（+0.2 / +0.1）不画，正文注明。"""
    X = pd.read_csv(P3 / "final_gain195" / "extra.csv")
    R = pd.read_csv(TAB / "rule_attrib.csv").set_index("rule")
    g = lambda rr, part: float(X[(X.rule == rr) & (X.what == "按成交时点") & (X.part == part) & (X.state == "全部")].per_contract.iloc[0])
    parts = [("开盘那一笔调仓", ORANGE, lambda rr, r_: g(rr, "开盘那一笔")), ("10:00–14:30 各笔调仓", PURPLE, lambda rr, r_: g(rr, "10:00–14:30 各笔")),
             ("前一天收盘留下的持仓差", NAVY, lambda rr, r_: g(rr, "带过来的差（昨天收盘持仓的差）")),
             ("省下的手续费", "#8c9aa8", lambda rr, r_: R.loc[r_].fee_saved), ("省下的冲击", "#c9b28f", lambda rr, r_: R.loc[r_].impact_saved)]
    rows = [("B", B, "收盘推荐\nWW γ1000（只在收盘）"), ("A", A, "盘中推荐\nWW γ100（每 30 分钟）")]
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    for yi, (rr, r_, lab) in enumerate(rows):
        pos, neg = 0.0, 0.0
        for nm, col, fn in parts:
            v = fn(rr, r_)
            left = pos if v >= 0 else neg
            ax.barh(yi, v, left=left, color=col, height=0.55, label=nm if yi == 1 else None)
            light = col in ("#8c9aa8", "#c9b28f")
            if abs(v) >= 1.5:
                ax.text(left + v / 2, yi, f"{v:+.1f}", ha="center", va="center", fontsize=7.5, color="black" if light else "white")
            elif abs(v) >= 0.3:                                          # 11-16：窄的那段标在柱子上方
                ax.text(left + v / 2, yi + 0.36, f"{v:+.1f}", ha="center", va="bottom", fontsize=6.8, color="black")
            if v >= 0:
                pos += v
            else:
                neg += v
        ax.text(pos + 0.6, yi, f"多赚 {R.loc[r_].gain:+.1f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[2] for r in rows], fontsize=8)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlim(-4, 33)
    ax.set_xlabel("相对每日对冲，bp / 份（711 只 1 月起息）", fontsize=8)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=5, frameon=False, handlelength=1.2, columnspacing=1.0)
    save(fig, "gain_parts.png")


def fig_batch_ki():
    """11-15 晚：按起息批次的多赚（柱）和每批敲入过的合约占比（折线），看多赚是不是跟着敲入走。"""
    W = pd.read_csv(TAB / "windows_主口径.csv", dtype={"window": str})
    C = pd.read_csv(P30 / "contracts.csv", dtype={"window": str})
    C = C[C.grp == "711 1 月起息"]
    Ws = ["2021", "2022", "2023", "2024", "2025", "last1y"]
    lab = [w if w != "last1y" else "近 1 年" for w in Ws]
    ga = W[W.rule == A].set_index("window").gain.reindex(Ws).values
    gb = W[W.rule == B].set_index("window").gain.reindex(Ws).values
    ki = C.groupby("window").ki.mean().reindex(Ws).values * 100
    ko1 = C.assign(k=(C.outcome == "第 1 个月敲出")).groupby("window").k.mean().reindex(Ws).values * 100
    xx = np.arange(len(Ws))
    fig, (ax, a2) = plt.subplots(2, 1, figsize=(6.6, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[2.1, 1], hspace=0.12))
    ax.bar(xx - 0.18, ga, 0.36, color=PURPLE, label="盘中推荐")
    ax.bar(xx + 0.18, gb, 0.36, color=TEAL, label="收盘推荐")
    for x_, v in list(zip(xx - 0.18, ga)) + list(zip(xx + 0.18, gb)):
        ax.text(x_, v + (2 if v >= 0 else -2), f"{v:+.0f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylabel("多赚（bp / 份）", fontsize=8)
    ax.set_ylim(-42, 98)
    ax.legend(fontsize=7.5, loc="upper left", frameon=False, ncol=2)
    a2.bar(xx - 0.18, ki, 0.36, color=NAVY, label="敲入过的合约")
    a2.bar(xx + 0.18, ko1, 0.36, color="#b8b8b8", label="第 1 个月就敲出的合约")
    for x_, v in list(zip(xx - 0.18, ki)) + list(zip(xx + 0.18, ko1)):
        a2.text(x_, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.5)
    a2.set_ylim(0, 150); a2.set_ylabel("占比（%）", fontsize=8)
    a2.legend(fontsize=7, loc="upper left", frameon=False, ncol=2)
    a2.set_xticks(xx); a2.set_xticklabels(lab, fontsize=8)
    save(fig, "batch_ki.png")


def fig_batch_parts():
    """11-16 用户"按这个改"（最后四页用同一套拆法）：每批两根柱（左 = 盘中推荐，右 = 收盘推荐），按第 13 页的五块叠起来
    （前一天收盘留下的持仓差、开盘那一笔、10:00–14:30 各笔读 p3/final_gain195/extra.csv 的分批列；省下的手续费、冲击按 base_decomp.csv 逐份算再按批平均）；
    下图是每批敲入过、第 1 个月就敲出的占比。黑色短横 = 多赚合计（windows_主口径.csv）；没画的资金成本差每批 |·| < 0.4bp（自查）。"""
    W = pd.read_csv(TAB / "windows_主口径.csv", dtype={"window": str})
    C = pd.read_csv(P30 / "contracts.csv", dtype={"window": str})
    BD = pd.read_csv(P30 / "base_decomp.csv")
    assert len(BD) == len(C) and (BD.set.values == C.set.values).all()
    X = pd.read_csv(P3 / "final_gain195" / "extra.csv")
    m = (C.grp == "711 1 月起息").values
    Ws = ["2021", "2022", "2023", "2024", "2025", "last1y"]
    lab = [w if w != "last1y" else "近 1 年" for w in Ws]
    xp = lambda rr, part, w: float(X[(X.rule == rr) & (X.what == "按成交时点") & (X.part == part) & (X.state == "全部")][w].iloc[0])
    PARTS = [("开盘那一笔调仓", ORANGE, "开盘那一笔"), ("10:00–14:30 各笔调仓", PURPLE, "10:00–14:30 各笔"), ("前一天收盘留下的持仓差", NAVY, "带过来的差（昨天收盘持仓的差）"),
             ("省下的手续费", "#8c9aa8", "fee"), ("省下的冲击", "#c9b28f", "imp")]          # 11-16：顺序同第 13 页
    fig, (ax, a2) = plt.subplots(2, 1, figsize=(7.4, 4.1), sharex=True, gridspec_kw=dict(height_ratios=[2.4, 1], hspace=0.12))
    xx = np.arange(len(Ws))
    rows = []
    for k, (rr, rule, dx) in enumerate((("A", A, -0.2), ("B", B, 0.2))):
        fee = (BD.fee - BD[f"fee_{rr}"]).values
        imp = (BD.impact - BD[f"imp_{rr}"]).values
        for i, w in enumerate(Ws):
            s = m & (C.window.values == w)
            vals = [xp(rr, src, w) if src not in ("fee", "imp") else float({"fee": fee, "imp": imp}[src][s].mean()) for _, _, src in PARTS]
            tot = float(W[(W.rule == rule) & (W.window == w)].gain.iloc[0])
            assert abs(tot - sum(vals)) < 0.5, (rr, w, tot, sum(vals))               # 差的是资金成本差
            rows.append(dict(rule=rr, window=w, **{nm: v for (nm, _, _), v in zip(PARTS, vals)}, total=tot))
            pos, neg = 0.0, 0.0
            for (nm, col, _), v in zip(PARTS, vals):
                b0 = pos if v >= 0 else neg
                ax.bar(xx[i] + dx, v, 0.36, bottom=b0, color=col, label=nm if (k == 0 and i == 0) else None, lw=0)
                pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
            ax.plot([xx[i] + dx - 0.2, xx[i] + dx + 0.2], [tot, tot], color="black", lw=1.4)
            ax.text(xx[i] + dx, tot + (2.5 if tot >= 0 else -2.5), f"{tot:+.0f}", ha="center", va="bottom" if tot >= 0 else "top", fontsize=6.8,
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))          # 11-16：贴着黑横写
            ax.text(xx[i] + dx, -58, "盘中" if rr == "A" else "收盘", ha="center", va="bottom", fontsize=6.3, color=MUTED)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylabel("相对每日对冲（bp / 份）", fontsize=8)
    ax.set_ylim(-60, 112)
    ax.legend(fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=5, handlelength=1.1, columnspacing=0.9)
    C1 = C[m]
    ki = C1.groupby("window").ki.mean().reindex(Ws).values * 100
    ko1 = C1.assign(k=(C1.outcome == "第 1 个月敲出")).groupby("window").k.mean().reindex(Ws).values * 100
    a2.bar(xx - 0.18, ki, 0.36, color=RED, alpha=0.8, label="敲入过的合约")
    a2.bar(xx + 0.18, ko1, 0.36, color="#b8b8b8", label="第 1 个月就敲出的合约")
    for x_, v in list(zip(xx - 0.18, ki)) + list(zip(xx + 0.18, ko1)):
        a2.text(x_, v + 2, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.5)
    a2.set_ylim(0, 135); a2.set_yticks([0, 50, 100]); a2.set_ylabel("占比（%）", fontsize=8)
    a2.legend(fontsize=7, loc="upper left", frameon=False, ncol=2)
    a2.set_xticks(xx); a2.set_xticklabels(lab, fontsize=8)
    save(fig, "batch_parts.png")
    pd.DataFrame(rows).to_csv(TAB / "batch_parts.csv", index=False, encoding="utf-8-sig")


YEAR_NOTES = {   # 图上要标的日子：(日期, 标注位置)；文字从 year_story_events.csv 现算（11-16：原来手写的 5.3%、4.5% 跟表里的 5.2%、4.4% 对不上）
    "2024": [("2024-01-22", (150, -36)), ("2024-10-08", (-105, -5)), ("2024-10-09", (55, -62))],
    "2025": [("2025-01-14", (40, -34)), ("2025-04-07", (95, -10))],
}


def _evtxt(e):
    """当天还活着的合约平均：隔夜跳空（|跳空| < 1% 不写）、开盘到收盘的涨跌。"""
    t = [f"{'高开' if e.gap > 0 else '低开'} {abs(e.gap):.1f}%"] if abs(e.gap) >= 1 else []
    return "，".join(t + [f"开盘到收盘{'涨' if e.o2c > 0 else '跌'} {abs(e.o2c):.1f}%"])


def fig_year(w):
    """11-16 用户："一页讲 2024，一页讲 2025"：上 = 当天还活着的合约的 S/S0（中位数、四分位）和累计敲入 / 敲出；下 = 两条推荐每份的累计多赚，加盘中推荐三块的累计（细线，读 year_parts.csv）。
    读 p3/final_gain195/year_story_{w}.csv、year_story_events.csv（src/final_year_story.py）。"""
    R = pd.read_csv(P3 / "final_gain195" / f"year_story_{w}.csv", parse_dates=["date"]).set_index("date")
    EV = pd.read_csv(P3 / "final_gain195" / "year_story_events.csv", parse_dates=["date"]).set_index("date")
    R = R[R.alive >= 10] if w == "2024" else R[R.index <= "2025-12-31"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 4.9), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.15], hspace=0.1))
    a1.fill_between(R.index, R.x25, R.x75, color=NAVY, alpha=0.15, lw=0, label="还活着的合约 S/S0：四分位")
    a1.plot(R.index, R.x50, color=NAVY, lw=1.3, label="中位数")
    a1.axhline(1.0, color=GREY, lw=0.7, ls=":"); a1.axhline(0.75, color=RED, lw=0.7, ls=":")
    a1.text(R.index[-1], 1.005, "敲出线（每 21 个交易日观察） ", fontsize=7, color=GREY, va="bottom", ha="right")
    a1.text(R.index[0], 0.755, " 敲入线 75%", fontsize=7, color=RED, va="bottom")
    a1.set_ylabel("S / S0", fontsize=8)
    b1 = a1.twinx()
    b1.plot(R.index, R.ki_cum * 100, color=RED, lw=1.0, ls="--", label="累计敲入过（右轴，%）")
    b1.plot(R.index, R.ko_cum * 100, color=GREY, lw=1.0, ls="-.", label="累计已敲出（右轴，%）")
    b1.set_ylim(0, 105); b1.set_ylabel("%", fontsize=8); b1.spines["right"].set_visible(True)
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = b1.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    a1.set_ylim(min(0.7, float(R.x25.min()) - 0.02), max(1.08, float(R.x75.max()) + 0.02))
    YP = pd.read_csv(P3 / "final_gain195" / "year_parts.csv", dtype={"win": str}, parse_dates=["date"])          # final_gain195 byday：第 13 页三块按日期
    yp = YP[(YP.rule == "A") & (YP.win == w)].set_index("date").sort_index()
    for k_, nm, col in (("carried", "盘中推荐其中：前一天收盘留下的持仓差", NAVY), ("open", "盘中推荐其中：开盘那一笔调仓", ORANGE), ("intra", "盘中推荐其中：10:00–14:30 各笔调仓", PURPLE)):
        cs = yp[k_].cumsum().reindex(R.index.union(yp.index)).ffill().reindex(R.index).fillna(0.0)
        a2.step(R.index, cs, where="post", color=col, lw=0.8, ls=(0, (4, 1.5)) if k_ == "carried" else "-", alpha=0.9, label=nm)
    a2.step(R.index, R.cumA, where="post", color=BLUE, lw=1.8, label="盘中推荐：每份累计多赚")
    a2.step(R.index, R.cumB, where="post", color=TEAL, lw=1.8, label="收盘推荐：每份累计多赚")
    a2.axhline(0, color=GREY, lw=0.6)
    for dday, off in YEAR_NOTES[w]:
        d_ = pd.Timestamp(dday)
        v, txt = float(EV.loc[d_].gA), _evtxt(EV.loc[d_])
        y = float(R.cumA.loc[d_])
        a2.annotate(f"{d_:%m-%d} {txt}\n盘中推荐当天 {v:+.0f}", xy=(d_, y), xytext=off, textcoords="offset points",
                    fontsize=6.8, ha="center", va="center", color=BLUE, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    a2.set_ylabel("bp / 份，相对每日对冲", fontsize=8)
    h_, l_ = a2.get_legend_handles_labels()
    from matplotlib.lines import Line2D
    blank = Line2D([], [], color="none")
    a2.legend([h_[3], h_[4], blank, h_[0], h_[1], h_[2]], [l_[3], l_[4], "", l_[0], l_[1], l_[2]], fontsize=6.6, loc="upper left", frameon=False, ncol=2)   # 左列两条合计，右列盘中推荐的三块
    lo_, hi_ = a2.get_ylim(); a2.set_ylim(lo_ - (hi_ - lo_) * 0.4, hi_ + (hi_ - lo_) * 0.45)
    import matplotlib.dates as mdates
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    save(fig, f"year_{w}.png")

def fig_band_concept():
    """方法介绍页的示意图（11-14 用户："拿出一些独立的页数来介绍一下条带"）：假想的一段目标 δ（随机游走，不是真实数据），
    不交易带 = 目标 ± 固定半宽；带的持仓 = 把昨天的持仓夹到今天的带里（在带里不动、出带只调到带边）；每日对冲每天调回 δ。"""
    rng = np.random.default_rng(7)
    n, h = 60, 3.0
    t = np.arange(n)
    d = 55 + np.cumsum(rng.normal(0, 1.2, n))
    q = np.empty(n); q[0] = d[0]
    for i in range(1, n):
        q[i] = min(max(q[i - 1], d[i] - h), d[i] + h)
    tr = [i for i in range(1, n) if abs(q[i] - q[i - 1]) > 1e-12]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.fill_between(t, d - h, d + h, color=ORANGE, alpha=0.25, lw=0, label="不交易带（目标 ± 半宽）")
    ax.plot(t, d, color=NAVY, lw=1.3, label="目标持股 δ（每日对冲每天调到这里）")
    ax.step(t, q, where="post", color=PURPLE, lw=1.4, label="带的持仓：带里不动，出带只调到带边")
    ax.scatter(np.array(tr), q[tr], s=14, color=PURPLE, zorder=4, label=f"带的成交：{len(tr)} 天（每日对冲 {n - 1} 天）")
    ax.set_xlabel("交易日（示意）", fontsize=8)
    ax.set_ylabel("持股数量（%，示意）", fontsize=8)
    ax.set_title("示意：不交易带怎么调仓（假想数据）", fontsize=9)
    ax.legend(fontsize=6.8, loc="lower left", ncol=1)
    save(fig, "band_concept.png")
    return len(tr), n - 1


def pick_example():
    """示例合约：sb_final_real 第一块（example_paths 存的 4000 份）里 711 只 1 月起息、敲入后敲出的合约中，起息前 20 日均成交额最大的一份（不按结果挑）。"""
    C = pd.read_csv(P30 / "contracts.csv", dtype={"window": str, "code": str})
    D = pd.read_csv(P30 / "base_decomp.csv")
    z = np.load(P30 / "example_paths.npz")
    n = z["S"].shape[0]
    c = C.iloc[:n].copy()
    c["adv0"] = D.adv0.values[:n]
    c = c[(c.grp == "711 1 月起息") & (c.outcome == "敲入后敲出")]
    return int(c.adv0.idxmax()), c


def fig_band_path():
    from src import stock_pipeline as P
    from src.call_compare import _windows
    from src import final_core as FC
    from src import config as C_
    i, _ = pick_example()
    C = pd.read_csv(P30 / "contracts.csv", dtype={"window": str, "code": str})
    D = pd.read_csv(P30 / "base_decomp.csv")
    r = C.iloc[i]
    z = np.load(P30 / "example_paths.npz")
    code = r.code.zfill(6)
    close, _ = P._load(code)
    t0 = _windows(close, "711", "1 月起息")[r.window][0]
    i0 = close.index.get_loc(t0)
    S, d, hs, lim = z["S"][i], z["delta"][i], z["hs"][i], z["lim"][i]
    e = int(r.end_day)
    n = e + 1
    dates = close.index[i0: i0 + n]
    S0 = S[0]
    w = hs * (FC.LAM_BAR / C_.FEE_SELL) ** (1 / 3) * 100                 # 11-14：按股数（股数 ÷ (名义本金 ÷ 起息价)，%），不乘 S/S0
    nd = {k: (z[k][i] - np.clip(d, -C_.DELTA_CAP, C_.DELTA_CAP)) * 100 for k in ("q_base", "q_A", "q_B")}
    tgt = np.clip(d, -C_.DELTA_CAP, C_.DELTA_CAP) * 100
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 6.9), sharex=True, gridspec_kw=dict(height_ratios=[0.8, 1.5, 1.0, 1.0], hspace=0.36))
    ax = axes[0]
    ax.plot(dates, S[:n] / S0, color=NAVY, lw=1.1, label="S / S0")
    ax.axhline(1.0, color=GREY, lw=0.6, ls=":"); ax.axhline(C_.SB_KI, color=GREY, lw=0.6, ls=":")
    ax.set_ylabel("S / S0")
    ax.legend(fontsize=7, loc="upper left")
    # 绝对位置：目标持股（= 每日对冲的持仓）、WW 带、规则 A / B 的收盘持仓（11-13 用户："还需要看到 delta 曲线以及条带"）
    cap = C_.DELTA_CAP
    dc = np.clip(d, -cap, cap)
    hsw = hs * (FC.LAM_BAR / C_.FEE_SELL) ** (1 / 3)
    blo, bup = np.clip(dc - hsw, -cap, cap) * 100, np.clip(dc + hsw, -cap, cap) * 100
    blo2, bup2 = np.clip(dc - hsw * GR, -cap, cap) * 100, np.clip(dc + hsw * GR, -cap, cap) * 100       # 11-14：盘中推荐的 γ100 带
    ax = axes[1]
    qB, qA = z["q_B"][i][:n] * 100, z["q_A"][i][:n] * 100

    def draw(a):
        a.fill_between(dates, blo2[:n], bup2[:n], color=PURPLE, alpha=0.12, lw=0, label="WW 带 γ100（盘中推荐，收盘状态）")
        a.fill_between(dates, blo[:n], bup[:n], color=ORANGE, alpha=0.3, lw=0, label="WW 带 γ1000（收盘推荐）")
        a.plot(dates, tgt[:n], color=NAVY, lw=1.2, label="目标持股 = delta（= 每日对冲的持仓）")
        a.plot(dates, qB, color=TEAL, lw=1.0, label="收盘推荐的持仓")
        a.plot(dates, qA, color=PURPLE, lw=1.0, ls="--", label="盘中推荐收盘时的持仓")
    draw(ax)
    ax.set_ylabel("持股数量（%）")
    k0 = quiet_window(tgt[:n][: int(np.argmax(z["ki"][i][:n] > 0.5))], 8)          # 敲入前 δ 变化最小的 8 个交易日（只为看清带，不影响结果）
    zw = np.zeros(n, bool); zw[k0: k0 + 8] = True
    zoom(ax, draw, dates[zw][0], dates[zw][-1], [blo2[:n][zw], bup2[:n][zw], qA[zw], qB[zw]], [0.42, 0.04, 0.3, 0.47], dates=True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7, ncol=4)
    name = {"000651": "格力电器", "002475": "立讯精密"}.get(code, code)
    wl = "近 1 年那批" if r.window == "last1y" else f"{r.window} 年 1 月起息"
    axes[0].set_title(f"实例：{name}（{code}）{wl}的一份（{dates[0]:%Y-%m-%d} 起息），敲入后敲出（第 {e} 个交易日）")
    kiv = z["ki"][i][:n] > 0.5
    if kiv.any():
        for a_ in axes:
            a_.axvline(dates[int(np.argmax(kiv))], color=RED, lw=0.8, ls="--")
    ko_lines(list(axes), dates, n)
    axes[0].legend(fontsize=7, loc="upper left")
    sl = slice(0, n)
    for ax, k, col, lab, ww_, wl_ in ((axes[2], "q_B", TEAL, "收盘推荐（WW γ1000，只在收盘）：持仓 - 目标", w, "WW 带 γ1000"),
                                      (axes[3], "q_A", PURPLE, "盘中推荐（WW γ100，每 30 分钟可以调）：收盘时持仓 - 目标", w * GR, "WW 带 γ100")):
        ax.fill_between(dates, -ww_[sl], ww_[sl], color=ORANGE if k == "q_B" else PURPLE, alpha=0.16, lw=0, label=wl_)
        ax.plot(dates, nd[k][sl], color=col, lw=1.0, label=lab)
        up = lim[sl] != 0
        ax.scatter(dates[up], nd[k][sl][up], s=14, marker="^", color=RED, zorder=4, label="收盘涨跌停")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_ylabel("持股数量 %")
        hi_ = max(np.nanmax(np.abs(nd[k][sl])), np.nanmax(ww_[sl])) * 1.2
        ax.set_ylim(-hi_, hi_)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7, ncol=3)
    save(fig, "band_path.png")
    x = D.iloc[i]
    return dict(code=code, name=name, window=r.window, end=e, ki_day=None, pnl_base=x.total, pnl_A=x.p_A, pnl_B=x.p_B, td_base=x.td_base, td_A=x.td_A, td_B=x.td_B,
                start=str(dates[0].date()), stop=str(dates[-1].date()), n_lim=int((lim[sl] != 0).sum()))


def _cat(r):
    if r["cat"] == "公式带" and (str(r["rule"]).startswith("每 ") or str(r["rule"]).startswith("股价容忍")):
        return "按时间或股价调"                                          # 11-16：跟第 3、11 页表的类别一致（每 N 天、股价容忍带不是带）
    if r["cat"] != "机器学习":
        return r["cat"]
    if r["show"].startswith("HedgeNet"):
        return "HedgeNet"
    if r["show"].startswith("DDPG"):
        return "DDPG"
    real = any(t in r["show"] for t in ("_v5", "_ft", "_v6"))
    return "不交易带网络（真实训·去漂移）" if real else "不交易带网络（模拟训）"


CAT_STYLE = {"基准": (NAVY, "s"), "公式带": (ORANGE, "o"), "按时间或股价调": ("#8c6d31", "h"), "止盈止损": (MUTED, "X"), "大事件": ("#c2185b", "p"), "回归": (GREEN, "D"), "HedgeNet": (TEAL, "v"),
             "不交易带网络（模拟训）": (PURPLE, "^"), "不交易带网络（真实训·去漂移）": (RED, "*"), "DDPG": (BLUE, "P")}


def fig_frontier():
    s = pd.read_csv(TAB / "frontier_主口径.csv")
    s = s[~s.rule.map(daily_rebal) & ~s.rule.map(dropped_net)]          # 11-14：不画每天调仓的、训练时 vol 不按天更新的
    _fs = ROOT / "outputs" / "report_stop202" / "frontier_extra_sb.csv"  # 11-18 第 208 步：不画只止损的，画止盈 + 止损、WW 带 + 大事件前调回 δ（src/final_tab208.py）
    if _fs.exists():
        s = pd.concat([s, pd.read_csv(_fs)[list(s.columns)]], ignore_index=True)
    s["c"] = s.apply(_cat, axis=1)
    s["intra"] = s.ver == "每 30 分钟"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(wspace=0.22))
    for ax, col in ((axes[0], "dcvar5"), (axes[1], "err")):
        for c, (colr, m) in CAT_STYLE.items():
            for intra in (False, True):
                h = s[(s.c == c) & (s.intra == intra)]
                if not len(h):
                    continue
                cn = {"公式带": "不交易带", "回归": "回归 + WW 带", "HedgeNet": "HedgeNet + WW 带", "止盈止损": "止盈 + 止损", "大事件": "WW 带 + 大事件前调回 δ"}.get(c, c)          # 11-15：类别名跟第 2 页一致
                lab = (("每 30 分钟调到 δ" if intra else "每日对冲（基准）") if c == "基准" else f"{cn}（{'每 30 分钟' if intra else '只在收盘'}）")
                ax.scatter(h[col], h.gain, marker=m, s=70 if m == "*" else 32, facecolor=colr if intra else "white", edgecolor=colr, linewidth=1.0, zorder=3, label=lab)
        OFF = {"dcvar5": {A: ((40, 30), "left"), B: ((-10, 30), "right"), DAILY: ((-14, -24), "right")},
               "err": {A: ((95, 10), "left"), B: ((26, -20), "left"), DAILY: ((14, -24), "left")}}[col]          # 11-16：盘中推荐的标注不压别的点          # 11-15：标注离开圈、加引线
        for rr, tx in ((A, "盘中推荐"), (B, "收盘推荐"), (DAILY, "基准")):
            x0 = s[s.rule == rr].iloc[0]
            ax.scatter([x0[col]], [x0.gain], s=150, facecolor="none", edgecolor="black", linewidth=1.0, zorder=5)
            off, ha = OFF[rr]
            ax.annotate(f"{tx}（{int(x0.pos)}/{int(x0.n_win)} 批为正）" if rr != DAILY else tx, (x0[col], x0.gain), fontsize=7.5, xytext=off,
                        ha=ha, textcoords="offset points", fontweight="bold", arrowprops=dict(arrowstyle="-", color="black", lw=0.6, shrinkA=0, shrinkB=6))
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_ylabel("平均多赚（bp / 份，相对每日对冲）", fontsize=8)
    core = s[(s.c != "DDPG") & ~s.c.str.startswith("止损线")]                          # 11-17：止损线离得远，不按它定坐标范围，图外的在图上注明
    for ax, col in ((axes[0], "dcvar5"), (axes[1], "err")):
        lo_x = core[col].min()
        out_ = core[core[col] < -150] if col == "dcvar5" else core.iloc[:0]           # 11-16：HedgeNet-1 在 −253，把横轴拉得太宽
        if len(out_):
            lo_x = core[col][core[col] >= -150].min()
            ax.text(0.01, 0.02, "、".join(f"{readable(r_.show).split('｜')[0]} 在 {r_[col]:.0f}" for _, r_ in out_.iterrows()) + "（图外）",
                    transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5, color=MUTED)
        xr = core[col].max() - lo_x; yr = core.gain.max() - core.gain.min()
        ax.set_xlim(lo_x - 0.08 * xr, core[col].max() + 0.08 * xr)
        ax.set_ylim(core.gain.min() - 0.1 * yr, core.gain.max() + 0.12 * yr)
        st_ = s[s.c.str.startswith("止损线")]
        x0_, x1_ = ax.get_xlim(); y0_, y1_ = ax.get_ylim()
        out_s = st_[(st_[col] < x0_) | (st_[col] > x1_) | (st_.gain < y0_) | (st_.gain > y1_)]
        if len(out_s):
            ax.text(0.01, 0.98, f"带教的止损线 {len(out_s)} / {len(st_)} 个点在图外：{'最差 5% 变化' if col == 'dcvar5' else '对冲误差'} {out_s[col].min():.0f}～{out_s[col].max():.0f}、"
                    f"平均多赚 {out_s.gain.min():+.0f}～{out_s.gain.max():+.0f}（见下表）", transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=MUTED,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0), zorder=7)
        if (s.c == "DDPG").any():
            ax.text(0.99, 0.02, "DDPG 4 个点在图外（标准差 1720–4108，第 7 页）", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=MUTED)
    axes[0].axvline(0, color=GREY, lw=0.6)
    axes[0].set_xlabel("最差 5% 合约的平均盈亏变化（bp / 份，越往右尾部越好）", fontsize=8)
    axes[0].set_title("收益与尾部")
    e0 = float(s[s.rule == DAILY].err.iloc[0])
    axes[1].axvline(e0, color=GREY, lw=0.6)
    xl = axes[1].get_xlim()
    xs_ = np.array(xl)
    axes[1].plot(xs_, 1.5 * (xs_ - e0), color=MUTED, lw=0.9, ls="--", zorder=1, label="得分跟每日对冲相等（线上方得分更高）")   # 11-15：得分 = 均值 − 1.5 × 标准差；711 只每批份数相同，逐批平均 = 合起来的均值
    axes[1].set_xlim(xl)
    axes[1].set_xlabel("对冲误差 = 每份合约总盈亏的标准差（bp / 份，越往左越稳）", fontsize=8)
    axes[1].set_title("收益与对冲误差（均值和标准差的前沿）")
    h, l = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    h, l = h + [h1[-1]], l + [l1[-1]]
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.05))          # 11-17：加了止损线以后结果页排不下，图例往上挪
    fig.subplots_adjust(bottom=0.24)
    save(fig, "frontier.png")


NETTAG = [("_v11", "模拟训"), ("_v10", "模拟训·30 分钟"), ("_v6", "真实训·分块重抽样"), ("_v5", "真实训·去漂移"), ("_v2", "模拟训·收盘"), ("_ft", "预训练 + 真实微调")]


def readable(t):
    """11-14 用户："尽量把v什么去掉，要能看懂"：网络族的代号换成怎么训的。同 report/build_sb30b.py 的 readable。"""
    import re
    t = str(t)
    for tok, nm in NETTAG:
        t = re.sub(rf"不交易带 {tok} 集成", f"不交易带网络（{nm}）", t)
        t = re.sub(rf"不交易带 {tok} 种子 (\d)", rf"不交易带网络（{nm}，种子 \1）", t)
        t = re.sub(rf"(?<![A-Za-z0-9]){tok}(?![A-Za-z0-9])", f"「{nm}」", t)
    return t.replace("WW γ100｜每 30 分钟", "盘中推荐 WW γ100｜每 30 分钟").replace("WW γ1000｜收盘", "收盘推荐 WW γ1000｜收盘")


def SHOWN(r):
    return (readable(r).replace("｜收盘", "（只在收盘）").replace("｜每 30 分钟", "（每 30 分钟）").replace("每日 delta（基准）", "每日对冲")
            .replace("Relaxed Hull-White", "放宽的 Hull-White").replace("调到 delta", "调到 δ"))   # 11-15：跟正文的叫法一致


FAMORD = ["每日", "每 30 分钟调到", "WW γ", "Zakamouline", "LMKW", "每 ", "delta 容忍", "固定带宽", "股价容忍", "Delta-only", "Delta-Vega-Vanna", "Delta-Vega-Gamma", "Hull-White", "Relaxed",
          "HedgeNet", "不交易带 _v11", "不交易带 _v6", "不交易带 _v5"]


def _ord(r):
    """同 report/build_sb30b.py 的 _ord：按第 2 页的方法顺序，同一种方法先只在收盘、再每 30 分钟，参数从小到大。"""
    import re
    k = next((i for i, f_ in enumerate(FAMORD) if r.startswith(f_)), len(FAMORD))
    m = re.search(r"[γηH h](\d+(?:\.\d+)?)", r.split("｜")[0])
    return (k, float(m.group(1)) if m else 0.0, 0 if r.endswith("｜收盘") else 1, r)


def fig_rule_decomp():
    t = pd.read_csv(TAB / "rule_attrib.csv")
    keep = (t["cat"] == "公式带") | t.rule.str.startswith("每 30 分钟") | ((t["cat"] == "回归") & t.rule.str.contains("WW")) | \
           ((t["cat"] == "机器学习") & (t.ver == "每 30 分钟"))
    t = t[keep & (t.rule != DAILY) & ~t.rule.map(daily_rebal) & ~t.rule.map(dropped_net)]      # 11-14：去掉每天调仓的（前馈 _v6 的每 30 分钟版）
    t = t.loc[sorted(t.index, key=lambda i_: _ord(t.rule[i_]), reverse=True)]                     # 11-15：按第 2 页的方法顺序（从上到下），不按多赚排
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5.0, 7.4))
    pos_left = np.zeros(len(t)); neg_left = np.zeros(len(t))
    fs = t.fee_saved.where(t.fee_saved.notna(), t.cost_saved)
    isv = t.impact_saved.fillna(0.0)
    for v, c, lab in ((t.exposure.values, PURPLE, "偏离盈亏"), (fs.values, NAVY, "省下的手续费"), (isv.values, ORANGE, "省下的冲击")):
        left = np.where(v >= 0, pos_left, neg_left)
        ax.barh(y, v, left=left, color=c, height=0.65, label=lab)
        pos_left = pos_left + np.where(v >= 0, v, 0); neg_left = neg_left + np.where(v < 0, v, 0)
    ax.scatter(t.gain, y, color="black", s=12, zorder=4, label="多赚（三项之和）")
    for yi, g, right in zip(y, t.gain, pos_left):
        ax.text(max(g, right) + 1, yi, f"{g:+.0f}", va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([SHOWN(r) for r in t.rule], fontsize=7.5)
    for tl, r in zip(ax.get_yticklabels(), t.rule):
        if r in (A, B):
            tl.set_fontweight("bold"); tl.set_color(RED)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("相对每日对冲，bp / 份（数字 = 多赚）", fontsize=8)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title("各规则多赚的钱从哪来")
    save(fig, "rule_decomp.png")


def fig_rule_decomp_ab():
    """11-15 晚用户："从14页开始就不要讲其他规则了，重点讲一下这两个规则"：归因页只画两条推荐，多赚拆成偏离盈亏、省下的手续费、省下的冲击。"""
    t = pd.read_csv(TAB / "rule_attrib.csv").set_index("rule").loc[[B, A]]
    lab = {A: "盘中推荐：WW γ100（每 30 分钟）", B: "收盘推荐：WW γ1000（只在收盘）"}
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5.6, 1.9))
    pos_left = np.zeros(len(t)); neg_left = np.zeros(len(t))
    for v, c, nm in ((t.exposure.values, PURPLE, "偏离盈亏"), (t.fee_saved.values, NAVY, "省下的手续费"), (t.impact_saved.values, ORANGE, "省下的冲击")):
        left = np.where(v >= 0, pos_left, neg_left)
        ax.barh(y, v, left=left, color=c, height=0.55, label=nm)
        for yi, l_, v_ in zip(y, left, v):
            if abs(v_) >= 2.0:
                ax.text(l_ + v_ / 2, yi, f"{v_:+.1f}", va="center", ha="center", fontsize=7.5, color="white")
        pos_left = pos_left + np.where(v >= 0, v, 0); neg_left = neg_left + np.where(v < 0, v, 0)
    for yi, g_, right in zip(y, t.gain, pos_left):
        ax.text(right + 0.6, yi, f"多赚 {g_:+.1f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([lab[r] for r in t.index], fontsize=8)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlim(min(0, neg_left.min()) - 1, pos_left.max() + 9)
    ax.set_xlabel("相对每日对冲，bp / 份", fontsize=8)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, frameon=False)
    ax.set_title("两条推荐多赚的钱从哪来", fontsize=9)
    save(fig, "rule_decomp_ab.png")

def fig_windows():
    w = pd.read_csv(TAB / "windows_主口径.csv", dtype={"window": str})
    order = ["2021", "2022", "2023", "2024", "2025", "last1y"]
    lab = [o if o != "last1y" else "近 1 年" for o in order]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.8))
    xx = np.arange(len(order))
    for ax, col, title in ((axes[0], "gain", "平均多赚（bp / 份）"), (axes[1], "dcvar5", "最差 5% 合约的变化（bp / 份）")):
        for k, (r, c, l) in enumerate(((A, PURPLE, LA), (B, TEAL, LB))):
            v = w[w.rule == r].set_index("window").reindex(order)[col]
            ax.bar(xx + (k - 0.5) * 0.38, v, width=0.38, color=c, label=l)
        ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(title + "，相对每日对冲")
    axes[0].legend(fontsize=7, loc="upper left", ncol=1, frameon=False)
    lo_, hi_ = axes[0].get_ylim()
    axes[0].set_ylim(lo_, hi_ + (hi_ - lo_) * 0.35)
    save(fig, "windows.png")


def fig_liq():
    t = pd.read_csv(TAB / "liquidity.csv")
    lab = [f"{v:.1f} 亿" for v in t.adv_med]
    xx = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.7))
    XLAB = "起息前 20 个交易日的日均成交额（按合约数五等分，标的是组中位数）"
    ax = axes[0]
    ax.bar(xx, t.fee_daily, 0.55, color=NAVY, label="手续费")
    ax.bar(xx, t.impact_daily, 0.55, bottom=t.fee_daily, color=ORANGE, label="冲击（模型估计，Y = 0.2）")
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel(XLAB, fontsize=8)
    ax.set_title("每日对冲一份合约的交易成本（bp）")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.bar(xx - 0.19, t.gain_A, 0.38, color=PURPLE, label=LA)
    ax.bar(xx + 0.19, t.gain_B, 0.38, color=TEAL, label=LB)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel(XLAB, fontsize=8)
    ax.set_title("规则相对每日对冲多赚（bp / 份）")
    ax.legend(fontsize=7)
    save(fig, "liquidity.png")


def fig_outcome():
    t = pd.read_csv(TAB / "legs_by_outcome.csv")
    t = t[(t.group == "711 1 月起息") & (t.cat != "全部")].set_index("cat").reindex([c for c in OUTC])
    t = t[t.n.notna()]
    SH = dict(zip(OUTC, ["第1月敲出", "第2–3月", "第4–6月", "第7–12月", "敲入后敲出", "到期未敲入", "到期已敲入", "未了结"]))     # 11-15：短标签，不重叠
    lab = [SH[c] for c in t.index]
    xx = np.arange(len(t))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), gridspec_kw=dict(wspace=0.3))
    axes[0].bar(xx, t.share * 100, 0.6, color=NAVY)
    axes[0].set_title("份数占比（%）")
    axes[1].bar(xx, t.total, 0.6, color=[TEAL if v >= 0 else RED for v in t.total])
    axes[1].set_title("每日对冲下每份盈亏（bp）")
    axes[2].bar(xx - 0.19, t.gain_A, 0.38, color=PURPLE, label="盘中推荐（WW γ100）")
    axes[2].bar(xx + 0.19, t.gain_B, 0.38, color=TEAL, label="收盘推荐（WW γ1000）")
    axes[2].set_title("规则相对每日对冲多赚（bp / 份）")
    lo_, hi_ = axes[2].get_ylim()
    axes[2].set_ylim(lo_, hi_ + (hi_ - lo_) * 0.3)                       # 11-15：顶上留空放图例，不压柱子
    axes[2].legend(fontsize=7, loc="upper right", frameon=False)
    for ax in axes:
        ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=7, rotation=45, ha="right")
        ax.axhline(0, color=GREY, lw=0.6)
    save(fig, "outcome.png")


def fig_frontier_ms():
    sys.argv = [sys.argv[0], "sb"]
    sys.path.insert(0, str(ROOT / "report"))
    import report30_figs as R
    R._font()
    R.ISO_LABELS = "base"
    R.DROP_DAILY = True                                                  # 11-14：右图不画每天调仓的
    R.PRETTY = readable                                                  # 11-14：标注里的网络名字去掉 _vN
    R.LABELS = (("不交易带 _v11 集成｜每 30 分钟", (6, -10)), ("不交易带 _v6 集成｜每 30 分钟", (-12, 20)), ("不交易带 _v5 集成｜收盘", (8, -18)))
    F = pd.read_csv(R.D / "frontier.csv")
    F = F[(F.group == "711 1 月起息") & ~F.rule.str.startswith("DDPG") & ~F.rule.map(daily_rebal) & ~F.rule.map(dropped_net)]   # DDPG 不画（report30_figs 也不画），坐标范围不算它；11-14 每天调仓的也不算
    xlo, xhi = F.sd.min() - 8, min(F.sd.max(), F.sd.quantile(0.97) + 20)
    ylo, yhi = F["mean"].min() - 10, F["mean"].max() + 10
    R.fig_frontier(group="711 1 月起息", fname="frontier_711jan.png", xlim=(xlo, xhi), ylim=(ylo, yhi))
    shutil.copyfile(R.FIG / "frontier_711jan.png", FIG / "frontier_ms.png")


# ───────────────────────── 神经网络学出来的带和持仓（11-13 用户："你是不是没有可视化神经网络的学习结果？"） ─────────────────────────
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
NRD = P3 / "final_nnreport"
NFAM = [("v11", "不交易带网络：模拟行情里训，按 30 分钟", RED),          # 11-16 用户："把分块重抽样相关的从pdf中去掉"：_v6 不画（图只读 csv 里的这两族）
        ("v5", "不交易带网络：去漂移的真实行情里训（只在收盘）", GREEN)]                 # 11-16 用户：去漂移那类也加上       # 11-14：去掉前馈 _v6（每天调仓，用户要求不放）
NSTATE = [(0, 73), (0, 220), (1, 73), (1, 220)]
YLAB = {"v10": "模拟训·30 分钟", "v11": "模拟训", "v6": "真实训·分块重抽样", "v6f": "前馈·真实训", "v5": "真实训·去漂移"}       # 网格图纵轴用的短名
NSHORT = {"v5": "不交易带网络（真实训·去漂移）", "v10": "不交易带网络（模拟训·30 分钟）", "v11": "不交易带网络（模拟训）", "v6": "不交易带网络（真实训·分块重抽样）", "v6f": "前馈网络（真实训·分块重抽样）"}   # 11-14：去掉 _vN


def _netmods():
    """每族 5 个成员，各自按验证损失选的检查点：_v10、_v11 = final_nn179._members；_v6 = final_nnreport._models（同 final_v6i183.members）。"""
    from src import final_nn179 as NN
    from src import final_nnreport as NR
    M = {}
    for fam in ("v10", "v11"):
        tags, mods = NN._members(fam)
        assert len(mods) == 5, (fam, tags)
        M[fam] = list(zip(tags, mods))
    f = NR.FAMD["v6"]
    ntb, ffn = NR._models(f)
    M["v6"], M["v6f"] = list(zip(f["ntb"], ntb)), list(zip(f["ffn"], ffn))
    f5 = NR.FAMD["v5"]                                                   # 11-16：去漂移真实行情（只有只在收盘版）
    ntb5, _ = NR._models(f5)
    assert len(ntb5) == 5
    M["v5"] = list(zip(f5["ntb"], ntb5))
    return M


def fig_nets_grid():
    """人造网格（第 175 步 final_nnreport.grid 的那组状态：只改 S/S0；vol、票息 = 2021 年以后真实状态的中位数；第 73、220 天；没敲入 / 已敲入）。
    网络输入同 final_four179.grid：(ln S/S0, 剩余期限, vol, 是否敲入, 离下一个敲出观察日)。不交易带：昨天持仓取 -10 / +10 得到下沿 / 上沿；前馈：昨天持仓 = δ。
    都减 δ，按股数（股数 ÷ (名义本金 ÷ 起息价)，%；11-14 前乘 S/S0 画成名义本金 %）。自查：_v6 跟第 175 步存的 grid.csv、_v10 跟第 179 步存的 grid.csv 逐点一样（截上限之前比）。
    11-13 独立核对后改：带的上下沿、前馈的持仓、WW 带都按 2 倍名义本金上限截（同 final_nn179.pnl 里的 DELTA_CAP），没敲入第 220 天 S/S0 < 0.88 时 δ 本身就在上限上。"""
    import json
    import torch
    from src import config as C
    G = pd.read_csv(NRD / "grid.csv")
    G10 = pd.read_csv(P3 / "final_four179" / "grid.csv")
    vol = json.load(open(NRD / "grid_inputs.json"))["vol"]
    M = _netmods()
    nr = len(NFAM)                                                       # 11-14：族数（去掉前馈以后 3 族），原来写死 4 行
    fig, axes = plt.subplots(nr, 4, figsize=(10.5, 2.35 * nr), sharex="col", gridspec_kw=dict(hspace=0.55, wspace=0.22))
    out, chk, curves = [], [], []
    ylim = {}
    with torch.no_grad():
        for j, (ki, d) in enumerate(NSTATE):
            th = G[(G.fam == "v6") & (G.member == "theory") & (G.d == d) & (G.ki == ki)].sort_values("x")
            th2 = G[(G.fam == "v2") & (G.member == "theory") & (G.d == d) & (G.ki == ki)].sort_values("x")
            assert np.allclose(th.x.values, th2.x.values) and np.allclose(th.delta.values, th2.delta.values)
            x, dl, hw = th.x.values, th.delta.values, th.hw.values
            n = len(x)
            tau, ko = 1.0 - d / C.DAYS, (21 - d % 21) / 21.0
            X = torch.tensor(np.stack([np.log(x), np.full(n, tau), np.full(n, vol), np.full(n, float(ki)), np.full(n, ko)], 1), dtype=torch.float32)
            dt = torch.tensor(dl, dtype=torch.float32)
            cap = C.DELTA_CAP
            cp_ = lambda z: np.clip(z, -cap, cap)
            wlo, wup = (cp_(dl - hw) - dl) * 100, (cp_(dl + hw) - dl) * 100         # 11-14：按股数（不乘 S/S0）
            ww = (wup - wlo) / 2
            for r, (fam, lab, col) in enumerate(NFAM):
                ax = axes[r, j]
                ax.fill_between(x, wlo, wup, color=ORANGE, alpha=0.2, lw=0, label="WW 带 γ1000（收盘推荐用的带）")
                ax.axhline(0, color=GREY, lw=0.7)
                for xv in (C.SB_KI, 1.0):
                    ax.axvline(xv, color=GREY, lw=0.6, ls=":")
                atc = dl >= cap - 1e-9
                if atc.any():
                    ax.axvspan(x[atc].min(), x[atc].max(), color=GREY, alpha=0.18, lw=0, label="δ 已在 2 倍上限（不能再多拿）")
                vals = []
                for k, (tg, m) in enumerate(M[fam]):
                    nf = m.n_feat
                    if fam != "v6f":
                        lo = m(X[:, :nf], torch.full_like(dt, -10.0), dt).numpy().astype(np.float64)
                        up = m(X[:, :nf], torch.full_like(dt, 10.0), dt).numpy().astype(np.float64)
                        if fam == "v6":
                            ref = G[(G.fam == "v6") & (G.member == f"ntb{k}") & (G.d == d) & (G.ki == ki)].sort_values("x")
                            chk.append(max(np.abs(ref.lo.values - lo).max(), np.abs(ref.up.values - up).max()))
                        if fam == "v10":
                            ref = G10[(G10.d == d) & (G10.ki == ki)].sort_values("x")
                            assert np.allclose(ref.x.values, x)
                            chk.append(max(np.abs(ref[f"lo{k}"].values - (lo - dl)).max(), np.abs(ref[f"up{k}"].values - (up - dl)).max()))
                        lo_, up_ = (cp_(lo) - dl) * 100, (cp_(up) - dl) * 100
                        curves.append(pd.DataFrame(dict(fam=fam, k=k, ki=ki, d=d, x=x, lo=lo_, up=up_, ww=ww, wlo=wlo, wup=wup, at_cap=(dl >= cap - 1e-9).astype(int), dabs=dl * 100)))
                        ax.plot(x, lo_, color=col, lw=0.8, alpha=0.85, label=f"{NSHORT[fam]}：每个种子的下沿、上沿（5 个）" if k == 0 else None)
                        ax.plot(x, up_, color=col, lw=0.8, alpha=0.85)
                        vals += [lo_, up_]
                        out.append(dict(fam=fam, net=tg, ki=ki, d=d, lo_med=float(np.median(lo_)), up_med=float(np.median(up_)), mid_med=float(np.median((lo_ + up_) / 2)),
                                        half_med=float(np.median((up_ - lo_) / 2)), ww_med=float(np.median(ww)), in_band=float(((lo_ <= 1e-9) & (up_ >= -1e-9)).mean()),
                                        lo_min=float(lo_.min()), lo_max=float(lo_.max()), up_min=float(up_.min()), up_max=float(up_.max())))
                    else:
                        q = m(X[:, :nf], dt, dt).numpy().astype(np.float64)
                        ref = G[(G.fam == "v6") & (G.member == f"ffn{k}") & (G.d == d) & (G.ki == ki)].sort_values("x")
                        chk.append(np.abs(ref.fq.values - q).max())
                        q_ = (cp_(q) - dl) * 100
                        curves.append(pd.DataFrame(dict(fam=fam, k=k, ki=ki, d=d, x=x, q=q_, ww=ww, wlo=wlo, wup=wup, at_cap=(dl >= cap - 1e-9).astype(int), dabs=dl * 100)))
                        ax.plot(x, q_, color=col, lw=0.9, alpha=0.85, label=f"{NSHORT[fam]}：每个种子的持仓 - δ（昨天持仓 = δ）" if k == 0 else None)
                        vals.append(q_)
                        out.append(dict(fam=fam, net=tg, ki=ki, d=d, dev_med=float(np.median(q_)), dev_min=float(q_.min()), dev_max=float(q_.max()), ww_med=float(np.median(ww))))
                v = np.concatenate(vals)
                ylim.setdefault(r, []).append((np.percentile(v, 1), np.percentile(v, 99), np.percentile(np.maximum(-wlo, wup), 75)))
                ax.set_title(f"{'已敲入' if ki else '没敲入'}，第 {d} 天\n剩余 {tau:.2f} 年，离敲出观察日 {ko_left(d)} 天", fontsize=8, fontweight="normal")
                if r == nr - 1:
                    ax.set_xlabel("S / S0")
    for r, (fam, lab, col) in enumerate(NFAM):
        lo = min(min(a for a, _, _ in ylim[r]), -max(c for _, _, c in ylim[r]))
        hi = max(max(b for _, b, _ in ylim[r]), max(c for _, _, c in ylim[r]))
        pad = (hi - lo) * 0.12
        for ax in axes[r]:
            ax.set_ylim(lo - pad, hi + pad)
        axes[r, 0].set_ylabel(YLAB[fam] + "\n持股数量 %", fontsize=8.4, color=col, fontweight="bold")
    hs, ls = [], []
    for a_ in axes.ravel():
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            if l_ not in ls:
                hs.append(h_); ls.append(l_)
    fig.legend(hs, ls, loc="lower center", ncol=3, fontsize=7.4, bbox_to_anchor=(0.5, -0.25 / (2.35 * nr)))      # 11-14：按图高算（2 族时原来的 -0.035 压住横轴名）
    print("自查：网格上网络的带 / 持仓 vs 第 175、179 步存的 grid.csv，最大差", max(chk))
    assert max(chk) < 1e-5
    save(fig, "nets_grid.png")
    pd.DataFrame(out).to_csv(TAB / "nets_grid.csv", index=False, encoding="utf-8-sig")
    pd.concat(curves, ignore_index=True).to_csv(TAB / "nets_grid_curves.csv", index=False, encoding="utf-8-sig")


def fig_nets_path():
    """同 fig_band_path 那一份合约（立讯精密 002475，近 1 年那批）：4 个集成每 30 分钟可以调时（final_nn179.pnl，主口径）收盘时的持仓 - δ，
    不交易带另画集成在每天收盘状态上给出的持仓范围 = 集成在昨天持仓取 -10 / +10 时的输出（= 5 个成员下沿、上沿的平均；集成的持仓 = 成员持仓的平均，
    所以总在这个范围里）。11-13 独立核对后从"5 个成员带的中位数"改成这个：中位数不是集成实际的范围。
    自查：这份合约的集成损益跟第 179 / 185 步、第 183 步存的逐份损益一样。"""
    import torch
    from src import config as C_
    from src import final_nn179 as NN
    from src.final_eval import Ensemble
    from src import stock_pipeline as P
    from src.call_compare import _windows
    from src import final_core as FC
    i, _ = pick_example()
    Cc = pd.read_csv(P30 / "contracts.csv", dtype={"window": str, "code": str})
    r = Cc.iloc[i]
    B, meta, I = NN.load_real("sb_final_real")
    assert str(meta.code.iloc[i]).zfill(6) == r.code.zfill(6) and str(meta.window.iloc[i]) == r.window, (meta.iloc[i], r)
    N = B["S"].shape[0]
    idx = torch.tensor([i])
    Bs = {k: (v[idx] if torch.is_tensor(v) and v.shape[0] == N else v) for k, v in B.items()}
    Is = {k: v[idx] for k, v in I.items()}
    del B, I
    z179 = np.load(P3 / "final_nn179" / "pnl_real_v2_v10_v11_ns_sb_final_real.npz")
    z183 = np.load(P3 / "final_v6i183" / "pnl_real_v6_ns_sb_final_real.npz")
    REF = {"v10": z179["_v10 集成｜盘中"], "v11": z179["_v11 集成｜盘中"], "v6": z183["ntb_cao_ens5_v6｜盘中"], "v6f": z183["ffn_cao_ens5_v6｜盘中"]}
    _ix176 = np.load(P3 / "final_intraday176" / "intra_sb_final_real.npz")["idx"]
    REF["v5"] = np.load(P3.parent / "final" / "pnl" / "sb_final_real.npz")["ntb_cao_ens5_v5"][_ix176]          # 11-16：去漂移只在收盘
    assert abs(float(z179["每日 delta"][i]) - float(z183["每日 delta"][i])) < 1e-7
    M = _netmods()
    code = r.code.zfill(6)
    close, _ = P._load(code)
    t0 = _windows(close, "711", "1 月起息")[r.window][0]
    i0 = close.index.get_loc(t0)
    S = Bs["S"][0].numpy().astype(np.float64)
    d = np.clip(Bs["delta"][0].numpy(), -C_.DELTA_CAP, C_.DELTA_CAP).astype(np.float64)
    F = Bs["F"][0]
    S0 = S[0]
    e = int(r.end_day)
    n = e                                                                # 画到敲出前一天（敲出当天全部平掉）
    dates = close.index[i0: i0 + n]
    w = Bs["hs"][0].numpy() * (FC.LAM_BAR / C_.FEE_SELL) ** (1 / 3) * 100      # 11-14：按股数（不乘 S/S0）
    lim = Bs["lim"][0].numpy()
    fig, axes = plt.subplots(1 + len(NFAM), 1, figsize=(10.5, 1.55 * (0.9 + len(NFAM))), sharex=True,
                             gridspec_kw=dict(height_ratios=[0.9] + [1] * len(NFAM), hspace=0.42))        # 11-14：按族数（原来写死 4 族）
    axes[0].plot(dates, S[:n] / S0, color=NAVY, lw=1.1)
    for yv in (1.0, C_.SB_KI):
        axes[0].axhline(yv, color=GREY, lw=0.6, ls=":")
    axes[0].set_ylabel("S / S0")
    name = {"002475": "立讯精密"}.get(code, code)
    axes[0].set_title(f"实例：{name}（{code}）近 1 年那批（{dates[0]:%Y-%m-%d} 起息），敲入后在第 {e} 个交易日敲出；网络每 30 分钟可以调")
    chk, st_ = [], []
    dt = torch.tensor(d.astype(np.float32))
    kiv = F[:, 3].numpy()[:n] > 0.5
    kd = int(np.argmax(kiv)) if kiv.any() else None                     # 敲入那天（收盘状态第一次是"已敲入"）
    days = pd.DataFrame(dict(date=dates, S_S0=S[:n] / S0, vol=F[:, 2].numpy()[:n], ki=kiv.astype(int), ww=w[:n], dabs=(d * 100)[:n],
                             wlo=((np.clip(d - w / 100, -C_.DELTA_CAP, C_.DELTA_CAP) - d) * 100)[:n],
                             wup=((np.clip(d + w / 100, -C_.DELTA_CAP, C_.DELTA_CAP) - d) * 100)[:n], lim=lim[:n]))
    if kd is not None:
        for ax in axes:
            ax.axvline(dates[kd], color=RED, lw=0.8, ls="--")
        axes[0].text(dates[kd], 1.08, " 敲入", color=RED, fontsize=7.5, va="bottom")
    ko_lines(list(axes), dates, n)                                       # 11-14：标敲出观察日
    axes[0].legend(fontsize=7, loc="upper left")
    with torch.no_grad():
        for ax, (fam, lab, col) in zip(axes[1:], NFAM):
            ens = Ensemble([m for _, m in M[fam]])
            o = NN.pnl(Bs, Is, "net", ens, intra=(fam != "v5"), ret_pos=True)        # 去漂移那类只训了只在收盘版
            chk.append(abs(float(o["p"][0]) - float(REF[fam][i])))
            q = o["q"][0].numpy().astype(np.float64)
            dev = ((q - d) * 100)[:n]
            ax.fill_between(dates, -w[:n], w[:n], color=ORANGE, alpha=0.18, lw=0, label="WW 带 γ1000")
            rec = dict(fam=fam, pnl=float(o["p"][0]) * 1e4, pnl_ref=float(REF[fam][i]) * 1e4, pnl_base=float(z179["每日 delta"][i]) * 1e4,
                       dev_mean=float(dev.mean()), dev_min=float(dev.min()), dev_max=float(dev.max()), ntr=float(o["ntr"][0]))
            if fam != "v6f":
                lo = np.clip(ens(F[:, :ens.n_feat], torch.full_like(dt, -10.0), dt).numpy(), -C_.DELTA_CAP, C_.DELTA_CAP)
                up = np.clip(ens(F[:, :ens.n_feat], torch.full_like(dt, 10.0), dt).numpy(), -C_.DELTA_CAP, C_.DELTA_CAP)
                lo_all = np.stack([m(F[:, :m.n_feat], torch.full_like(dt, -10.0), dt).numpy() for _, m in M[fam]])
                up_all = np.stack([m(F[:, :m.n_feat], torch.full_like(dt, 10.0), dt).numpy() for _, m in M[fam]])
                assert np.abs(lo - np.clip(lo_all.mean(0), -C_.DELTA_CAP, C_.DELTA_CAP)).max() < 1e-5      # 集成 = 成员平均
                strict = (lo_all.max(0) <= d + 1e-9) & (d <= up_all.min(0) + 1e-9)                          # δ 同时在 5 个成员的带里
                lo_, up_ = ((lo - d) * 100)[:n], ((up - d) * 100)[:n]
                ax.fill_between(dates, lo_, up_, color=col, alpha=0.16, lw=0, label="集成给出的持仓范围（收盘状态）")
                qin = ((q[:n] - d[:n]) * 100 >= lo_ - 1e-6) & ((q[:n] - d[:n]) * 100 <= up_ + 1e-6)
                rec.update(lo_mean=float(lo_.mean()), up_mean=float(up_.mean()), in_band=float(((lo_ <= 1e-9) & (up_ >= -1e-9))[1:].mean()),
                           strict_in=float(strict[:n][1:].mean()), q_in_range=float(qin[1:].mean()))
                for kk, sel in (("pre", ~kiv), ("post", kiv)):
                    sel = sel.copy(); sel[0] = False
                    rec.update({f"lo_{kk}": float(lo_[sel].mean()), f"up_{kk}": float(up_[sel].mean()), f"in_band_{kk}": float(((lo_ <= 1e-9) & (up_ >= -1e-9))[sel].mean())})
                days[f"lo|{fam}"], days[f"up|{fam}"] = lo_, up_
            days[f"dev|{fam}"] = dev
            for kk, sel in (("pre", ~kiv), ("post", kiv)):
                sel = sel.copy(); sel[0] = False
                rec.update({f"dev_{kk}": float(dev[sel].mean()), f"devmin_{kk}": float(dev[sel].min()), f"devmax_{kk}": float(dev[sel].max())})
            ax.plot(dates, dev, color=col, lw=1.1, label="集成：收盘时持仓 - δ")
            hit = lim[:n] != 0
            if hit.any():
                ax.scatter(dates[hit], dev[hit], s=12, marker="^", color=MUTED, zorder=4, label="收盘涨跌停")
            ax.axhline(0, color=GREY, lw=0.6)
            ax.set_ylabel("持股数量 %", fontsize=8)
            ax.text(0.0, 1.04, NSHORT[fam], transform=ax.transAxes, fontsize=8.6, fontweight="bold", color=col, va="bottom")
            ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.24), borderaxespad=0.1, fontsize=6.6, ncol=4)
            st_.append(rec)
    print("自查：这份合约的集成损益 vs 存的逐份损益，最大差", max(chk))
    assert max(chk) < 1e-6
    save(fig, "nets_path.png")
    st_ = [dict(r_, ki_day=kd, vol_pre=float(days.vol[~kiv][1:].mean()), vol_post=float(days.vol[kiv].mean()) if kiv.any() else np.nan, n_days=n) for r_ in st_]
    pd.DataFrame(st_).to_csv(TAB / "nets_path.csv", index=False, encoding="utf-8-sig")
    days.to_csv(TAB / "nets_path_days.csv", index=False, encoding="utf-8-sig")


def fig_nets_train():
    """训练曲线：细线 = 每个种子的训练损失（每轮 1 万份，20 轮平均），点 = 第 200 / 500 / 1000 轮检查点的验证损失，空心圈 = 选中的（验证损失最低）。
    _v10、_v11 读 p3/final_nn179/*_hist.json，_v6 读 p3/final_dh/*_hist.json（同 report/exports/雪球对冲_神经网络详细报告.pdf 图 5.1）。"""
    import json
    from src import final_nn179 as NN
    from src import final_dh as DH
    from src import final_nnreport as NR
    f6 = NR.FAMD["v6"]
    fams = [("v10", NN.CKD, [f"ntb_cao_s{k}_v10" for k in range(5)], NN.best_epoch), ("v11", NN.CKD, [f"ntb_cao_s{k}_v11" for k in range(5)], NN.best_epoch),
            ("v6", DH.OUT, f6["ntb"], DH.best_epoch), ("v6f", DH.OUT, f6["ffn"], DH.best_epoch)]
    lab = {k: l for k, l, _ in NFAM}
    col = {k: c for k, _, c in NFAM}
    fams = [x for x in fams if x[0] in lab]                              # 11-14：只画 NFAM 里的族（去掉前馈 _v6）
    fig, axes = plt.subplots(1, len(fams), figsize=(10.5, 2.5), gridspec_kw=dict(wspace=0.32))
    rows, top = [], {}
    for ax, (fam, dr, tags, be) in zip(axes, fams):
        for k, t in enumerate(tags):
            h = json.load(open(dr / f"{t}_hist.json"))
            y = pd.Series(h["hist"]).rolling(20, min_periods=1).mean().values * 1e4
            top.setdefault(fam, []).append(float(np.max(y[20:])))
            ax.plot(np.arange(1, len(y) + 1), y, color=col[fam], lw=0.6, alpha=0.6, label="训练损失（每个种子，20 轮平均）" if k == 0 else None)
            vv = {int(e_): v for e_, v in h["vals"].items()}
            ep = be(t)
            ax.scatter(list(vv), [v["loss"] * 1e4 for v in vv.values()], color=col[fam], s=9, zorder=3, label="验证损失（检查点）" if k == 0 else None)
            ax.scatter([ep], [vv[ep]["loss"] * 1e4], facecolor="none", edgecolor=NAVY, s=36, lw=0.9, zorder=4, label="选中的检查点" if k == 0 else None)
            rows.append(dict(fam=fam, net=t, chosen=ep, val_loss_bp=vv[ep]["loss"] * 1e4, val_mean_bp=vv[ep].get("mean_bp", np.nan), val_sd_bp=vv[ep].get("sd_bp", np.nan),
                             train_first_bp=float(np.mean(h["hist"][:20]) * 1e4), train_last_bp=float(np.mean(h["hist"][-20:]) * 1e4),
                             **{f"val_{e_}": vv[e_]["loss"] * 1e4 for e_ in vv}))
        rr = [x for x in rows if x["fam"] == fam]
        vals = [v for x in rr for kk, v in x.items() if kk.startswith("val_") and kk[4:].isdigit()] + [x["train_last_bp"] for x in rr] + top[fam]
        lo_, hi_ = min(vals), max(vals)
        ax.set_ylim(lo_ - (hi_ - lo_) * 0.08 - 1, hi_ + (hi_ - lo_) * 0.08 + 1)
        ax.set_title(NSHORT[fam], fontsize=8.6, color=col[fam])
        ax.set_xlabel("训练轮数", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("损失（bp）", fontsize=8)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=GREY, lw=0.8), Line2D([], [], color=GREY, marker="o", ls="none", ms=3.5),
          Line2D([], [], marker="o", ls="none", ms=6, markerfacecolor="none", markeredgecolor=NAVY)]
    fig.legend(hs, ["训练损失（每个种子，20 轮平均）", "验证损失（第 200 / 500 / 1000 轮检查点）", "选中的检查点（验证损失最低）"], loc="lower center", ncol=3, fontsize=7.4,
               bbox_to_anchor=(0.5, -0.13))
    save(fig, "nets_train.png")
    pd.DataFrame(rows).to_csv(TAB / "nets_train.csv", index=False, encoding="utf-8-sig")


def fig_nets_grid_abs():
    """同 fig_nets_grid 的网格和网络，画绝对位置：δ 曲线（目标持股）、两边的 WW 带、每个种子的带的上下沿，都按股数（%；11-14 前是名义本金 %，持仓 × S/S0），
    按 2 倍上限截。读 fig_nets_grid 存的 nets_grid_curves.csv（不再跑网络）。11-13 用户："不仅仅需要看到差值，还需要看到 delta 曲线以及条带"。"""
    from src import config as C
    G = pd.read_csv(TAB / "nets_grid_curves.csv")
    nr = len(NFAM)                                                       # 11-14：按族数（原来写死 4 行）
    fig, axes = plt.subplots(nr, 4, figsize=(10.5, 2.35 * nr), sharex="col", gridspec_kw=dict(hspace=0.55, wspace=0.24))
    for j, (ki, d) in enumerate(NSTATE):
        tau = 1.0 - d / C.DAYS
        for r, (fam, lab, col) in enumerate(NFAM):
            ax = axes[r, j]
            g = G[(G.fam == fam) & (G.ki == ki) & (G.d == d)]
            g0 = g[g.k == 0].sort_values("x")
            x, da = g0.x.values, g0.dabs.values
            ax.fill_between(x, da + g0.wlo.values, da + g0.wup.values, color=ORANGE, alpha=0.3, lw=0, label="WW 带 γ1000（收盘推荐用的带）")
            ax.plot(x, np.full_like(x, C.DELTA_CAP * 100), color=GREY, lw=0.7, ls="-.", label="2 倍上限（200%）")
            vals = [da]
            for k in sorted(g.k.unique()):
                h = g[g.k == k].sort_values("x")
                if fam != "v6f":
                    ax.plot(h.x, h.dabs + h.lo, color=col, lw=0.8, alpha=0.85, label=f"{NSHORT[fam]}：每个种子的下沿、上沿" if k == 0 else None)
                    ax.plot(h.x, h.dabs + h.up, color=col, lw=0.8, alpha=0.85)
                    vals += [(h.dabs + h.lo).values, (h.dabs + h.up).values]
                else:
                    ax.plot(h.x, h.dabs + h.q, color=col, lw=0.9, alpha=0.85, label=f"{NSHORT[fam]}：每个种子的持仓（昨天持仓 = δ）" if k == 0 else None)
                    vals.append((h.dabs + h.q).values)
            ax.plot(x, da, color=NAVY, lw=1.4, label="δ（目标持股）")
            for xv in (C.SB_KI, 1.0):
                ax.axvline(xv, color=GREY, lw=0.6, ls=":")
            v = np.concatenate(vals)
            lo_, hi_ = np.nanmin(v), np.nanmax(v)
            pad = (hi_ - lo_) * 0.06 + 2
            ax.set_ylim(lo_ - pad, hi_ + pad)
            ax.set_title(f"{'已敲入' if ki else '没敲入'}，第 {d} 天\n剩余 {tau:.2f} 年，离敲出观察日 {ko_left(d)} 天", fontsize=8, fontweight="normal")
            if r == nr - 1:
                ax.set_xlabel("S / S0")
            if j == 0:
                ax.set_ylabel(YLAB[fam] + "\n持股数量 %", fontsize=8.4, color=col, fontweight="bold")
    hs, ls = [], []
    for r in range(nr):
        for h_, l_ in zip(*axes[r, 0].get_legend_handles_labels()):
            if l_ not in ls:
                hs.append(h_); ls.append(l_)
    fig.legend(hs, ls, loc="lower center", ncol=4, fontsize=7.2, bbox_to_anchor=(0.5, -0.25 / (2.35 * nr)))      # 11-14：同上
    save(fig, "nets_grid_abs.png")


def fig_nets_path_abs():
    """同 fig_nets_path 那份合约，画绝对位置：δ（目标持股）、WW 带、集成给出的持仓范围、集成收盘时的持仓，按股数（%；11-14 前是名义本金 %）。
    读 fig_nets_path 存的 nets_path_days.csv（不再跑网络）。"""
    D = pd.read_csv(TAB / "nets_path_days.csv", parse_dates=["date"])
    P_ = pd.read_csv(TAB / "nets_path.csv").set_index("fam")
    fig, axes = plt.subplots(1 + len(NFAM), 1, figsize=(10.5, 1.68 * (0.75 + len(NFAM))), sharex=True,
                             gridspec_kw=dict(height_ratios=[0.75] + [1] * len(NFAM), hspace=0.42))       # 11-14：按族数（原来写死 4 族）
    dt, da = D.date, D.dabs
    axes[0].plot(dt, D.S_S0, color=NAVY, lw=1.1)
    for yv in (1.0, 0.75):
        axes[0].axhline(yv, color=GREY, lw=0.6, ls=":")
    axes[0].set_ylabel("S / S0")
    axes[0].set_title("实例：立讯精密（002475）近 1 年那批（2025-10-30 起息），敲入后在第 126 个交易日敲出；模拟训那个每 30 分钟可以调，去漂移那个只在收盘调")
    kd = D[D.ki == 1].date.iloc[0] if (D.ki == 1).any() else None
    for ax, (fam, lab, col) in zip(axes[1:], NFAM):
        ax.fill_between(dt, da + D.wlo, da + D.wup, color=ORANGE, alpha=0.28, lw=0, label="WW 带 γ1000")
        if fam != "v6f":
            ax.fill_between(dt, da + D[f"lo|{fam}"], da + D[f"up|{fam}"], color=col, alpha=0.18, lw=0, label="集成给出的持仓范围（收盘状态）")
            ax.plot(dt, da + D[f"lo|{fam}"], color=col, lw=0.5, alpha=0.6); ax.plot(dt, da + D[f"up|{fam}"], color=col, lw=0.5, alpha=0.6)
        ax.plot(dt, da, color=NAVY, lw=1.2, label="δ（目标持股）")
        ax.plot(dt, da + D[f"dev|{fam}"], color=col, lw=1.1, ls="--", label="集成：收盘时的持仓")
        ax.set_ylabel("持股数量（%）", fontsize=8)
        ax.text(0.0, 1.04, NSHORT[fam], transform=ax.transAxes, fontsize=8.6, fontweight="bold", color=col, va="bottom")
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.25), borderaxespad=0.1, fontsize=6.6, ncol=4)
    if kd is not None:
        for ax in axes:
            ax.axvline(kd, color=RED, lw=0.8, ls="--")
        axes[0].text(kd, 1.08, " 敲入", color=RED, fontsize=7.5, va="bottom")
    ko_lines(list(axes), list(dt), len(dt))                              # 11-14：标敲出观察日
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "nets_path_abs.png")


if __name__ == "__main__" and sys.argv[1:] == ["band"]:              # 11-15：只重画不交易带那页的图
    fig_band_static()
    print("figs ->", FIG)
    sys.exit(0)

if __name__ == "__main__" and sys.argv[1:] == ["vol"]:               # 11-15：归因页的报价 vol / 实现 vol 图
    print(fig_vol_pnl())
    sys.exit(0)

if __name__ == "__main__" and sys.argv[1:] == ["g195"]:             # 11-15：第 195 步那一页的图
    fig_gain195()
    print("figs ->", FIG)
    sys.exit(0)

if __name__ == "__main__" and sys.argv[1:] == ["dcap"]:             # 11-15：每日对冲 delta 净额里 2 倍上限那一部分
    print(tab_delta_cap().describe())
    sys.exit(0)

if __name__ == "__main__" and sys.argv[1:] == ["fix15"]:             # 11-15 第一次读者的检查：前沿、归因、结局三张图
    fig_frontier(); fig_rule_decomp(); fig_outcome(); fig_vol_pnl()
    print("figs ->", FIG)
    sys.exit(0)
    print("figs ->", FIG)
    sys.exit(0)

if __name__ == "__main__" and sys.argv[1:] == ["year"]:             # 11-16：最后几页（钱从哪来、按批次、2024、2025）的图
    fig_gain_parts(); fig_batch_parts(); fig_year("2024"); fig_year("2025")
    print("figs ->", FIG)
    sys.exit(0)

if __name__ == "__main__" and sys.argv[1:] == ["nets"]:
    fig_nets_train(); fig_nets_grid(); fig_nets_path(); fig_nets_grid_abs(); fig_nets_path_abs()
    print("figs ->", FIG)
    sys.exit(0)

if __name__ == "__main__":
    fig_band_concept()                                                  # 11-14：方法介绍页的示意图
    cp = fig_band_static()
    fig_vol_pnl()
    ex = fig_band_path()
    fig_frontier(); fig_rule_decomp(); fig_windows(); fig_liq(); fig_outcome(); fig_frontier_ms()
    fig_gain_parts(); fig_batch_parts(); fig_year("2024"); fig_year("2025")                  # 11-16：最后几页
    fig_nets_train(); fig_nets_grid(); fig_nets_path(); fig_nets_grid_abs(); fig_nets_path_abs()   # 11-13：网络学出来的带（也可以只跑 `sb30b_figs.py nets`）
    pd.DataFrame([dict(coupon35=cp, **ex)]).to_csv(TAB / "example.csv", index=False, encoding="utf-8-sig")
    print("figs ->", FIG, ex)
