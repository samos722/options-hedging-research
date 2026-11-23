"""卖出 call 每 30 分钟版报告的图，照 report/call_report_figs.py（11-05 版）的样式。读 outputs/report_call30/tables（python -m src.final_report30c tables），
示例合约的持仓读 outputs/stocks/grid711/p3/final_report30c/example_paths.npz，写 outputs/report_call30/figs/*.png。
    /Users/yrx/opt/anaconda3/bin/python report/call30b_figs.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "report_call30"
TAB, FIG = OUT / "tables", OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)
P30C = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_report30c"

for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 100})
NAVY, ORANGE, TEAL, GREY, RED, GREEN, PURPLE = "#1b2a3a", "#e07a3f", "#2a9d8f", "#9aa5b1", "#b3261e", "#3d7a3d", "#7b5ea7"
DAILY = "每日 delta（基准）｜收盘"
A, B = "WW γ1000｜每 30 分钟", "WW γ1000｜收盘"
LA, LB = "规则 A：WW 带 γ1000，每 30 分钟可以调", "规则 B：WW 带 γ1000，只在收盘调"
LAM = 0.5 * (0.0002 + 0.0007)                         # 平均费率（买万 2、卖万 7），final_core.LAM_BAR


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


def bs(x, tau, sig, r=0.02):
    d1 = (np.log(x) + (r + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))
    return norm.cdf(d1), norm.pdf(d1) / (x * sig * np.sqrt(tau))


def zak_band(x, tau, sig, lam, g):
    """Zakamouline 2005 式 20–22（同 src/final_intraday178.zak_pts 的 call 分支）：返回（中心偏移、半宽），份数。"""
    delta, gx = bs(x, tau, sig)
    h0 = lam / (g * x * sig ** 2 * tau)
    hw = 1.08 * lam ** 0.31 / sig ** 0.25 * (gx / g) ** 0.5
    K = 6.85 * lam ** 0.78 / sig ** 0.25 * (g * x ** 2 * gx) ** 0.15
    zc = bs(x, tau, sig * np.sqrt(1 + K))[0] - delta
    return zc, hw + h0


def ww_band(x, tau, sig, lam, g=1000):
    _, gx = bs(x, tau, sig)
    return (1.5 * lam * x * gx ** 2 / g) ** (1 / 3)


def fig_band_static():
    """vol 35%，剩余 12 / 6 / 1 个月。上排：绝对位置——BS delta（目标持股，× S/K 换成名义本金 %）和它两边的 WW γ1000 带、Zakamouline γ100 带；
    下排：同样的带画成"持仓 − BS delta"（放大看宽度）。11-13 用户："不仅仅需要看到差值，还需要看到 delta 曲线以及条带"。"""
    sig = 0.35
    x = np.linspace(0.6, 1.6, 400)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.4), sharex=True, gridspec_kw=dict(hspace=0.25, height_ratios=[1.25, 1]))
    rows = []
    for j, (tau, lab) in enumerate(((1.0, "剩余 12 个月"), (0.5, "剩余 6 个月"), (1 / 12, "剩余 1 个月"))):
        dl, _ = bs(x, tau, sig)
        zc, zh = zak_band(x, tau, sig, LAM, 100)
        ww = ww_band(x, tau, sig, LAM)
        ax = axes[0, j]

        def draw(a, dl=dl, zc=zc, zh=zh, ww=ww):
            a.fill_between(x, (dl + zc - zh) * x * 100, (dl + zc + zh) * x * 100, color=TEAL, alpha=0.22, lw=0, label="Zakamouline 带 γ100（对照）")
            a.fill_between(x, (dl - ww) * x * 100, (dl + ww) * x * 100, color=ORANGE, alpha=0.35, lw=0, label="WW 带 γ1000（规则 A、B）")
            a.plot(x, (dl - ww) * x * 100, color=ORANGE, lw=0.7); a.plot(x, (dl + ww) * x * 100, color=ORANGE, lw=0.7)
            a.plot(x, dl * x * 100, color=NAVY, lw=1.3, label="BS delta（目标持股）")
        draw(ax)
        z0, z1 = (0.98, 1.02) if tau < 0.2 else (0.95, 1.05)
        mz = (x >= z0) & (x <= z1)
        zoom(ax, draw, z0, z1, [((dl - ww) * x * 100)[mz], ((dl + ww) * x * 100)[mz], ((dl + zc - zh) * x * 100)[mz], ((dl + zc + zh) * x * 100)[mz]],
             [0.56, 0.14, 0.41, 0.38])
        ax.set_title(lab)
        ax = axes[1, j]
        ax.fill_between(x, (zc - zh) * x * 100, (zc + zh) * x * 100, color=TEAL, alpha=0.25, lw=0, label="Zakamouline 带 γ100（对照）")
        ax.plot(x, zc * x * 100, color=TEAL, lw=1, ls="--", label="Zakamouline 带中心（偏离 BS delta）")
        ax.plot(x, ww * x * 100, color=ORANGE, lw=1.3, label="WW 带 γ1000（规则 A、B）")
        ax.plot(x, -ww * x * 100, color=ORANGE, lw=1.3)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_xlabel("S / K")
        ax.set_ylim(-6, 6)
        rows += [dict(tau=tau, x=float(a), delta_abs=float(b * a * 100), ww_half=float(c * a * 100), zak_c=float(e * a * 100), zak_h=float(f * a * 100))
                 for a, b, c, e, f in zip(x, dl, ww, zc, zh)]
    axes[0, 0].set_ylabel("持股（名义本金 %）")
    axes[1, 0].set_ylabel("带 - BS delta（名义本金 %）")
    axes[0, 0].legend(loc="upper left", fontsize=7)
    axes[1, 0].legend(loc="lower left", fontsize=7)
    save(fig, "band_static.png")
    pd.DataFrame(rows).to_csv(TAB / "band_static_curves.csv", index=False, encoding="utf-8-sig")


def fig_band_path(i=2285, code="002415", name="海康威视", a=120, b=205):
    """近 1 年那批里海康威视（同 11-05 版挑的那只）的一段：每天收盘时持仓 - BS delta（名义本金 %）。"""
    from src import stock_pipeline as P
    from src.call_compare import _windows
    z = np.load(P30C / "example_paths.npz")
    C = pd.read_csv(P30C / "contracts.csv", dtype={"code": str, "window": str})
    r = C.iloc[i]
    assert r.code.zfill(6) == code and r.window == "last1y" and r.set == "call172_real", r
    close, _ = P._load(code)
    t0 = _windows(close, "711", "1 月起息")["last1y"][0]
    i0 = close.index.get_loc(t0)
    S, d, hs, lim = z["S"][i], z["delta"][i], z["hs"][i], z["lim"][i]
    n = min(len(S), len(close) - i0)
    dates = close.index[i0: i0 + n]
    w = hs * (LAM / 0.0007) ** (1 / 3) * S * 100                           # WW γ1000 的半宽（final_nn179.pnl 的 scale），名义本金 %
    nd = {k: (z[k][i] - d) * S * 100 for k in ("q_base", "q_A", "q_B")}
    sl = slice(a, b)
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 6.6), sharex=True, gridspec_kw=dict(height_ratios=[0.8, 1.5, 1.1, 1.1], hspace=0.36))
    ax = axes[0]
    ax.plot(dates[sl], S[:n][sl], color=NAVY, lw=1.1)
    up = (lim[:n] > 0)
    if up[sl].any():
        ax.scatter(dates[sl][up[sl]], S[:n][sl][up[sl]], s=18, marker="^", color=RED, zorder=4, label="收盘涨停")
        ax.legend(fontsize=7, loc="upper left")
    ax.set_ylabel("S / K")
    ax.set_title(f"实例：{name}（{code}）卖出平值 call，近 1 年那批（{dates[a]:%Y-%m-%d} 到 {dates[b - 1]:%Y-%m-%d}）")
    ax = axes[1]                                                           # 绝对位置（11-13 用户："还需要看到 delta 曲线以及条带"）
    da = d * S * 100
    qb, qB, qA = ((z[k][i] * S * 100)[:n][sl] for k in ("q_base", "q_B", "q_A"))
    dd, blo, bup = da[:n][sl], (da - w)[:n][sl], (da + w)[:n][sl]
    ds = dates[sl]

    def draw(a):
        a.fill_between(ds, blo, bup, color=ORANGE, alpha=0.3, lw=0, label="WW 带 γ1000（收盘状态）")
        a.plot(ds, dd, color=NAVY, lw=1.2, label="BS delta（目标持股；这一段每日对冲的持仓跟它一样）")
        a.plot(ds, qB, color=TEAL, lw=1.0, label="规则 B（只在收盘）的持仓")
        a.plot(ds, qA, color=PURPLE, lw=1.0, ls="--", label="规则 A（每 30 分钟）收盘时的持仓")
    draw(ax)
    ax.set_ylabel("持股（名义本金 %）")
    k0 = quiet_window(dd, 8)                                              # δ 变化最小的 8 个交易日（只为看清带，不影响结果）
    zw = np.zeros(len(dd), bool); zw[k0: k0 + 8] = True
    zoom(ax, draw, ds[zw][0], ds[zw][-1], [blo[zw], bup[zw], qA[zw], qB[zw]], [0.25, 0.55, 0.19, 0.4], dates=True)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7, ncol=5)
    ax = axes[2]
    ax.fill_between(dates[sl], -w[:n][sl], w[:n][sl], color=ORANGE, alpha=0.18, lw=0, label="WW 带 γ1000")
    ax.plot(dates[sl], nd["q_base"][:n][sl], color=NAVY, lw=1.0, label="每日对冲（基准）：持仓 - BS delta")
    ax.plot(dates[sl], nd["q_B"][:n][sl], color=TEAL, lw=1.1, label="规则 B（只在收盘）：持仓 - BS delta")
    ax.set_ylabel("名义本金 %")
    ax = axes[3]
    ax.fill_between(dates[sl], -w[:n][sl], w[:n][sl], color=ORANGE, alpha=0.18, lw=0, label="WW 带 γ1000")
    ax.plot(dates[sl], nd["q_A"][:n][sl], color=PURPLE, lw=1.1, label="规则 A（每 30 分钟可以调）：收盘时持仓 - BS delta")
    ax.set_ylabel("名义本金 %")
    lo_ = min(np.nanmin(nd[k][:n][sl]) for k in nd)
    hi_ = max(np.nanmax(nd[k][:n][sl]) for k in nd)
    for ax in axes[2:]:
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_ylim(min(-3, lo_ * 1.15), max(3, hi_ * 1.15))
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7, ncol=3)
    save(fig, "band_path.png")


CAT_STYLE = {"基准": (NAVY, "s"), "公式带": (ORANGE, "o"), "回归": (GREEN, "D"), "_c2": (PURPLE, "^"), "_c6": (RED, "*")}
CAT_LABEL = {"基准": "BS delta（基准、每 30 分钟都调）", "公式带": "公式带（第 178b 步）", "回归": "回归（第 180 步）", "_c2": "网络 _c2（模拟训）", "_c6": "网络 _c6（真实行情训）"}


def _cat(r):
    if r["cat"] == "机器学习":
        return "_c6" if "_c6" in r["rule"] else "_c2"
    return r["cat"]


def fig_frontier():
    """左：平均多赚 vs 最差 5% 合约的变化；右：平均多赚 vs 标准差（合约之间）。空心 = 只在收盘，实心 = 每 30 分钟。"""
    s = pd.read_csv(TAB / "frontier_主口径.csv")
    s["c"] = s.apply(_cat, axis=1)
    s["intra"] = s.rule.str.endswith("每 30 分钟")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(wspace=0.22))
    for ax, col in ((axes[0], "dcvar5"), (axes[1], "err")):
        for c, (colr, m) in CAT_STYLE.items():
            for intra in (False, True):
                h = s[(s.c == c) & (s.intra == intra)]
                if not len(h):
                    continue
                ax.scatter(h[col], h.gain, marker=m, s=70 if c == "_c6" else 32, facecolor=colr if intra else "white", edgecolor=colr, linewidth=1.0, zorder=3,
                           label=("每 30 分钟都调到 delta" if intra else "每日对冲（基准）") if c == "基准" else f"{CAT_LABEL[c]}（{'每 30 分钟' if intra else '只在收盘'}）")
        for rr, tx in ((A, "A"), (B, "B"), (DAILY, "基准")):
            x0 = s[s.rule == rr].iloc[0]
            ax.scatter([x0[col]], [x0.gain], s=150, facecolor="none", edgecolor="black", linewidth=1.0, zorder=5)
            off = {A: (8, 6), B: (9, 7), DAILY: (-9, -13)}[rr]
            ax.annotate(f"{tx}（{int(x0.pos)}/{int(x0.n_win)}）" if rr != DAILY else tx, (x0[col], x0.gain), fontsize=7.5, xytext=off, ha="right" if rr == DAILY else "left",
                        textcoords="offset points", fontweight="bold")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_ylabel("平均多赚（bp / 份，相对每日对冲）", fontsize=8)
    axes[0].axvline(0, color=GREY, lw=0.6)
    axes[0].set_xlabel("最差 5% 合约的平均盈亏变化（bp / 份，越往右尾部越好）", fontsize=8)
    axes[0].set_title("收益与尾部")
    axes[1].axvline(float(s[s.rule == DAILY].err.iloc[0]), color=GREY, lw=0.6)
    axes[1].set_xlabel("标准差：每份合约总盈亏在合约之间的波动（bp / 份，越往左越稳）", fontsize=8)
    axes[1].set_title("收益与标准差")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.1))
    fig.subplots_adjust(bottom=0.22)
    save(fig, "frontier.png")


SHOWN = lambda r: r.replace("｜收盘", "（收盘）").replace("｜每 30 分钟", "（30 分钟）").replace("每日 delta（基准）", "每日对冲")


def fig_rule_decomp():
    """各规则相对每日对冲多赚的来源：敞口、省下的手续费、省下的冲击（横向堆叠，黑点 = 合计）。公式带、回归 + WW 带、网络每 30 分钟版。"""
    t = pd.read_csv(TAB / "rule_attrib.csv")
    keep = (t["cat"] == "公式带") | t.rule.str.startswith("每 30 分钟") | ((t["cat"] == "回归") & t.rule.str.contains("WW")) | ((t["cat"] == "机器学习") & t.rule.str.endswith("每 30 分钟"))
    t = t[keep & (t.rule != DAILY)].sort_values("gain")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5.2, 6.6))
    pos_left = np.zeros(len(t)); neg_left = np.zeros(len(t))
    for col, c, lab in (("exposure", PURPLE, "敞口"), ("fee_saved", NAVY, "省下的手续费"), ("impact_saved", ORANGE, "省下的冲击")):
        v = t[col].values
        left = np.where(v >= 0, pos_left, neg_left)
        ax.barh(y, v, left=left, color=c, height=0.65, label=lab)
        pos_left = pos_left + np.where(v >= 0, v, 0); neg_left = neg_left + np.where(v < 0, v, 0)
    ax.scatter(t.gain, y, color="black", s=12, zorder=4, label="合计")
    for yi, g, right in zip(y, t.gain, pos_left):
        ax.text(max(g, right) + 2, yi, f"{g:+.0f}", va="center", fontsize=6.3)
    ax.set_yticks(y); ax.set_yticklabels([SHOWN(r) for r in t.rule], fontsize=6.3)
    for tl, r in zip(ax.get_yticklabels(), t.rule):
        if r in (A, B):
            tl.set_fontweight("bold"); tl.set_color(RED)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("相对每日对冲，bp / 份（数字 = 合计）", fontsize=8)
    ax.legend(fontsize=6.8, loc="lower right")
    ax.set_title("各规则多赚的钱从哪来")
    save(fig, "rule_decomp.png")


def fig_windows():
    w = pd.read_csv(TAB / "windows_主口径.csv", dtype={"window": str})
    order = ["2021", "2022", "2023", "2024", "2025", "last1y"]
    lab = [o if o != "last1y" else "近1年" for o in order]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.8))
    xx = np.arange(len(order))
    for ax, col, title in ((axes[0], "gain", "平均多赚（bp / 份）"), (axes[1], "dcvar5", "最差 5% 合约的变化（bp / 份）")):
        for k, (r, c, l) in enumerate(((A, PURPLE, LA), (B, TEAL, LB))):
            v = w[w.rule == r].set_index("window").reindex(order)[col]
            ax.bar(xx + (k - 0.5) * 0.38, v, width=0.38, color=c, label=l)
        ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(title + "，相对每日对冲")
    axes[0].legend(fontsize=7, loc="upper left", ncol=1, frameon=False); axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.35)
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
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel(XLAB, fontsize=8)
    ax.set_title("规则相对每日对冲多赚（bp / 份）")
    ax.legend(fontsize=7)
    save(fig, "liquidity.png")


NETS = [("ntb_cao_s0_c2", "不交易带 _c2 种子 0"), ("ntb_cao_s1_c2", "不交易带 _c2 种子 1"), ("ntb_cao_s0_c6", "不交易带 _c6 种子 0"), ("ntb_cao_s1_c6", "不交易带 _c6 种子 1"),
        ("ffn_cao_s0_c2", "前馈 _c2 种子 0"), ("ffn_cao_s1_c2", "前馈 _c2 种子 1"), ("ffn_cao_s0_c6", "前馈 _c6 种子 0"), ("ffn_cao_s1_c6", "前馈 _c6 种子 1")]
NSTY = {"_c2 种子 0": (PURPLE, "-"), "_c2 种子 1": (PURPLE, "--"), "_c6 种子 0": (RED, "-"), "_c6 种子 1": (RED, "--")}


def _nets():
    import torch
    from src import final_call172 as K
    return {tg: K.load_model(tg) for tg, _ in NETS}


def fig_nets_grid(sig=0.35):
    """人造网格：vol 35%、S/K 0.6–1.6、剩余 12 / 6 / 1 个月。网络输入 = (ln S/K, 剩余期限, vol)（final_call172 的 F[..., :3]）。
    上排：不交易带网络的上下沿 − BS delta（昨天持仓取 ±10 得到下沿、上沿，同 final_call172._shape）；下排：前馈网络的持仓 − BS delta（昨天持仓 = δ）。都乘 S/K 换成名义本金 %。"""
    import torch
    M = _nets()
    x = np.linspace(0.6, 1.6, 401)
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 6.8), sharex=True, gridspec_kw=dict(hspace=0.3))
    out, curves = [], []
    for j, (tau, lab) in enumerate(((1.0, "剩余 12 个月"), (0.5, "剩余 6 个月"), (1 / 12, "剩余 1 个月"))):
        dl, _ = bs(x, tau, sig)
        F = torch.tensor(np.stack([np.log(x), np.full_like(x, tau), np.full_like(x, sig)], 1), dtype=torch.float32)
        dt = torch.tensor(dl, dtype=torch.float32)
        ww = ww_band(x, tau, sig, LAM) * x * 100
        for ax in axes[:, j]:
            ax.fill_between(x, -ww, ww, color=ORANGE, alpha=0.2, lw=0, label="WW 带 γ1000（规则 A、B）")
            ax.axhline(0, color=GREY, lw=0.7)
        with torch.no_grad():
            for tg, name in NETS:
                m = M[tg]
                key = name.split(" ", 1)[1]
                c, ls = NSTY[key]
                if tg.startswith("ntb"):
                    lo = (m(F, torch.full_like(dt, -10.0), dt).numpy() - dl) * x * 100
                    hi = (m(F, torch.full_like(dt, 10.0), dt).numpy() - dl) * x * 100
                    row = 0 if "_c2" in tg else 1
                    axes[row, j].plot(x, lo, color=c, ls=ls, lw=1.1, label=name + "（下沿、上沿）")
                    axes[row, j].plot(x, hi, color=c, ls=ls, lw=1.1)
                    out.append(dict(net=tg, tau=tau, lo_med=float(np.median(lo)), hi_med=float(np.median(hi)), in_band=float(((lo <= 0) & (hi >= 0)).mean())))
                    curves.append(pd.DataFrame(dict(net=tg, tau=tau, x=x, dabs=dl * x * 100, ww=ww, lo=lo, hi=hi)))
                else:
                    q = (m(F, dt, dt).numpy() - dl) * x * 100
                    axes[2, j].plot(x, q, color=c, ls=ls, lw=1.2, label=name)
                    out.append(dict(net=tg, tau=tau, dev_med=float(np.median(q)), dev_min=float(q.min()), dev_max=float(q.max())))
                    curves.append(pd.DataFrame(dict(net=tg, tau=tau, x=x, dabs=dl * x * 100, ww=ww, q=q)))
        axes[0, j].set_title(lab)
        axes[2, j].set_xlabel("S / K")
    axes[0, 0].set_ylabel("不交易带 _c2：带的上下沿\n- BS delta（名义本金 %）", fontsize=8)
    axes[1, 0].set_ylabel("不交易带 _c6：带的上下沿\n- BS delta（名义本金 %）", fontsize=8)
    axes[2, 0].set_ylabel("前馈：持仓 - BS delta\n（名义本金 %）", fontsize=8)
    for ax in axes[0]:
        ax.set_ylim(-2.5, 4.5)
    for ax in axes[1]:
        ax.set_ylim(-6, 18)
    for ax in axes[2]:
        ax.set_ylim(-4, 26)
    for r in range(3):
        axes[r, 2].legend(fontsize=6.6, loc="upper right")
    save(fig, "nets_grid.png")
    pd.DataFrame(out).to_csv(TAB / "nets_grid.csv", index=False, encoding="utf-8-sig")
    pd.concat(curves, ignore_index=True).to_csv(TAB / "nets_grid_curves.csv", index=False, encoding="utf-8-sig")


def fig_nets_path(i=2285, code="002415", name="海康威视", a=120, b=205):
    """同 fig_band_path 那一段：每 30 分钟版的网络（final_nn179.pnl，第 184 步的引擎）收盘时的持仓 − BS delta，不交易带网络另画它在收盘状态上的带。
    自查：这份合约的网络损益跟第 184 步存的 pnl_call172_real.npz 一样。"""
    import torch
    from src import stock_pipeline as P
    from src.call_compare import _windows
    from src import final_nn179 as NN
    M = _nets()
    B, meta, I = NN.load_real("call172_real")
    assert str(meta.code.iloc[i]).zfill(6) == code and str(meta.window.iloc[i]) == "last1y"
    idx = torch.tensor([i])
    Bs = {k: (v[idx] if torch.is_tensor(v) and v.shape[0] == B["S"].shape[0] else v) for k, v in B.items()}
    Is = {k: v[idx] for k, v in I.items()}
    z184 = np.load(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_calli184" / "pnl_call172_real.npz")
    S = Bs["S"][0].numpy(); d = Bs["delta"][0].numpy(); F = Bs["F"][0][:, :3]
    close, _ = P._load(code)
    t0 = _windows(close, "711", "1 月起息")["last1y"][0]
    i0 = close.index.get_loc(t0)
    n = min(len(S), len(close) - i0)
    dates = close.index[i0: i0 + n]
    sl = slice(a, b)
    show = [("ntb_cao_s1_c2", "不交易带 _c2 种子 1"), ("ntb_cao_s1_c6", "不交易带 _c6 种子 1"), ("ffn_cao_s0_c2", "前馈 _c2 种子 0"), ("ffn_cao_s1_c6", "前馈 _c6 种子 1")]
    fig, axes = plt.subplots(len(show) + 1, 1, figsize=(10.5, 6.6), sharex=True, gridspec_kw=dict(hspace=0.35))
    axes[0].plot(dates[sl], S[:n][sl], color=NAVY, lw=1.1)
    axes[0].set_ylabel("S / K")
    axes[0].set_title(f"实例：{name}（{code}）近 1 年那批（{dates[a]:%Y-%m-%d} 到 {dates[b - 1]:%Y-%m-%d}），网络每 30 分钟可以调")
    w = Bs["hs"][0].numpy() * (LAM / 0.0007) ** (1 / 3) * S * 100
    chk, st_ = [], []
    days = pd.DataFrame(dict(date=dates[sl], S_K=S[:n][sl], dabs=(d * S * 100)[:n][sl], ww=w[:n][sl]))
    with torch.no_grad():
        for ax, (tg, lab) in zip(axes[1:], show):
            m = M[tg]
            o = NN.pnl(Bs, Is, "net", m, ret_pos=True)
            chk.append(abs(float(o["p"][0]) - float(z184[f"{tg}｜盘中"][i])))
            q = o["q"][0].numpy()
            ax.fill_between(dates[sl], -w[:n][sl], w[:n][sl], color=ORANGE, alpha=0.18, lw=0, label="WW 带 γ1000")
            if tg.startswith("ntb"):
                dt = torch.tensor(d)
                lo = (m(F, torch.full_like(dt, -10.0), dt).numpy() - d) * S * 100
                hi = (m(F, torch.full_like(dt, 10.0), dt).numpy() - d) * S * 100
                ax.fill_between(dates[sl], lo[:n][sl], hi[:n][sl], color=PURPLE if "_c2" in tg else RED, alpha=0.15, lw=0, label=f"{lab} 收盘状态上的带")
            dev = ((q - d) * S * 100)[:n][sl]
            st_.append(dict(net=tg, dev_mean=float(dev.mean()), dev_min=float(dev.min()), dev_max=float(dev.max()),
                            lo_mean=float(lo[:n][sl].mean()) if tg.startswith("ntb") else np.nan, hi_mean=float(hi[:n][sl].mean()) if tg.startswith("ntb") else np.nan,
                            pnl=float(o["p"][0]) * 1e4, pnl_base=float(z184["每日 delta"][i]) * 1e4))
            days[f"dev|{tg}"] = dev
            if tg.startswith("ntb"):
                days[f"lo|{tg}"], days[f"hi|{tg}"] = lo[:n][sl], hi[:n][sl]
            ax.plot(dates[sl], dev, color=PURPLE if "_c2" in tg else RED, lw=1.1, label=f"{lab}：收盘时持仓 - BS delta")
            ax.axhline(0, color=GREY, lw=0.6)
            ax.set_ylabel("名义本金 %", fontsize=8)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=6.8, ncol=3)
    print("自查：这份合约的网络损益 vs 第 184 步存的，最大差", max(chk))
    assert max(chk) < 1e-6
    save(fig, "nets_path.png")
    pd.DataFrame(st_).to_csv(TAB / "nets_path.csv", index=False, encoding="utf-8-sig")
    days.to_csv(TAB / "nets_path_days.csv", index=False, encoding="utf-8-sig")


NSHOW = [("ntb_cao_s1_c2", "不交易带 _c2 种子 1"), ("ntb_cao_s1_c6", "不交易带 _c6 种子 1"), ("ffn_cao_s0_c2", "前馈 _c2 种子 0"), ("ffn_cao_s1_c6", "前馈 _c6 种子 1")]


def fig_nets_grid_abs():
    """同 fig_nets_grid 的网格和网络，画绝对位置：BS delta 曲线（目标持股）、两边的 WW 带、网络的带的上下沿（前馈：持仓），名义本金 %（× S/K）。
    读 fig_nets_grid 存的 nets_grid_curves.csv。11-13 用户："不仅仅需要看到差值，还需要看到 delta 曲线以及条带"。"""
    G = pd.read_csv(TAB / "nets_grid_curves.csv")
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 6.8), sharex=True, gridspec_kw=dict(hspace=0.3))
    for j, (tau, lab) in enumerate(((1.0, "剩余 12 个月"), (0.5, "剩余 6 个月"), (1 / 12, "剩余 1 个月"))):
        g = G[np.isclose(G.tau, tau)]
        g0 = g[g.net == NETS[0][0]].sort_values("x")
        x, da, ww = g0.x.values, g0.dabs.values, g0.ww.values
        for ax in axes[:, j]:
            ax.fill_between(x, da - ww, da + ww, color=ORANGE, alpha=0.3, lw=0, label="WW 带 γ1000（规则 A、B）")
        for tg, name in NETS:
            h = g[g.net == tg].sort_values("x")
            key = name.split(" ", 1)[1]
            c, ls = NSTY[key]
            if tg.startswith("ntb"):
                row = 0 if "_c2" in tg else 1
                axes[row, j].plot(h.x, h.dabs + h.lo, color=c, ls=ls, lw=1.0, label=name + "（下沿、上沿）")
                axes[row, j].plot(h.x, h.dabs + h.hi, color=c, ls=ls, lw=1.0)
            else:
                axes[2, j].plot(h.x, h.dabs + h.q, color=c, ls=ls, lw=1.1, label=name + "（持仓）")
        for ax in axes[:, j]:
            ax.plot(x, da, color=NAVY, lw=1.4, label="BS delta（目标持股）")
            ax.axvline(1.0, color=GREY, lw=0.6, ls=":")
        axes[0, j].set_title(lab)
        axes[2, j].set_xlabel("S / K")
    axes[0, 0].set_ylabel("不交易带 _c2\n持股（名义本金 %）", fontsize=8)
    axes[1, 0].set_ylabel("不交易带 _c6\n持股（名义本金 %）", fontsize=8)
    axes[2, 0].set_ylabel("前馈\n持股（名义本金 %）", fontsize=8)
    hs, ls_ = [], []
    for a_ in axes.ravel():
        for h_, l_ in zip(*a_.get_legend_handles_labels()):
            if l_ not in ls_:
                hs.append(h_); ls_.append(l_)
    fig.legend(hs, ls_, loc="lower center", ncol=4, fontsize=7.2, bbox_to_anchor=(0.5, -0.06))
    save(fig, "nets_grid_abs.png")


def fig_nets_path_abs():
    """同 fig_nets_path 那一段，画绝对位置：BS delta（目标持股）、WW 带、不交易带网络在收盘状态上的带、网络收盘时的持仓，名义本金 %。读 nets_path_days.csv。"""
    D = pd.read_csv(TAB / "nets_path_days.csv", parse_dates=["date"])
    fig, axes = plt.subplots(len(NSHOW) + 1, 1, figsize=(10.5, 7.2), sharex=True, gridspec_kw=dict(hspace=0.38))
    dt, da = D.date, D.dabs
    axes[0].plot(dt, D.S_K, color=NAVY, lw=1.1)
    axes[0].set_ylabel("S / K")
    axes[0].set_title(f"实例：海康威视（002415）近 1 年那批（{dt.iloc[0]:%Y-%m-%d} 到 {dt.iloc[-1]:%Y-%m-%d}），网络每 30 分钟可以调（绝对位置）")
    for ax, (tg, lab) in zip(axes[1:], NSHOW):
        col = PURPLE if "_c2" in tg else RED
        ax.fill_between(dt, da - D.ww, da + D.ww, color=ORANGE, alpha=0.3, lw=0, label="WW 带 γ1000")
        if tg.startswith("ntb"):
            ax.fill_between(dt, da + D[f"lo|{tg}"], da + D[f"hi|{tg}"], color=col, alpha=0.15, lw=0, label=f"{lab} 收盘状态上的带")
        ax.plot(dt, da, color=NAVY, lw=1.2, label="BS delta（目标持股）")
        ax.plot(dt, da + D[f"dev|{tg}"], color=col, lw=1.1, ls="--", label=f"{lab}：收盘时的持仓")
        ax.set_ylabel("持股（名义本金 %）", fontsize=8)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=6.8, ncol=4)
    save(fig, "nets_path_abs.png")


if __name__ == "__main__":
    fig_band_static(); fig_band_path(); fig_frontier(); fig_rule_decomp(); fig_windows(); fig_liq(); fig_nets_grid(); fig_nets_path(); fig_nets_grid_abs(); fig_nets_path_abs()
    print("figs ->", FIG)
