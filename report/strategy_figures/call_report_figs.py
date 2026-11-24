"""卖出 call 报告的图（读 outputs/report_call/tables 与 example_*.csv），写 outputs/report_call/figs/*.png。
python -m report.call_report_figs
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "report_call"
TAB, FIG = OUT / "tables", OUT / "figs"
FIG.mkdir(parents=True, exist_ok=True)

for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 100})
NAVY, ORANGE, TEAL, GREY, RED, GREEN, PURPLE = "#1b2a3a", "#e07a3f", "#2a9d8f", "#9aa5b1", "#b3261e", "#3d7a3d", "#7b5ea7"
DAILY = "每日对冲"
A = "现任：每日 + 强收不追"
B = "推荐：Zakamouline γ1000 + 强收 + VWAP + 炸板不追"
LA, LB = "规则 A：每日对冲 + 强收不追", "规则 B：不交易带 + 三类不追"
Y_IMPACT, PHI_STAR, NOTIONAL = 0.2, 1e-3, 3e6
LAM_FEE = (0.0002 + 0.0007) / 2


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ───────────────────────── 1. 条带长什么样 ─────────────────────────
def bs(x, tau, sig, r=0.02):
    d1 = (np.log(x) + (r + 0.5 * sig ** 2) * tau) / (sig * np.sqrt(tau))
    return norm.cdf(d1), norm.pdf(d1) / (x * sig * np.sqrt(tau))


def zak_band(x, tau, sig, lam, g=1000):
    """与 src/p3.zak_cols 同一公式：返回（中心偏移、半宽），单位：份数（名义本金为 1）。"""
    delta, gx = bs(x, tau, sig)
    h0 = lam / (g * x * sig ** 2 * tau)
    hw = 1.08 * lam ** 0.31 / sig ** 0.25 * (gx / g) ** 0.5
    hs = 6.85 * lam ** 0.78 / sig ** 0.25 * (g * x ** 2 * gx) ** 0.15
    zc = bs(x, tau, sig * np.sqrt(1 + hs))[0] - delta
    return zc, hw + h0, delta, gx


def ww_band(x, tau, sig, lam, g=1000):
    _, gx = bs(x, tau, sig)
    return (1.5 * lam * x * gx ** 2 / g) ** (1 / 3)


def lam_typ(sig, adv=2e8):
    phi = 0.02 * NOTIONAL / adv
    sd = sig / np.sqrt(252)
    return LAM_FEE + Y_IMPACT * sd * np.sqrt(phi) * min(1.0, np.sqrt(phi / PHI_STAR))


def fig_band_static():
    sig = 0.35
    lam = lam_typ(sig)
    x = np.linspace(0.6, 1.6, 400)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
    for ax, (tau, lab) in zip(axes, ((1.0, "剩余 12 个月"), (0.5, "剩余 6 个月"), (1 / 12, "剩余 1 个月"))):
        zc, zh, delta, gx = zak_band(x, tau, sig, lam)
        lo, hi = (zc - zh) * x * 100, (zc + zh) * x * 100
        ww = ww_band(x, tau, sig, lam) * x * 100
        ax.fill_between(x, lo, hi, color=TEAL, alpha=0.25, lw=0, label="Zakamouline 不交易带")
        ax.plot(x, zc * x * 100, color=TEAL, lw=1, ls="--", label="带中心（偏离 BS delta）")
        ax.plot(x, ww, color=ORANGE, lw=1, label="WW 带（对照）")
        ax.plot(x, -ww, color=ORANGE, lw=1)
        ax.axhline(5, color=RED, lw=0.8, ls=":"); ax.axhline(-5, color=RED, lw=0.8, ls=":", label="净 delta 上限 ±5%")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(lab)
        ax.set_xlabel("S / K")
        ax.set_ylim(-6, 6)
    axes[0].set_ylabel("持仓 − BS delta（名义本金 %）")
    axes[0].legend(loc="lower left", fontsize=7)
    save(fig, "band_static.png")


def fig_band_path(code="002415", name="海康威视", a="2026-05-15", b="2026-09-15"):
    df = pd.read_csv(OUT / f"example_{code}_last1y.csv", parse_dates=["date"], index_col="date")
    df["lo"] = df.center - df.hw - df.target
    df["hi"] = df.center + df.hw - df.target
    df["ndB"], df["ndA"], df["ndZ"] = df.rec - df.target, df.inc - df.target, df.zak - df.target
    # 红叉 = 顺着当天涨跌的那笔没做。不能用"持股数没变"判断：那笔太大时 5% 上限会拉回一部分，持股数变了，
    # 偏离最大的那几天反而漏标。按手取整会让带边差约 0.05%，所以留 0.1% 余量。
    tol = 0.1
    frzA = (df.ndA.abs() > 2 * tol) & (df.limit == 0)               # A 平时每天调到目标：有偏离 = 当天强收不追
    frzB = (df.rec_dir != 0) & ((df.ndB > df.hi + tol) | (df.ndB < df.lo - tol))   # 信号日且越出带（带内本来就不用调）
    df = df.loc[a:b]
    frzA, frzB = frzA.loc[a:b], frzB.loc[a:b]
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 4.9), sharex=True, gridspec_kw=dict(height_ratios=[0.9, 1.2, 1.2], hspace=0.32))
    ax = axes[0]
    ax.plot(df.index, df.S, color=NAVY, lw=1.1)
    ax.set_ylabel("S / K")
    ax.set_title(f"实例：{name}（{code}）卖出平值 call，2026 年 5–9 月（近 1 年样本内的一段）")
    ax = axes[1]
    ax.axhline(0, color=NAVY, lw=1.0, label="每日对冲（基准）：始终 ≈ 0")
    ax.plot(df.index, df.ndA, color=PURPLE, lw=1.1, label="规则 A：持仓 − 目标")
    ax.scatter(df.index[frzA], df.ndA[frzA], s=16, marker="x", color=RED, zorder=4, label="强收日：顺着当天涨跌的那笔不追")
    ax.set_ylabel("名义本金 %")
    ax = axes[2]
    ax.fill_between(df.index, df.lo, df.hi, color=TEAL, alpha=0.22, lw=0, label="Zakamouline 不交易带")
    ax.plot(df.index, df.ndZ, color=GREY, lw=0.9, label="只用不交易带（不加信号）")
    ax.plot(df.index, df.ndB, color=TEAL, lw=1.2, label="规则 B：持仓 − 目标")
    ax.scatter(df.index[frzB], df.ndB[frzB], s=16, marker="x", color=RED, zorder=4, label="三类日子：顺着当天涨跌的那笔不追")
    ax.set_ylabel("名义本金 %")
    for ax in axes[1:]:
        ax.axhline(5, color=RED, lw=0.7, ls=":"); ax.axhline(-5, color=RED, lw=0.7, ls=":")
        ax.set_ylim(-6.2, 6.2)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7, ncol=4)   # 放在图框上方，不挡 −4% 到 −5% 那段
    save(fig, "band_path.png")


# ───────────────────────── 2. 前沿 ─────────────────────────
FAM_STYLE = {"基准": (NAVY, "s"), "固定间隔": (GREY, "v"), "固定带": (ORANGE, "o"), "WW 带": (PURPLE, "D"),
             "Zakamouline 带": (TEAL, "^"), "部分调整": (GREEN, "P"), "加条件": (RED, "*")}
FAM_LABEL = {"基准": "每日对冲（基准）", "固定间隔": "固定间隔", "固定带": "固定带", "WW 带": "WW 不交易带",
             "Zakamouline 带": "Zakamouline 不交易带", "部分调整": "部分调整（拆单）", "加条件": "加“不追”条件"}
SHORT = {A: "A：每日 + 强收不追", B: "B：Zak + 三类不追", "Zakamouline γ1000 + 上限 5% + 强收不追": "Zak + 强收",
         "Zakamouline γ1000 + 强收 + VWAP 不追": "Zak + 强收 + VWAP"}


def fig_frontier():
    """左：平均多赚 vs 最差 5% 合约（横轴断开，两个离得远的固定间隔点画在左边窄栏里）；右：平均多赚 vs 对冲误差。默认成本口径。"""
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    s = pd.read_csv(TAB / "frontier_主口径.csv")
    fig = plt.figure(figsize=(10.5, 4.4))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.45, 1], wspace=0.2)
    inner = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.3, 1.15], wspace=0.06)
    axF = fig.add_subplot(inner[0]); axL = fig.add_subplot(inner[1], sharey=axF); axR = fig.add_subplot(outer[1])
    XF, XLm = (-195, -62), (-58, 72)
    XR = (min(444, s.err.min() - 10), max(524, s.err.max() + 6))
    assert s.dcvar5.between(XF[0], XLm[1]).all() and not s.dcvar5.between(XF[1], XLm[0]).any(), "有点落在断开的区间里"
    assert s.err.between(*XR).all()

    def draw(ax, col):
        for fam, (c, m) in FAM_STYLE.items():
            h = s[s.family == fam].sort_values("trades")
            if fam in ("固定带", "WW 带", "Zakamouline 带", "固定间隔", "部分调整") and len(h) > 1:
                ax.plot(h[col], h.gain, color=c, lw=0.9, alpha=0.7)
            ax.scatter(h[col], h.gain, color=c, marker=m, s=70 if fam == "加条件" else 30, label=FAM_LABEL[fam], zorder=3,
                       edgecolor="white", linewidth=0.4)
        for rr_ in (A, B):
            x0 = s[s.rule == rr_].iloc[0]
            ax.scatter([x0[col]], [x0.gain], s=150, facecolor="none", edgecolor="black", linewidth=1.0, zorder=5)
        ax.axhline(0, color=GREY, lw=0.6)

    def note(ax, rule, txt, off, ha="left", **kw):
        r = s[s.rule == rule].iloc[0]
        col = "err" if ax is axR else "dcvar5"
        ax.annotate(f"{txt}（{int(r.pos)}/9）", (r[col], r.gain), fontsize=7.5, xytext=off, textcoords="offset points", ha=ha,
                    fontweight="bold" if rule in (A, B) else "normal", color=RED if r.family == "加条件" else "#333333", **kw)

    for ax in (axF, axL):
        draw(ax, "dcvar5")
    axF.set_xlim(*XF); axL.set_xlim(*XLm)
    axF.set_xticks([-180, -120])
    axF.spines["right"].set_visible(False); axL.spines["left"].set_visible(False)
    axL.tick_params(axis="y", left=False, labelleft=False)
    for ax, x, dx in ((axF, 1, 0.015 * 1.15 / 0.3), (axL, 0, 0.015)):     # 断开记号（两段斜线同角度）
        ax.plot([x - dx, x + dx], [-0.015, 0.015], transform=ax.transAxes, color="black", lw=0.8, clip_on=False)
    axF.patch.set_visible(False); axL.patch.set_visible(False)
    axL.axvline(0, color=GREY, lw=0.6)
    note(axF, "每 5 天", "每 5 天", (5, 4)); note(axF, "每 3 天", "每 3 天", (4, 5))
    note(axL, "每 2 天", "每 2 天", (5, -3))
    note(axL, "每日对冲", "每日对冲（基准）", (5, -3))
    note(axL, "固定带 ±5%", "固定带 ±5%", (5, -3))
    note(axL, "部分调整 50% + 上限 5%", "拆单 50%", (-6, -3), ha="right")
    note(axL, "部分调整 50% + 上限 5% + 强收不追", "拆单 50% + 强收", (-7, 2), ha="right")
    note(axL, B, "B：不交易带 + 三类不追", (0, 9), ha="center")
    note(axL, A, "A：每日 + 强收不追", (0, -15), ha="center")
    for fam, txt, pick, dx, dy in (("WW 带", "WW 带 γ30–1000", "max", 8, -6), ("Zakamouline 带", "Zakamouline 带 γ300–3000", "min", 6, -11),
                                   ("固定带", "固定带 ±1%–±3%", "top", 6, 2)):
        h = s[(s.family == fam) & (s.rule != "固定带 ±5%")]
        r0 = h.loc[h.dcvar5.idxmax()] if pick == "max" else (h.loc[h.gain.idxmin()] if pick == "min" else h.loc[h.gain.idxmax()])
        axL.annotate(txt, (r0.dcvar5, r0.gain), fontsize=6.5, xytext=(dx, dy), textcoords="offset points", color=FAM_STYLE[fam][0])
    axF.set_ylabel("平均多赚（bp/年，相对每日对冲）", fontsize=8)
    axL.set_xlabel("最差 5% 合约的平均盈亏变化（bp/年，越往右尾部越好；横轴在 −60 处断开）", fontsize=8)
    axL.xaxis.set_label_coords(0.4, -0.1)
    axL.set_title("收益与尾部")
    axF.set_ylim(-1.5, 31)

    draw(axR, "err")
    axR.axvline(float(s[s.rule == DAILY].err.iloc[0]), color=GREY, lw=0.6)
    axR.set_xlim(*XR); axR.set_ylim(-1.5, 31)
    note(axR, B, "B", (8, 2)); note(axR, A, "A", (-11, -3), ha="right")
    note(axR, "部分调整 50% + 上限 5% + 强收不追", "拆单 50% + 强收", (6, -3))
    note(axR, "每 5 天", "每 5 天", (-5, 6), ha="right"); note(axR, "固定带 ±5%", "固定带 ±5%", (5, -3))
    note(axR, "每日对冲", "每日对冲（基准）", (5, -3))
    axR.set_xlabel("对冲误差：每份合约逐日盈亏的波动（bp/年，越往左越稳）", fontsize=8)
    axR.set_ylabel("平均多赚（bp/年，相对每日对冲）", fontsize=8)
    axR.set_title("收益与对冲误差")
    h, l = axL.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(bottom=0.2)
    save(fig, "frontier.png")


def fig_rule_decomp():
    """各对冲规则相对每日对冲多赚的来源：敞口、省下的手续费、省下的冲击（横向堆叠，黑点 = 合计）。"""
    t = pd.read_csv(TAB / "rule_attrib.csv")
    t = t[t.rule != DAILY].sort_values("gain")
    names = {A: LA, B: LB}
    labs = [names.get(r, r.replace(" + 上限 5%", "").replace("部分调整", "拆单")) for r in t.rule]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    pos_left = np.zeros(len(t)); neg_left = np.zeros(len(t))
    for col, c, lab in (("exposure", PURPLE, "敞口"), ("fee_saved", NAVY, "省下的手续费"), ("impact_saved", ORANGE, "省下的冲击")):
        v = t[col].values
        left = np.where(v >= 0, pos_left, neg_left)
        ax.barh(y, v, left=left, color=c, height=0.65, label=lab)
        pos_left = pos_left + np.where(v >= 0, v, 0); neg_left = neg_left + np.where(v < 0, v, 0)
    ax.scatter(t.gain, y, color="black", s=12, zorder=4, label="合计")
    for yi, g, right in zip(y, t.gain, pos_left):
        ax.text(max(g, right) + 0.5, yi, f"{g:+.1f}", va="center", fontsize=6.5)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=6.8)
    for tl, r in zip(ax.get_yticklabels(), t.rule):
        if r in (A, B):
            tl.set_fontweight("bold"); tl.set_color(RED)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("相对每日对冲，bp/年（数字 = 合计）", fontsize=8)
    ax.set_xlim(t[["exposure"]].min().min() - 1, pos_left.max() + 3.5)
    ax.legend(fontsize=6.8, loc="lower right")
    ax.set_title("各规则多赚的钱从哪来")
    save(fig, "rule_decomp.png")


# ───────────────────────── 3. 逐年 ─────────────────────────
def fig_windows():
    w = pd.read_csv(TAB / "windows_主口径.csv")
    order = [str(y) for y in range(2018, 2026)] + ["last1y"]
    lab = [o if o != "last1y" else "近1年" for o in order]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.8))
    xx = np.arange(len(order))
    for ax, col, title in ((axes[0], "gain", "平均多赚（bp/年）"), (axes[1], "dcvar5", "最差 5% 合约的变化（bp/年）")):
        for k, (r, c, l) in enumerate(((A, PURPLE, LA), (B, TEAL, LB))):
            v = w[w.rule == r].set_index("window").reindex(order)[col]
            ax.bar(xx + (k - 0.5) * 0.38, v, width=0.38, color=c, label=l)
        ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(title + "，相对每日对冲")
    axes[0].legend(fontsize=7, loc="upper left")
    save(fig, "windows.png")


def fig_hist():
    j = pd.read_csv(TAB / "contract_gain.csv")
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    bins = np.linspace(-300, 300, 61)
    for r, c, l in ((A, PURPLE, LA), (B, TEAL, LB)):
        ax.hist(j[j.rule == r].dpnl.clip(-300, 300), bins=bins, histtype="step", color=c, lw=1.2, label=l, density=True)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("单份合约一年相对每日对冲（bp，截断在 ±300）")
    ax.set_yticks([])
    ax.legend(fontsize=7)
    ax.set_title("单份合约的增益分布（711 只 × 9 个窗口）")
    save(fig, "hist.png")


# ───────────────────────── 4. RV vs 定价 vol ─────────────────────────
def fig_rv():
    t = pd.read_csv(TAB / "rv_buckets.csv")
    lab = [f"{a:.2f}–{b:.2f}" for a, b in zip(t.lo, t.hi)]
    xx = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.9))
    ax = axes[0]
    ax.bar(xx - 0.27, t.gamma, 0.27, color=RED, label="gamma 损益")
    ax.bar(xx, t.theta, 0.27, color=GREEN, label="theta 收入")
    ax.bar(xx + 0.27, t.daily_pnl, 0.27, color=NAVY, label="每日对冲总 PnL")
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel("实现波动 / 定价波动（按合约数五等分）")
    ax.set_title("每日对冲：PnL 由实现 vs 定价波动决定（bp/年）")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.bar(xx - 0.19, t.gain_A, 0.38, color=PURPLE, label=LA)
    ax.bar(xx + 0.19, t.gain_B, 0.38, color=TEAL, label=LB)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel("实现波动 / 定价波动（按合约数五等分）")
    ax.set_title("规则相对每日对冲多赚（bp/年）")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylim(0, max(t.gain_A.max(), t.gain_B.max()) * 1.45)
    ax.legend(fontsize=7, loc="upper right")
    save(fig, "rv.png")


# ───────────────────────── 5. PnL 归因 ─────────────────────────
def hbar(ax, items, title, fmt="{:+.0f}", colors=None):
    labs = [l for l, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    cols = colors[::-1] if colors else [NAVY if l == "合计" else (GREEN if v >= 0 else RED) for l, v in zip(labs, vals)]
    ax.barh(range(len(vals)), vals, color=cols, height=0.62)
    span = max(abs(min(vals)), abs(max(vals)))
    for i, v in enumerate(vals):
        ax.text(v + (0.02 * span if v >= 0 else -0.02 * span), i, fmt.format(v), va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(labs, fontsize=8)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlim(-1.25 * span, 1.25 * span)
    ax.set_title(title)


def fig_attrib():
    a = pd.read_csv(TAB / "attribution.csv")
    g = pd.read_csv(TAB / "gain_decomp.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    r = a[(a.rule == DAILY) & (a.group == "全部（2018–近1年）")].iloc[0]
    hbar(axes[0], [("gamma", r.gamma), ("theta", r.theta), ("vega", r.vega), ("高阶残差", r.resid), ("delta 净额", r.delta_net),
                   ("资金", r.fin), ("手续费", r.fee), ("冲击", r.impact), ("合计", r.total)],
         "每日对冲（基准）：PnL 分解，bp/年")
    for ax, rule, lab in ((axes[1], A, "规则 A"), (axes[2], B, "规则 B")):
        x = g[(g.rule == rule) & (g.group == "全部（2018–近1年）")].iloc[0]
        hbar(ax, [("敞口", x.exposure), ("省手续费", x.fee_saved), ("省冲击", x.impact_saved), ("资金", x.fin),
                  ("合计", x.total)], f"{lab} − 每日对冲，bp/年", fmt="{:+.1f}")
    fig.subplots_adjust(wspace=0.38)
    save(fig, "attrib.png")


# ───────────────────────── 6. 流动性 ─────────────────────────
def fig_liq():
    t = pd.read_csv(TAB / "liquidity.csv")
    lab = [f"{v:.1f} 亿" for v in t.adv_med]
    xx = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.7))
    ax = axes[0]
    ax.bar(xx, t.fee_daily, 0.55, color=NAVY, label="手续费")
    ax.bar(xx, t.impact_daily, 0.55, bottom=t.fee_daily, color=ORANGE, label="冲击（模型估计，Y = 0.2）")
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    XLAB = "合约开始前 20 个交易日的日均成交额（按合约数五等分，标的是组中位数）"
    ax.set_xlabel(XLAB, fontsize=8)
    ax.set_title("每日对冲一年的交易成本（bp）")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.bar(xx - 0.19, t.gain_A, 0.38, color=PURPLE, label=LA)
    ax.bar(xx + 0.19, t.gain_B, 0.38, color=TEAL, label=LB)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel(XLAB, fontsize=8)
    ax.set_title("规则相对每日对冲多赚（bp/年）")
    ax.legend(fontsize=7)
    save(fig, "liquidity.png")


if __name__ == "__main__":
    fig_band_static(); fig_band_path(); fig_frontier(); fig_rule_decomp(); fig_windows(); fig_liq()
    print("figs ->", FIG)
