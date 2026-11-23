"""卖出雪球报告的图（读 outputs/report_snowball/tables 与 example_*.csv），写 outputs/report_snowball/figs/*.png。
python report/snowball_report_figs.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# 规则名同 src/report_snowball.py（不 import 它：那边会带进回测框架的全部依赖）
R_NAME = "自适应拆单 γ6 + 上限 10% + 强收 + 涨跌停推迟 + 炸板"
C48 = "48c 手续费带 γ_b1000（按方向）+ 带外按 γ6 往带边靠"
INC_NAME = "现任：WW γ30 + 上限 5% + 强收 + 涨跌停推迟"

OUT = ROOT / "outputs" / "report_snowball"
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
A, B = R_NAME, C48
LA, LB = "规则 A：自适应拆单 + 条件（R）", "规则 B：A + 手续费带（48c）"
CATS = ["第 1 个月敲出", "第 2–3 个月敲出", "第 4–6 个月敲出", "第 7–12 个月敲出", "敲入后敲出",
        "到期：没敲入也没敲出", "到期：敲入后没敲出", "数据结束时还没了结"]
D48 = "48d 手续费带 γ_b3000（按方向）+ 带外按 γ6 往带边靠"
SHOW = {A: "规则 A：R（自适应拆单 γ6 + 条件）", B: "规则 B：A + 手续费带 γ_b1000（48c）", D48: "A + 手续费带 γ_b3000（48d）",
        INC_NAME: "现任：WW γ30 + 强收 + 涨跌停推迟（上限 5%）", "拆单 50% + 上限 10% + 强收 + 涨跌停推迟": "拆单 50% + 强收 + 涨跌停推迟",
        "手续费带 γ_b1000 + 带外按 γ6 往带边靠 + 上限 10%": "手续费带 γ_b1000 + 慢速（不加条件）", "自适应拆单 γ6 + 上限 10%": "自适应拆单 γ6（不加条件）"}


def show(r):
    return SHOW.get(r, r.replace(" + 上限 10%", ""))


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ───────────────────────── 1. 手续费带长什么样 ─────────────────────────
def fig_band_static():
    """vol 35%、公允票息、未敲入：目标持股（= 查表 delta）和 48c 的手续费带（卖出一侧万 7、买入一侧万 2，γ_b = 1000）。"""
    from src import config as C
    from src.pricing import SnowballTable
    from src.backtest import ww_halfwidth
    tab = SnowballTable()
    sig = 0.35
    cp = tab.fair_coupon(sig)
    x = np.linspace(0.70, 1.15, 181)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.15], hspace=0.12))
    for j, (d, lab) in enumerate(((1, "剩余 12 个月"), (127, "剩余 6 个月"), (232, "剩余 1 个月"))):
        delta = np.array([tab.lookup("pre_delta", sig, d, v, cp) for v in x])
        gam = np.array([tab.lookup("pre_gamma", sig, d, v, cp) for v in x])
        dpost = np.array([tab.lookup("post_delta", sig, d, v, cp) for v in x])
        tgt = np.clip(delta, -C.DELTA_CAP, C.DELTA_CAP)
        hs = np.array([ww_halfwidth(C.FEE_SELL, v, g, 1000.0) for v, g in zip(x, gam)])
        hb = np.array([ww_halfwidth(C.FEE_BUY, v, g, 1000.0) for v, g in zip(x, gam)])
        ax = axes[0, j]
        ax.plot(x, tgt * x * 100, color=NAVY, lw=1.2, label="未敲入")
        ax.plot(x, np.clip(dpost, -C.DELTA_CAP, C.DELTA_CAP) * x * 100, color=NAVY, lw=1.0, ls="--", label="已敲入")
        ax.axvline(C.SB_KO, color=GREEN, lw=0.7, ls=":"); ax.axvline(C.SB_KI, color=RED, lw=0.7, ls=":")
        ax.set_title(lab)
        ax.set_ylim(-5, 205)
        ax = axes[1, j]
        ax.fill_between(x, -hb * x * 100, hs * x * 100, color=TEAL, alpha=0.3, lw=0, label="48c 手续费带（γ_b = 1000）")
        ax.plot(x, hs * x * 100, color=TEAL, lw=0.8); ax.plot(x, -hb * x * 100, color=TEAL, lw=0.8)
        ax.axhline(10, color=RED, lw=0.8, ls=":"); ax.axhline(-10, color=RED, lw=0.8, ls=":", label="净 delta 上限 ±10%")
        ax.axhline(0, color=GREY, lw=0.6)
        ax.axvline(C.SB_KO, color=GREEN, lw=0.7, ls=":"); ax.axvline(C.SB_KI, color=RED, lw=0.7, ls=":")
        ax.set_ylim(-11, 11)
        ax.set_xlabel("S / S0")
    axes[0, 0].set_ylabel("目标持股 = delta\n（名义本金 %）", fontsize=8)
    axes[1, 0].set_ylabel("持仓 − 目标（名义本金 %）", fontsize=8)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    axes[1, 0].legend(fontsize=7, loc="lower left")
    for ax in axes[0, 1:]:
        ax.tick_params(labelleft=False)
    for ax in axes[1, 1:]:
        ax.tick_params(labelleft=False)
    save(fig, "band_static.png")


def fig_band_path(code, window, a=None, b=None, title=None):
    df = pd.read_csv(OUT / f"example_{code}_{window}.csv", parse_dates=["date"], index_col="date")
    e = int(df.end_idx.iloc[0])
    df = df.iloc[: e + 2]                      # 起息到结束，再多一天（平仓日之后）
    if a:
        df = df.loc[a:b]
    df["ndA"], df["ndB"] = df.rec - df.target, df.c48 - df.target
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 5.0), sharex=True, gridspec_kw=dict(height_ratios=[1.0, 0.8, 1.2], hspace=0.32))
    ax = axes[0]
    ax.plot(df.index, df.x, color=NAVY, lw=1.1)
    ax.axhline(1.0, color=GREEN, lw=0.7, ls=":"); ax.axhline(0.75, color=RED, lw=0.7, ls=":")
    ko = df[df.event == "KO"]; ki = df[df.event == "KI"]
    mat = df[df.event == "MAT"]
    for h, mk_, c, lab in ((ko, "^", GREEN, "敲出（当天平掉对冲）"), (mat, "s", NAVY, "到期（当天平掉对冲）"), (ki, "v", RED, "敲入")):
        if len(h):
            ax.scatter(h.index, df.x.reindex(h.index), marker=mk_, color=c, s=36, zorder=4, label=lab)
    ax.set_ylabel("S / S0", fontsize=8)
    ax.set_title(title or f"实例：{code}，{window}")
    ax.legend(loc="lower left", fontsize=7, ncol=2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    ax = axes[1]
    ax.plot(df.index, df.target, color=NAVY, lw=1.0, label="目标持股 = delta（结束当天为 0）")
    ax.plot(df.index, df.rec, color=PURPLE, lw=0.8, ls="--", label="规则 A 的持股")
    ax.plot(df.index, df.c48, color=TEAL, lw=0.8, ls="--", label="规则 B 的持股")
    ax.set_ylabel("名义本金 %", fontsize=8)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7, ncol=3)
    ax = axes[2]
    ax.fill_between(df.index, df.band_lo, df.band_hi, color=TEAL, alpha=0.22, lw=0, label="48c 手续费带")
    ax.plot(df.index, df.ndA, color=PURPLE, lw=1.0, label="规则 A：持仓 − 目标")
    ax.plot(df.index, df.ndB, color=TEAL, lw=1.2, label="规则 B：持仓 − 目标")
    ax.axhline(10, color=RED, lw=0.7, ls=":"); ax.axhline(-10, color=RED, lw=0.7, ls=":")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylabel("名义本金 %", fontsize=8)
    ax.set_ylim(-11, 11)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7, ncol=4)
    for ax in axes:
        for t in ko.index:
            ax.axvline(t, color=GREEN, lw=0.4, alpha=0.5)
    save(fig, "band_path.png")


# ───────────────────────── 2. 前沿 ─────────────────────────
FAM_STYLE = {"基准": (NAVY, "s"), "固定间隔": (GREY, "v"), "固定带": (ORANGE, "o"), "WW 带": (PURPLE, "D"),
             "拆单": (GREEN, "P"), "手续费带": (TEAL, "^"), "加条件": (RED, "*")}
FAM_LABEL = {"基准": "每日对冲（基准）", "固定间隔": "固定间隔", "固定带": "固定带", "WW 带": "WW 不交易带",
             "拆单": "拆单", "手续费带": "手续费带 + 慢速", "加条件": "加条件"}


def fig_frontier():
    """左：平均多赚 vs 最差 5% 合约（横轴断开，固定间隔两个尾部很差的点画在左边窄栏里）；右：平均多赚 vs 对冲误差。默认成本口径。"""
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    s = pd.read_csv(TAB / "frontier_主口径.csv")
    fig = plt.figure(figsize=(10.5, 4.4))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.45, 1], wspace=0.2)
    inner = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[0.3, 1.15], wspace=0.06)
    axF = fig.add_subplot(inner[0]); axL = fig.add_subplot(inner[1], sharey=axF); axR = fig.add_subplot(outer[1])
    XF, XLm = (-145, -50), (-42, 42)        # 2026-11-05 重建定价表后：每 5 天 −135、每 2 天 −57（原来 −114 / −36）
    XR = (s.err.min() - 12, s.err.max() + 15)
    assert s.dcvar5.between(XF[0], XLm[1]).all() and not s.dcvar5.between(XF[1], XLm[0]).any(), "有点落在断开的区间里"
    YL = (-5, s.gain.max() * 1.1)

    def draw(ax, col):
        for fam, (c, m) in FAM_STYLE.items():
            h = s[s.family == fam].sort_values("trades")
            if fam in ("固定带", "WW 带", "固定间隔") and len(h) > 1:
                ax.plot(h[col], h.gain, color=c, lw=0.9, alpha=0.7)
            if fam == "拆单":
                hh = h[~h.rule.str.startswith("自适应")].sort_values("trades")
                ax.plot(hh[col], hh.gain, color=c, lw=0.9, alpha=0.7)
            ax.scatter(h[col], h.gain, color=c, marker=m, s=70 if fam == "加条件" else 30, label=FAM_LABEL[fam], zorder=3,
                       edgecolor="white", linewidth=0.4)
        for rr_ in (A, B):
            x0 = s[s.rule == rr_].iloc[0]
            ax.scatter([x0[col]], [x0.gain], s=150, facecolor="none", edgecolor="black", linewidth=1.0, zorder=5)
        ax.axhline(0, color=GREY, lw=0.6)

    def note(ax, rule, txt, off, ha="left", **kw):
        r = s[s.rule == rule].iloc[0]
        col = "err" if ax is axR else "dcvar5"
        ax.annotate(f"{txt}（{int(r.pos)}/9）", (r[col], r.gain), fontsize=7.2, xytext=off, textcoords="offset points", ha=ha,
                    fontweight="bold" if rule in (A, B) else "normal", color=RED if r.family == "加条件" else "#333333", **kw)

    for ax in (axF, axL):
        draw(ax, "dcvar5")
    axF.set_xlim(*XF); axL.set_xlim(*XLm)
    axF.set_xticks([-130, -80])
    axF.spines["right"].set_visible(False); axL.spines["left"].set_visible(False)
    axL.tick_params(axis="y", left=False, labelleft=False)
    for ax, x, dx in ((axF, 1, 0.015 * 1.15 / 0.3), (axL, 0, 0.015)):     # 断开记号
        ax.plot([x - dx, x + dx], [-0.015, 0.015], transform=ax.transAxes, color="black", lw=0.8, clip_on=False)
    axF.patch.set_visible(False); axL.patch.set_visible(False)
    axL.axvline(0, color=GREY, lw=0.6)
    note(axF, "每 5 天", "每 5 天", (5, -2)); note(axF, "每 3 天", "每 3 天", (4, 5))
    note(axF, "每 2 天", "每 2 天", (4, -9))
    note(axL, DAILY, "每日对冲（基准）", (5, -3))
    note(axL, "WW γ10 + 上限 10%", "WW γ10", (5, 2))
    note(axL, INC_NAME, "现任", (6, -4))
    note(axL, "自适应拆单 γ6 + 上限 10%", "自适应拆单（不加条件）", (-6, -4), ha="right")
    note(axL, B, "B：A + 手续费带", (-8, 4), ha="right")
    note(axL, A, "A：R", (8, -6))
    axF.set_ylabel("平均多赚（bp/份，相对每日对冲）", fontsize=8)
    axL.set_xlabel(f"最差 5% 合约的平均盈亏变化（bp/份，越往右尾部越好；横轴在 −{-XF[1]} 到 −{-XLm[0]} 之间断开）", fontsize=8)
    axL.xaxis.set_label_coords(0.4, -0.1)
    axL.set_title("收益与尾部")
    axF.set_ylim(*YL)

    draw(axR, "err")
    axR.axvline(float(s[s.rule == DAILY].err.iloc[0]), color=GREY, lw=0.6)
    axR.set_xlim(*XR); axR.set_ylim(*YL)
    note(axR, B, "B", (7, 2)); note(axR, A, "A", (7, -6))
    note(axR, "每 5 天", "每 5 天", (-5, 6), ha="right"); note(axR, "每 3 天", "每 3 天", (5, -3))
    note(axR, "WW γ10 + 上限 10%", "WW γ10", (5, 2))
    note(axR, DAILY, "每日对冲（基准）", (5, -3))
    axR.set_xlabel("对冲误差：每份合约逐日盈亏的波动（bp，越往左越稳）", fontsize=8)
    axR.set_ylabel("平均多赚（bp/份，相对每日对冲）", fontsize=8)
    axR.set_title("收益与对冲误差")
    h, l = axL.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=7, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    fig.subplots_adjust(bottom=0.2)
    save(fig, "frontier.png")


def fig_rule_decomp():
    t = pd.read_csv(TAB / "rule_attrib.csv")
    t = t[t.rule != DAILY].sort_values("gain")
    labs = [show(r) for r in t.rule]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    pos_left = np.zeros(len(t)); neg_left = np.zeros(len(t))
    for col, c, lab in (("exposure", PURPLE, "敞口"), ("fee_saved", NAVY, "省下的手续费"), ("impact_saved", ORANGE, "省下的冲击")):
        v = t[col].values
        left = np.where(v >= 0, pos_left, neg_left)
        ax.barh(y, v, left=left, color=c, height=0.65, label=lab)
        pos_left = pos_left + np.where(v >= 0, v, 0); neg_left = neg_left + np.where(v < 0, v, 0)
    ax.scatter(t.gain, y, color="black", s=12, zorder=4, label="合计")
    span = max(pos_left.max(), -neg_left.min())
    for yi, g, right in zip(y, t.gain, pos_left):
        ax.text(max(g, right) + 0.02 * span, yi, f"{g:+.1f}", va="center", fontsize=6.5)
    ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=6.8)
    for tl, r in zip(ax.get_yticklabels(), t.rule):
        if r in (A, B):
            tl.set_fontweight("bold"); tl.set_color(RED)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlabel("相对每日对冲，bp/份（数字 = 合计）", fontsize=8)
    ax.set_xlim(neg_left.min() * 1.1 - 1, pos_left.max() * 1.18 + 1)
    ax.legend(fontsize=6.8, loc="lower right")
    ax.set_title("各规则多赚的钱从哪来")
    save(fig, "rule_decomp.png")


# ───────────────────────── 3. 逐年 ─────────────────────────
def fig_windows():
    w = pd.read_csv(TAB / "windows_主口径.csv")
    order = [str(y) for y in range(2018, 2026)] + ["last1y"]
    lab = [o if o != "last1y" else "近1年\n(25-10)" for o in order]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.8))
    xx = np.arange(len(order))
    for ax, col, title in ((axes[0], "gain", "平均多赚（bp/份）"), (axes[1], "dcvar5", "最差 5% 合约的变化（bp/份）")):
        for k, (r, c, l) in enumerate(((A, PURPLE, LA), (B, TEAL, LB))):
            v = w[w.rule == r].set_index("window").reindex(order)[col]
            ax.bar(xx + (k - 0.5) * 0.38, v, width=0.38, color=c, label=l)
        ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_title(title + "，相对每日对冲")
    axes[0].set_ylim(0, w[w.rule.isin([A, B])].gain.max() * 1.25)
    axes[0].legend(fontsize=7, loc="upper left", ncol=2)
    save(fig, "windows.png")


# ───────────────────────── 4. 按结局分 ─────────────────────────
def fig_outcome():
    t = pd.read_csv(TAB / "legs_by_outcome.csv")
    t = t[(t["sample"] == "711") & (t.kind == "1 月起息") & (t.scenario == "主口径")]
    d = t[t.rule == DAILY].set_index("cat").reindex(CATS)
    a = t[t.rule == A].set_index("cat").reindex(CATS)
    b = t[t.rule == B].set_index("cat").reindex(CATS)
    y = np.arange(len(CATS))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True, gridspec_kw=dict(width_ratios=[0.75, 1.35, 1.0], wspace=0.08))
    ax = axes[0]
    ax.barh(y, d.share * 100, color=NAVY, height=0.62)
    for yi, s_, l_ in zip(y, d.share, d.life):
        ax.text(s_ * 100 + 1, yi, f"{s_ * 100:.0f}%，{l_:.0f} 天", va="center", fontsize=6.8)
    ax.set_yticks(y); ax.set_yticklabels(CATS, fontsize=7.5)
    ax.set_xlim(0, d.share.max() * 100 * 1.65)
    ax.set_title("份数占比、平均存续", fontsize=9)
    ax.set_xlabel("占全部份数 %", fontsize=7.5)
    ax = axes[1]
    d["cost"] = -(d.fee + d.impact)
    comp = [("gamma", "gamma", RED), ("theta", "theta（含资金）", GREEN), ("vega", "vega", PURPLE), ("event", "敲入 / 敲出 / 到期跳变", ORANGE),
            ("resid", "高阶残差", "#c9b28f"), ("delta_net", "delta 净额", GREY), ("cost", "手续费 + 冲击", NAVY)]
    pos = np.zeros(len(CATS)); neg = np.zeros(len(CATS))
    for col, lab, c in comp:
        v = d[col].values
        ax.barh(y, v, left=np.where(v >= 0, pos, neg), color=c, height=0.62, label=lab)
        pos += np.where(v >= 0, v, 0); neg += np.where(v < 0, v, 0)
    ax.scatter(d.pnl, y, color="black", s=14, zorder=4, label="合计")
    for yi, v in zip(y, d.pnl):
        ax.text(pos.max() * 1.02, yi, f"{v:+.0f}", va="center", fontsize=6.8)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlim(neg.min() * 1.05, pos.max() * 1.25)
    ax.set_title("每日对冲：每份雪球的 PnL 分解（bp）", fontsize=9)
    ax.legend(fontsize=6.4, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    ax = axes[2]
    ax.barh(y + 0.19, a.gain, 0.38, color=PURPLE, label="规则 A − 每日对冲")
    ax.barh(y - 0.19, b.gain, 0.38, color=TEAL, label="规则 B − 每日对冲")
    for yi, va, vb in zip(y, a.gain, b.gain):
        ax.text(max(va, vb) + 1.5, yi, f"{va:+.0f} / {vb:+.0f}", va="center", fontsize=6.6)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlim(min(0, a.gain.min(), b.gain.min()) - 2, max(a.gain.max(), b.gain.max()) * 1.4)
    ax.set_title("相对每日对冲：每份多赚（bp）", fontsize=9)
    ax.legend(fontsize=6.6, loc="lower right")
    save(fig, "outcome.png")


# ───────────────────────── 5. 流动性 ─────────────────────────
def fig_liq():
    t = pd.read_csv(TAB / "liquidity.csv")
    lab = [f"{v:.1f} 亿" for v in t.adv_med]
    xx = np.arange(len(t))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.7))
    ax = axes[0]
    ax.bar(xx, t.fee_daily, 0.55, color=NAVY, label="手续费")
    ax.bar(xx, t.impact_daily, 0.55, bottom=t.fee_daily, color=ORANGE, label="冲击（模型估计，Y = 0.2）")
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    XLAB = "起息前 20 个交易日的日均成交额（按合约数五等分，标的是组中位数）"
    ax.set_xlabel(XLAB, fontsize=8)
    ax.set_title("每日对冲：每份合约的交易成本（bp）")
    ax.legend(fontsize=7)
    ax = axes[1]
    ax.bar(xx - 0.19, t.gain_A, 0.38, color=PURPLE, label=LA)
    ax.bar(xx + 0.19, t.gain_B, 0.38, color=TEAL, label=LB)
    ax.set_xticks(xx); ax.set_xticklabels(lab, fontsize=8)
    ax.set_xlabel(XLAB, fontsize=8)
    ax.set_title("规则相对每日对冲多赚（bp/份）")
    ax.legend(fontsize=7)
    save(fig, "liquidity.png")


if __name__ == "__main__":
    fig_band_static(); fig_frontier(); fig_rule_decomp(); fig_windows(); fig_outcome(); fig_liq()
    print("figs ->", FIG)
