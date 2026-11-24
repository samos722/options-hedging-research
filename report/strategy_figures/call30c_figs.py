"""卖出 call 每 30 分钟版报告（照 11-16 雪球每 30 分钟版 report/build_sb30b.py 的版式；用户 11-16："call能放照这个也做一下吗？"）的图。
读 outputs/report_call30/tables（src/final_report30c tables）和 p3/final_gain195c（src/final_gain195c run，第 195c 步），写 outputs/report_call30c/figs/。
不改 report/call30b_figs.py、report/sb30b_figs.py（另一个会话的文件），只 import call30b_figs 里的 BS / 带宽函数。
    /Users/yrx/opt/anaconda3/bin/python -m report.call30c_figs
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))
import call30b_figs as CB                                                  # bs、zak_band、ww_band、LAM、字体设置

TABC = ROOT / "outputs" / "report_call30" / "tables"
OUT = ROOT / "outputs" / "report_call30c"
TAB, FIG = OUT / "tables", OUT / "figs"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
G = P3 / "final_gain195c"
NAVY, ORANGE, TEAL, GREY, RED, GREEN, PURPLE, BLUE, MUTED = "#1b2a3a", "#e07a3f", "#2a9d8f", "#9aa5b1", "#b3261e", "#3d7a3d", "#7b5ea7", "#2f6db5", "#52514e"
DAILY = "每日 delta（基准）｜收盘"
A, B = "WW γ1000｜每 30 分钟", "WW γ1000｜收盘"
WINS = ["2021", "2022", "2023", "2024", "2025", "last1y"]
WL = [w if w != "last1y" else "近 1 年" for w in WINS]
PART = {"carried": "① 前一天收盘留下的持仓差", "open": "② 开盘那一笔", "intra": "③ 10:00–14:30 各笔"}
PLAB = {"carried": "前一天收盘留下的持仓差", "open": "开盘那一笔调仓", "intra": "10:00–14:30 各笔调仓"}
PCOL = {"carried": NAVY, "open": ORANGE, "intra": PURPLE, "fee": "#8c9aa8", "imp": "#c9b28f"}


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def X():
    return pd.read_csv(G / "extra.csv")


def xp(rr, what, part, col="per_contract"):
    x = X()
    return float(x[(x.rule == rr) & (x.what == what) & (x.part == part)][col].iloc[0])


def daily_rebal(name):
    """同 report/build_sb30b.py：没有不交易带、每期都调到目标的（前馈、不加 WW 带的回归）不放。"""
    base = str(name).split("｜")[0]
    if base.startswith(("前馈", "LSTM", "DDPG")):
        return True
    return base.startswith(("HedgeNet", "Delta-only", "Delta-Vega", "Hull-White", "Relaxed Hull-White")) and "+ WW 带" not in base


def fig_band_static():
    """vol 35%，剩余 12 / 6 / 1 个月，画绝对位置（11-17 用户："call的不要画差，你画绝对的delta图对比"；原来画"带 − δ"）：
    目标持股 δ（BS delta）、WW 带 γ1000（两条重点规则）、Zakamouline 带 γ100（每 30 分钟版按得分选出的，对照）。
    按股数（股数 ÷ (名义本金 ÷ 起息价)，%），即 BS delta 本身的单位。band_static_curves.csv 照旧存偏离 δ 的量（正文的数从这里取）。"""
    sig = 0.35
    x = np.linspace(0.6, 1.6, 501)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    rows = []
    for j, (tau, lab) in enumerate(((1.0, "剩余 12 个月（起息当天）"), (0.5, "剩余 6 个月"), (1 / 12, "剩余 1 个月"))):
        dl, gx = CB.bs(x, tau, sig)
        zc, zh = CB.zak_band(x, tau, sig, CB.LAM, 100)
        ww = CB.ww_band(x, tau, sig, CB.LAM)
        ax = axes[j]
        ax.fill_between(x, (dl + zc - zh) * 100, (dl + zc + zh) * 100, color=TEAL, alpha=0.25, lw=0, label="Zakamouline 带 γ100（对照）")
        ax.plot(x, (dl + ww) * 100, color=ORANGE, lw=1.0, label="WW 带 γ1000 的上沿、下沿（两条重点规则）")
        ax.plot(x, (dl - ww) * 100, color=ORANGE, lw=1.0)
        ax.plot(x, dl * 100, color=NAVY, lw=1.0, ls="--", label="目标持股 δ（BS delta）")
        ax.axvline(1.0, color=GREY, lw=0.6, ls=":")
        ax.set_ylim(-3, 103)
        ax.set_title(lab)
        ax.set_xlabel("S / K")
        rows += [dict(tau=tau, x=float(a), delta=float(b * 100), gamma=float(g_), ww_half=float(c * 100), zak_shift=float(e * 100), zak_half=float(f * 100))
                 for a, b, g_, c, e, f in zip(x, dl, gx, ww, zc, zh)]
    axes[0].set_ylabel("持股数量（%）")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.1))
    save(fig, "band_static.png")
    pd.DataFrame(rows).to_csv(TAB / "band_static_curves.csv", index=False, encoding="utf-8-sig")


def fig_band_path():
    """示例合约（第 195c 步按规则挑：近 1 年那批里收盘封涨停天数最多的一份）：S/K、目标持股 δ 和 WW γ1000 带、两条规则收盘时的持仓；下两排 = 持仓 − δ。按股数 %。"""
    z = np.load(G / "example.npz")
    dates = pd.to_datetime(z["dates"])
    S, d, half = z["S"], z["delta"] * 100, z["half"] * 100
    qA, qB, qD = z["qA"] * 100, z["qB"] * 100, z["qD"] * 100
    lim = z["lim"]
    up = lim > 0
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 6.6), sharex=True, gridspec_kw=dict(height_ratios=[0.8, 1.35, 1.35], hspace=0.36))
    ax = axes[0]
    ax.plot(dates, S, color=NAVY, lw=1.1, label="S / K")
    ax.scatter(dates[up], S[up], s=12, marker="^", color=RED, zorder=4, label="收盘封涨停")
    ax.axhline(1.0, color=GREY, lw=0.6, ls=":")
    ax.set_ylabel("S / K")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    # 11-17 用户："call的不要画差，你画绝对的delta图对比"：原来第 3、4 排画"持仓 − δ"，改成每条规则一排、都画持股本身
    for ax, q, col, ls_, lab in ((axes[1], qB, TEAL, "-", "收盘规则的持仓"), (axes[2], qA, PURPLE, "--", "盘中规则收盘时的持仓")):
        ax.fill_between(dates, d - half, d + half, color=ORANGE, alpha=0.35, lw=0, label="WW 带 γ1000（收盘状态）")
        ax.plot(dates, d, color=NAVY, lw=1.2, label="目标持股 δ")
        ax.plot(dates, qD, color=GREY, lw=0.9, label="每日对冲的持仓（封涨停那天买不进）")
        ax.plot(dates, q, color=col, lw=1.0, ls=ls_, label=lab)
        ax.scatter(dates[up], q[up], s=12, marker="^", color=RED, zorder=4, label="收盘封涨停")
        ax.set_ylabel("持股数量（%）")
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7, ncol=5)
    info = pd.read_csv(ROOT / "data" / "stock_info.csv", dtype={"code": str}).set_index("code")
    code = str(z["code"])
    name = info.loc[code, "name"] if code in info.index else code
    axes[0].set_title(f"实例：{name}（{code}）近 1 年那批的一份（{dates[0]:%Y-%m-%d} 起息，到 {dates[-1]:%Y-%m-%d}），收盘封涨停 {int(z['nup'])} 天")
    save(fig, "band_path.png")
    # 正文要用的数
    lv = np.arange(len(S)) >= 1
    rows = dict(code=code, name=name, start=str(dates[0].date()), stop=str(dates[-1].date()), days=len(S) - 1, nup=int(z["nup"]),
                pD=float(z["pD"]), pA=float(z["pA"]), pB=float(z["pB"]), d_min=float(d.min()), d_max=float(d.max()), S_max=float(S.max()), S_end=float(S[-1]),
                gapD_up=float(np.mean((qD - d)[up])), gapA_up=float(np.mean((qA - d)[up])), gapB_up=float(np.mean((qB - d)[up])),
                td_D=int((np.abs(np.diff(qD)) > 1e-9).sum()), td_B=int((np.abs(np.diff(qB)) > 1e-9).sum()),
                td_A=int(((np.abs(np.diff(z["hA"], axis=1)).sum(1)[1:] > 1e-9) | (np.abs(np.diff(qA)) > 1e-9)).sum()))
    pd.DataFrame([rows]).to_csv(TAB / "example.csv", index=False, encoding="utf-8-sig")
    return rows


CAT_STYLE = {"基准": (NAVY, "s"), "公式带": (ORANGE, "o"), "止损线": (MUTED, "X"), "止损线·回撤版": (MUTED, "P"), "大事件": ("#c2185b", "p"), "回归": (GREEN, "D"), "网络（模拟训）": (PURPLE, "^"), "网络（真实训）": (RED, "*")}


def fig_frontier():
    """同雪球第 11 页：左 = 平均多赚 vs 最差 5% 合约，右 = 平均多赚 vs 对冲误差（标准差），斜线 = 得分跟每日对冲相等。不画每天调仓的、网络。"""
    s = pd.read_csv(TABC / "frontier_主口径.csv")
    s = s[~s.rule.map(daily_rebal) & (s["cat"] != "机器学习")]
    nf = P3 / "final_callnn196" / "nets_frontier.csv"
    if nf.exists():                                                          # 第 196 步的两族集成（第 172 步的 _c2 / _c6 按入选条件不放）
        n_ = pd.read_csv(nf)
        n_ = n_[n_.rule.str.startswith("不交易带网络")].copy()
        n_["cat"] = np.where(n_.rule.str.contains("模拟训"), "网络（模拟训）", "网络（真实训）")
        s = pd.concat([s, n_[[c for c in s.columns if c in n_.columns]]], ignore_index=True)
    _fs = ROOT / "outputs" / "report_stop202" / "frontier_stop_call.csv"     # 11-17 用户"把这个规则放在那表里头……一起对比"：带教的止损线（src/final_stop_tab.py）
    if _fs.exists():
        s = pd.concat([s, pd.read_csv(_fs)[[c for c in s.columns if c in pd.read_csv(_fs).columns]]], ignore_index=True)
        s.loc[s.family == "带教的止损线·回撤版", "cat"] = "止损线·回撤版"   # 11-17 独立核对：累计版、回撤版要分得出
    _fx = ROOT / "outputs" / "report_stop202" / "frontier_extra_call.csv"    # 11-18 第 208 步：WW 带 + 大事件前调回 δ（src/final_tab208.py）
    if _fx.exists():
        _x = pd.read_csv(_fx)
        s = pd.concat([s, _x[[c for c in s.columns if c in _x.columns]]], ignore_index=True)
    s["intra"] = s.rule.str.endswith("｜每 30 分钟")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(wspace=0.22))
    for ax, col in ((axes[0], "dcvar5"), (axes[1], "err")):
        for c, (colr, m) in CAT_STYLE.items():
            for intra in (False, True):
                h = s[(s["cat"] == c) & (s.intra == intra)]
                if not len(h):
                    continue
                cn = {"公式带": "不交易带", "回归": "回归 + WW 带", "网络（模拟训）": "网络「模拟训」", "网络（真实训）": "网络「真实训·去漂移」", "止损线": "带教的止损线", "大事件": "WW 带 + 大事件前调回 δ", "止损线·回撤版": "带教的止损线·回撤版"}.get(c, c)
                lab = (("每 30 分钟调到 δ" if intra else "每日对冲（基准）") if c == "基准" else f"{cn}（{'每 30 分钟' if intra else '只在收盘'}）")
                ax.scatter(h[col], h.gain, marker=m, s=70 if m == "*" else 32, facecolor=colr if intra else "white", edgecolor=colr, linewidth=1.0, zorder=3, label=lab)
        OFF = {"dcvar5": {A: ((-30, 30), "right"), B: ((60, 12), "left"), DAILY: ((26, -12), "left")},          # 11-17：横轴被止损线拉宽，收盘规则的标注原来出了框
               "err": {A: ((50, 28), "left"), B: ((-70, 30), "right"), DAILY: ((-30, -12), "right")}}[col]
        for rr, tx in ((A, "盘中规则"), (B, "收盘规则"), (DAILY, "基准")):
            x0 = s[s.rule == rr].iloc[0]
            ax.scatter([x0[col]], [x0.gain], s=150, facecolor="none", edgecolor="black", linewidth=1.0, zorder=5)
            off, ha = OFF[rr]
            ax.annotate(f"{tx}（{int(x0.pos)}/{int(x0.n_win)} 批为正）" if rr != DAILY else tx, (x0[col], x0.gain), fontsize=7.5, xytext=off,
                        ha=ha, textcoords="offset points", fontweight="bold", arrowprops=dict(arrowstyle="-", color="black", lw=0.6, shrinkA=0, shrinkB=6))
        ax.axhline(0, color=GREY, lw=0.6)
        ax.set_ylabel("平均多赚（bp / 份，相对每日对冲）", fontsize=8)
    axes[0].axvline(0, color=GREY, lw=0.6)
    axes[0].set_xlabel("最差 5% 合约的平均盈亏变化（bp / 份，越往右尾部越好）", fontsize=8)
    axes[0].set_title("收益与尾部")
    e0 = float(s[s.rule == DAILY].err.iloc[0])
    axes[1].axvline(e0, color=GREY, lw=0.6)
    xl = axes[1].get_xlim()
    xs_ = np.array(xl)
    axes[1].plot(xs_, 1.5 * (xs_ - e0), color=MUTED, lw=0.9, ls="--", zorder=1, label="得分跟每日对冲相等（线上方得分更高）")
    axes[1].set_xlim(xl)
    yl = axes[0].get_ylim(); yl = (yl[0] - 8, yl[1]); axes[0].set_ylim(yl); axes[1].set_ylim(yl)          # 下面留出"基准"标注的位置
    axes[1].set_xlabel("对冲误差 = 每份合约总盈亏的标准差（bp / 份，越往左越稳）", fontsize=8)
    axes[1].set_title("收益与对冲误差（均值–标准差前沿）")
    h, l = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    h, l = h + [h1[-1]], l + [l1[-1]]
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.10))          # 11-17：加了止损线以后结果页排不下，图例往上挪
    fig.subplots_adjust(bottom=0.22)
    save(fig, "frontier.png")


def fig_gain_parts():
    """同雪球第 13 页：两条规则的多赚拆成五块（偏离盈亏按持仓差什么时候产生拆三块 + 省下的手续费、冲击）；资金成本差不画，正文注明。
    右图：盘中规则的三块按"当天收盘封涨停 / 其余日子"拆开（第 195c 步 extra.csv 的"涨跌停日"行；封跌停、只在盘中碰到的两类很小，并进"其余"另报）。"""
    rows = [("B", "收盘规则\nWW γ1000（只在收盘）"), ("A", "盘中规则\nWW γ1000（每 30 分钟）")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 2.6), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.42))
    for yi, (rr, lab) in enumerate(rows):
        vals = [(PLAB[k], PCOL[k], xp(rr, "按成交时点", PART[k])) for k in ("carried", "open", "intra")] + \
               [("省下的手续费", PCOL["fee"], xp(rr, "成本和合计", "省下的手续费")), ("省下的冲击", PCOL["imp"], xp(rr, "成本和合计", "省下的冲击"))]
        pos, neg = 0.0, 0.0
        for nm, col, v in vals:
            left = pos if v >= 0 else neg
            ax.barh(yi, v, left=left, color=col, height=0.55, label=nm if yi == 1 else None)
            if abs(v) >= 4:
                ax.text(left + v / 2, yi, f"{v:+.1f}", ha="center", va="center", fontsize=7.2, color="white")
            pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
        tot = xp(rr, "成本和合计", "合计（= 多赚）")
        ax.text(pos + 1.5, yi, f"多赚 {tot:+.1f}", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks([0, 1]); ax.set_yticklabels([r[1] for r in rows], fontsize=8)
    ax.axvline(0, color=GREY, lw=0.6)
    ax.set_xlim(-30, 100)
    ax.set_xlabel("相对每日对冲，bp / 份（711 只 1 月起息）", fontsize=8)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=False, handlelength=1.2, columnspacing=1.0)
    ax.set_title("两条规则的多赚拆成五块", fontsize=9)
    cats = [("收盘封涨停", "当天收盘封涨停"), ("OTHER", "其余日子")]
    for xi, (key, lab) in enumerate(cats):
        pos, neg = 0.0, 0.0
        for k in ("carried", "open", "intra"):
            if key == "OTHER":
                v = sum(xp("A", f"涨跌停日｜{PART[k]}", p_) for p_ in ("收盘封跌停", "只在盘中检查点碰到涨跌停", "其余日子"))
            else:
                v = xp("A", f"涨跌停日｜{PART[k]}", key)
            b0 = pos if v >= 0 else neg
            ax2.bar(xi, v, 0.5, bottom=b0, color=PCOL[k], label=PLAB[k] if xi == 0 else None)
            if abs(v) >= 8:
                ax2.text(xi, b0 + v / 2, f"{v:+.0f}", ha="center", va="center", fontsize=7, color="white")
            pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
        tot = pos + neg
        ax2.plot([xi - 0.27, xi + 0.27], [tot, tot], color="black", lw=1.4)
        ax2.text(xi + 0.3, tot, f"{tot:+.1f}", va="center", fontsize=8, fontweight="bold")
    nday = {k: xp("A", "涨跌停日｜偏离盈亏", k, "contract_days") for k in ("收盘封涨停", "收盘封跌停", "只在盘中检查点碰到涨跌停", "其余日子")}
    share = nday["收盘封涨停"] / sum(nday.values())
    ax2.set_xticks([0, 1]); ax2.set_xticklabels([f"当天收盘封涨停\n（{share:.1%} 的合约日）", f"其余日子\n（{1 - share:.1%}）"], fontsize=8)
    ax2.axhline(0, color=GREY, lw=0.6)
    ax2.set_xlim(-0.6, 1.9)
    ax2.set_ylabel("bp / 份", fontsize=8)
    ax2.set_title("盘中规则的偏离盈亏，按日子拆", fontsize=9)
    save(fig, "gain_parts.png")


def fig_batch_parts():
    """同雪球第 14 页：每批两根柱（左 = 盘中规则，右 = 收盘规则），按五块叠起来，黑色短横 = 多赚合计；下两排 = 每批收盘封涨停的合约日占比、实现波动高于起息 vol 的合约占比。"""
    x = X()
    W = pd.read_csv(TABC / "windows_主口径.csv", dtype={"window": str})
    BW = pd.read_csv(G / "batches.csv", dtype={"window": str}).set_index("window").reindex(WINS)
    fig, (ax, a2) = plt.subplots(2, 1, figsize=(7.4, 4.0), sharex=True, gridspec_kw=dict(height_ratios=[2.4, 0.8], hspace=0.16))
    xx = np.arange(len(WINS))
    rows = []
    PARTS = [(PLAB["carried"], PCOL["carried"], ("按成交时点", PART["carried"])), (PLAB["open"], PCOL["open"], ("按成交时点", PART["open"])),
             (PLAB["intra"], PCOL["intra"], ("按成交时点", PART["intra"])), ("省下的手续费", PCOL["fee"], ("成本和合计", "省下的手续费")),
             ("省下的冲击", PCOL["imp"], ("成本和合计", "省下的冲击"))]
    g = lambda rr, wt, pt, w: float(x[(x.rule == rr) & (x.what == wt) & (x.part == pt)][w].iloc[0])
    for k, (rr, rule, dx) in enumerate((("A", A, -0.2), ("B", B, 0.2))):
        for i, w in enumerate(WINS):
            vals = [g(rr, wt, pt, w) for _, _, (wt, pt) in PARTS]
            tot = float(W[(W.rule == rule) & (W.window == w)].gain.iloc[0])
            fin = g(rr, "按成交时点", "资金成本差", w)
            assert abs(tot - sum(vals) - fin) < 0.01, (rr, w, tot, sum(vals), fin)
            rows.append(dict(rule=rr, window=w, **{nm: v for (nm, _, _), v in zip(PARTS, vals)}, fin=fin, total=tot))
            pos, neg = 0.0, 0.0
            for (nm, col, _), v in zip(PARTS, vals):
                b0 = pos if v >= 0 else neg
                ax.bar(xx[i] + dx, v, 0.36, bottom=b0, color=col, label=nm if (k == 0 and i == 0) else None, lw=0)
                pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
            ax.plot([xx[i] + dx - 0.2, xx[i] + dx + 0.2], [tot, tot], color="black", lw=1.4)
            ax.text(xx[i] + dx, (pos + 3) if tot >= 0 else (neg - 3), f"{tot:+.0f}", ha="center", va="bottom" if tot >= 0 else "top", fontsize=6.8, fontweight="bold")
            ax.text(xx[i] + dx, -96, "盘中" if rr == "A" else "收盘", ha="center", va="bottom", fontsize=6.3, color=MUTED)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_ylabel("相对每日对冲（bp / 份）", fontsize=8)
    ax.set_ylim(-100, 175)
    ax.legend(fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=5, handlelength=1.1, columnspacing=0.9)
    v2 = BW.limup_share.values * 100
    a2.bar(xx, v2, 0.45, color=RED, alpha=0.8)
    for x_, v in zip(xx, v2):
        a2.text(x_, v + 0.05, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5)
    a2.set_ylim(0, 2.4); a2.set_ylabel("%", fontsize=8)
    a2.set_title("收盘封涨停的合约日占比", fontsize=7.5, loc="left", fontweight="normal", pad=2)
    a2.set_xticks(xx); a2.set_xticklabels(WL, fontsize=8)
    save(fig, "batch_parts.png")
    pd.DataFrame(rows).to_csv(TAB / "batch_parts.csv", index=False, encoding="utf-8-sig")


NOTES = {"2024": [("2024-09-30", (-120, 10)), ("2024-10-08", (70, 34)), ("2024-01-22", (60, 30))],
         "2023": [("2023-08-28", (-90, -30))]}


def _evtxt(e):
    t = [f"{'高开' if e.gap > 0 else '低开'} {abs(e.gap):.1f}%"] if abs(e.gap) >= 1 else []
    t += [f"开盘到收盘{'涨' if e.o2c > 0 else '跌'} {abs(e.o2c):.1f}%"]
    if e.limup >= 0.05:
        t += [f"{e.limup:.0%} 封涨停"]
    return "，".join(t)


def fig_year(w):
    """同雪球第 15、16 页：上 = 当天还活着的合约的 S/S0（中位数、四分位），右轴 = 当天收盘封涨停的份数占比；下 = 两条规则每份的累计多赚，加盘中规则三块的累计。
    读 p3/final_gain195c/year_{w}.csv、year_events.csv。"""
    RA = pd.read_csv(G / f"year_{w}.csv", parse_dates=["date"]).set_index("date")          # 下图：全部日子（最后一天 = windows 表的数）
    R = RA[RA.alive >= 100]                                              # 上图：到期那几天只剩停过牌的几份，S/S0 不画
    EV = pd.read_csv(G / "year_events.csv", parse_dates=["date"]).drop_duplicates("date").set_index("date")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.6, 4.9), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.15], hspace=0.1))
    a1.fill_between(R.index, R.x25, R.x75, color=NAVY, alpha=0.15, lw=0, label="还活着的合约 S/S0：四分位")
    a1.plot(R.index, R.x50, color=NAVY, lw=1.3, label="中位数")
    a1.axhline(1.0, color=GREY, lw=0.7, ls=":")
    a1.text(R.index[0], 1.005, " 行权价（平值）", fontsize=7, color=GREY, va="bottom")
    a1.set_ylabel("S / S0", fontsize=8)
    b1 = a1.twinx()
    b1.bar(R.index, R.limup * 100, width=1.0, color=RED, alpha=0.55, label="当天收盘封涨停的份数（右轴，%）")
    b1.set_ylim(0, max(30, float(R.limup.max()) * 100 * 1.15)); b1.set_ylabel("%", fontsize=8); b1.spines["right"].set_visible(True)
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = b1.get_legend_handles_labels()
    a1.legend(h1 + h2, l1 + l2, fontsize=6.8, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    a1.set_ylim(float(R.x25.min()) - 0.03, float(R.x75.max()) + 0.03)
    for k_, nm, col in (("cum_c", "其中：前一天收盘留下的持仓差", NAVY), ("cum_o", "其中：开盘那一笔调仓", ORANGE), ("cum_i", "其中：10:00–14:30 各笔调仓", PURPLE)):
        a2.step(RA.index, RA[k_], where="post", color=col, lw=0.8, ls=(0, (4, 1.5)) if k_ == "cum_c" else "-", alpha=0.9, label=nm)
    a2.step(RA.index, RA.cum_gA, where="post", color=BLUE, lw=1.8, label="盘中规则：每份累计多赚")
    a2.step(RA.index, RA.cum_gB, where="post", color=TEAL, lw=1.8, label="收盘规则：每份累计多赚")
    a2.axhline(0, color=GREY, lw=0.6)
    for dday, off in NOTES[w]:
        d_ = pd.Timestamp(dday)
        e = EV.loc[d_]
        y = float(RA.cum_gA.loc[d_])
        a2.annotate(f"{d_:%m-%d} {_evtxt(e)}\n盘中规则当天 {e.gA:+.0f}，收盘规则 {e.gB:+.0f}", xy=(d_, y), xytext=off, textcoords="offset points",
                    fontsize=6.8, ha="center", va="center", color=BLUE, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    a2.set_ylabel("bp / 份，相对每日对冲", fontsize=8)
    h_, l_ = a2.get_legend_handles_labels()
    order_ = [3, 4, 0, 1, 2]
    a2.legend([h_[i] for i in order_], [l_[i] for i in order_], fontsize=6.6, loc="upper left", frameon=False, ncol=2)
    lo_, hi_ = a2.get_ylim(); a2.set_ylim(lo_ - (hi_ - lo_) * 0.25, hi_ + (hi_ - lo_) * 0.45)
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    save(fig, f"year_{w}.png")




def tab_limup_updown():
    """回归页的说明用：711 只 1 月起息，股价涨 / 跌的合约（own > 0 / ≤ 0，同报告的涨跌拆开）各有多少个收盘封涨停的存续日。→ limup_updown.csv"""
    import os
    os.environ.setdefault("S122_MODEL", "lv"); os.environ.setdefault("S122_CAP", "1")
    from src import final_nn179 as NN
    CT = pd.read_csv(P3 / "final_report30c" / "contracts.csv", dtype={"window": str, "code": str})
    c = CT[CT.set == "call172_real"].reset_index(drop=True)
    Bd, meta, _ = NN.load_real("call172_real")
    assert (meta.code.astype(str).str.zfill(6).values == c.code.str.zfill(6).values).all()
    s = (c.grp == "711 1 月起息").values
    lim, end = Bd["lim"].numpy()[s], c.end_day.values[s]
    t = np.arange(lim.shape[1])[None, :]
    nup = ((lim > 0) & (t >= 1) & (t <= end[:, None])).sum(1)
    up = c.own.values[s] > 0
    pd.DataFrame([dict(n_up=int(up.sum()), n_dn=int((~up).sum()), days_up=float(nup[up].mean()), days_dn=float(nup[~up].mean()),
                       share_in_up=float(nup[up].sum() / nup.sum()))]).to_csv(TAB / "limup_updown.csv", index=False, encoding="utf-8-sig")


def fig_cap():
    """第 186 步（11-13）的按市值分组，只画两条重点规则（用户 11-16："补一下那个大盘小盘的"）。2021 年以后起息的全部 43,899 份合约（四组合起来），
    每个起息月内按起息前 20 日平均流通市值三等分。左：两条规则各档的得分差（两向自助法 95% 区间）；右：盘中规则按存续期有没有碰到涨跌停拆开。
    读 p3/final_split186/split_call_two_way_b12.csv、limsplit_call.csv。"""
    D = P3 / "final_split186"
    S = pd.read_csv(D / "split_call_two_way_b12.csv")
    L = pd.read_csv(D / "limsplit_call.csv")
    GR = ["小", "中", "大"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(9.6, 2.9), gridspec_kw=dict(wspace=0.3))
    xx = np.arange(3)
    for k, (rule, col, lab) in enumerate(((A, PURPLE, "盘中规则（每 30 分钟）"), (B, TEAL, "收盘规则（只在收盘）"))):
        h = S[(S.dim == "市值") & (S.method == rule)].set_index("group").loc[GR]
        dx = -0.18 if k == 0 else 0.18
        ax.bar(xx + dx, h.d_score, 0.34, color=col, label=lab)
        ax.errorbar(xx + dx, h.d_score, yerr=[h.d_score - h.d_score_lo, h.d_score_hi - h.d_score], fmt="none", ecolor="black", lw=0.8, capsize=2)
        for x_, v, hi_ in zip(xx + dx, h.d_score, h.d_score_hi):
            ax.text(x_, hi_ + 12, f"{v:+.0f}", ha="center", va="bottom", fontsize=7)          # 标在区间上端，免得压住竖线
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xticks(xx); ax.set_xticklabels(["小市值", "中市值", "大市值"], fontsize=8)
    ax.set_ylabel("得分差（bp / 份）", fontsize=8)
    ax.set_title("各档得分差（竖线 = 两向自助法 95% 区间）", fontsize=9)
    ax.set_ylim(-60, 960)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    h = L[(L.dim == "市值") & (L.method == A)]
    for k, (lim, col) in enumerate((("存续期有涨跌停", RED), ("没有涨跌停", GREY))):
        g = h[h.lim == lim].set_index("group").loc[GR]
        dx = -0.18 if k == 0 else 0.18
        ax2.bar(xx + dx, g.d_score, 0.34, color=col, label={"存续期有涨跌停": "存续期碰到过收盘涨跌停", "没有涨跌停": "没碰到"}[lim])
        for x_, v, n_ in zip(xx + dx, g.d_score, g.n):
            ax2.text(x_, v + (8 if v >= 0 else -8), f"{v:+.0f}\n{n_:,} 份", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.5)
    ax2.axhline(0, color=GREY, lw=0.6)
    ax2.set_ylim(-110, 640)
    ax2.set_xticks(xx); ax2.set_xticklabels(["小市值", "中市值", "大市值"], fontsize=8)
    ax2.set_ylabel("得分差（bp / 份）", fontsize=8)
    ax2.set_title("盘中规则：按存续期有没有碰到涨跌停拆开", fontsize=9)
    ax2.legend(fontsize=7, loc="upper right", frameon=False)
    save(fig, "cap.png")


N196 = P3 / "final_callnn196"
FAMC = {"c11": ("模拟训", PURPLE), "c5": ("真实训·去漂移", RED)}


def fig_nets_grid():
    """第 196 步：人造网格（vol 35%，剩余 12 / 6 / 1 个月）上每个种子学出来的带，画绝对位置（11-17 用户："call的不要画差，你画绝对的delta图对比"；原来画"带 − δ"）：
    δ、WW γ1000 带、每个种子的下沿 / 上沿，按股数 %。读 p3/final_callnn196/grid.csv（lo、hi 存的是减 δ 以后的，这里加回 delta）。"""
    G_ = pd.read_csv(N196 / "grid.csv")
    G_["lo_abs"], G_["hi_abs"] = G_.delta + G_.lo, G_.delta + G_.hi
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.2), sharex=True, gridspec_kw=dict(hspace=0.3, wspace=0.12))
    for i, fam in enumerate(("c11", "c5")):
        nm, col = FAMC[fam]
        for j, (tau, lab) in enumerate(((1.0, "剩余 12 个月"), (0.5, "剩余 6 个月"), (1 / 12, "剩余 1 个月"))):
            ax = axes[i, j]
            h = G_[(G_.fam == fam) & (np.isclose(G_.tau, tau))]
            w = h[h.tag == h.tag.iloc[0]]
            ax.fill_between(w.x, w.delta - w.ww, w.delta + w.ww, color=ORANGE, alpha=0.45, lw=0, label="WW 带 γ1000")
            for k, (t, g) in enumerate(h.groupby("tag")):
                ax.plot(g.x, g.lo_abs, color=col, lw=0.8, alpha=0.75, label="每个种子的下沿、上沿" if k == 0 else None)
                ax.plot(g.x, g.hi_abs, color=col, lw=0.8, alpha=0.75)
            ax.plot(w.x, w.delta, color=NAVY, lw=1.0, ls="--", label="目标持股 δ（BS delta）")
            ax.axvline(1.0, color=GREY, lw=0.6, ls=":")
            ax.set_title(f"「{nm}」{lab}", fontsize=8.5)
            if i == 1:
                ax.set_xlabel("S / K")
            if j == 0:
                ax.set_ylabel("持股数量（%）", fontsize=8)
        hf = G_[G_.fam == fam]
        lo_ = min(hf.lo_abs.min(), -3); hi_ = max(hf.hi_abs.max(), 103)
        pad = (hi_ - lo_) * 0.03
        for j in range(3):
            axes[i, j].set_ylim(lo_ - pad, hi_ + pad)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend([h_[l_.index("WW 带 γ1000")], h_[l_.index("目标持股 δ（BS delta）")], h_[l_.index("每个种子的下沿、上沿")], h2[l2.index("每个种子的下沿、上沿")]],
               ["WW 带 γ1000", "目标持股 δ（BS delta）", "「模拟训」每个种子的下沿、上沿", "「真实训·去漂移」每个种子的下沿、上沿"], loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    save(fig, "nets_grid.png")


def fig_nets_path():
    """第 196 步：示例合约（同第 6 页）上两族集成的带和收盘时的持仓，绝对位置（按股数 %）。读 p3/final_callnn196/nets_path_days.csv。"""
    D = pd.read_csv(N196 / "nets_path_days.csv", parse_dates=["date"])
    z = np.load(G / "example.npz")
    half = z["half"] * 100
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 6.4), sharex=True, gridspec_kw=dict(hspace=0.36))
    for ax, fam in zip(axes, ("c11", "c5")):
        nm, col = FAMC[fam]
        ax.fill_between(D.date, D.delta - half, D.delta + half, color=ORANGE, alpha=0.35, lw=0, label="WW 带 γ1000")
        ax.fill_between(D.date, D[f"lo|{fam}"], D[f"hi|{fam}"], color=col, alpha=0.15, lw=0, label=f"「{nm}」5 个种子的下沿、上沿各取平均")          # 11-18：原来写"集成在收盘状态上的带"，不准确（集成不动的范围是 5 个种子带的交集，第 174 步）
        ax.plot(D.date, D.delta, color=NAVY, lw=1.2, label="目标持股 δ")
        ax.plot(D.date, D[f"q|{fam}"], color=col, lw=1.0, ls="--", label=f"「{nm}」收盘时的持仓（{'每 30 分钟可以调' if fam == 'c11' else '只在收盘调'}）")
        ax.set_ylabel("持股数量（%）", fontsize=8)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.1, fontsize=7.5, ncol=2)
    save(fig, "nets_path.png")


TYP = P3 / "final_callnn_typ"


def fig_nets_typ():
    """11-18 用户："你给我现在展现的这个，貌似是那种没见过的……那你是不是展现一些……比较正常一点的……中位数的这种……给出的这个条带"：
    按两族网络带的平均半宽都最接近中位数挑的一份（src/final_callnn_typ.py，挑法事先登记）。上排 S/K；下面两排每族一排，左 = 整段，右 = 中间 40 个交易日放大；
    都画持股本身（按股数 %）。读 p3/final_callnn_typ/typ_path_days.csv、typ_pick.json。"""
    import json
    D = pd.read_csv(TYP / "typ_path_days.csv", parse_dates=["date"]).iloc[:-1]     # 最后一天是到期平仓（持仓、δ 都回到 0），不画
    info = json.load(open(TYP / "typ_pick.json"))
    e = len(D)
    z0, z1 = e // 2 - 20, e // 2 + 19                                        # 中间 40 个交易日（第 z0 到 z1 个交易日，含两头）
    Z = D.iloc[z0: z1 + 1]
    fig = plt.figure(figsize=(9.6, 6.2))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.6, 1.25, 1.25], width_ratios=[2.0, 1.0], hspace=0.5, wspace=0.16)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(D.date, D.S_K, color=NAVY, lw=1.1)
    ax.axhline(1.0, color=GREY, lw=0.6, ls=":")
    ax.axvspan(Z.date.iloc[0], Z.date.iloc[-1], color=GREY, alpha=0.18, lw=0)
    ax.text(Z.date.iloc[len(Z) // 2], ax.get_ylim()[0], "右边放大的 40 天", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    ax.set_ylabel("S / K", fontsize=8)
    ax.tick_params(labelsize=7)
    info_ = pd.read_csv(ROOT / "data" / "stock_info.csv", dtype={"code": str}).set_index("code")
    nm0 = info_.loc[info["code"], "name"] if info["code"] in info_.index else info["code"]
    ax.set_title(f"{nm0}（{info['code']}）{info['window']} 年那批的一份（{info['start']} 起息，到 {info['stop']}）", fontsize=9)
    for r, fam in enumerate(("c11", "c5")):
        nm, col = FAMC[fam]
        for c_, X_ in enumerate((D, Z)):
            ax = fig.add_subplot(gs[r + 1, c_])
            ax.fill_between(X_.date, X_.delta - X_.ww_half, X_.delta + X_.ww_half, color=ORANGE, alpha=0.4, lw=0, label="WW 带 γ1000")
            ax.fill_between(X_.date, X_[f"lo|{fam}"], X_[f"hi|{fam}"], color=col, alpha=0.16, lw=0, label="5 个种子的下沿、上沿各取平均")
            for k in range(5):
                ax.plot(X_.date, X_[f"lo|{fam}|s{k}"], color=col, lw=0.5, alpha=0.55, label="每个种子的下沿、上沿" if k == 0 else None)
                ax.plot(X_.date, X_[f"hi|{fam}|s{k}"], color=col, lw=0.5, alpha=0.55)
            ax.plot(X_.date, X_.delta, color=NAVY, lw=1.2, label="目标持股 δ")
            ax.plot(X_.date, X_[f"q|{fam}"], color=col, lw=1.1, ls="--", label="网络收盘时的持仓")
            if c_ == 0:
                ax.set_ylabel("持股数量（%）", fontsize=8)
                ax.set_title(f"「{nm}」（{'每 30 分钟可以调' if fam == 'c11' else '只在收盘调'}）：整段", fontsize=8.5, loc="left")
                if r == 0:
                    h_, l_ = ax.get_legend_handles_labels()
            else:
                ax.set_title(f"「{nm}」：中间 40 个交易日放大", fontsize=8.5, loc="left")
                ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            ax.tick_params(labelsize=7)
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=5, fontsize=7.5, frameon=False)     # 两族同样的画法，颜色不同（紫 =「模拟训」，红 =「真实训」）
    save(fig, "nets_typ.png")


INT = P3 / "final_callnn_int"
WHY = P3 / "final_callnn_why"


def fig_nets_int():
    """第 213 步（11-18 用户："在这个模拟的行情下，为什么它会多拿呢？""重训一个证实"）：
    上排 = 人造网格（vol 35%，平值附近放大）上 _c11 种子 0（原口径训、挑出的第 500 轮）和 _c11i 种子 0（记上期权费利息训、挑出的第 200 轮）的下沿、上沿，持股本身（按股数 %）；
    下排左 = 每日 delta｜收盘在模拟验证集上按整段涨跌 R 分五组的平均盈亏，原口径 vs 补上利息；下排中、右 = 均值–标准差图（原口径、补上利息各一张），只画每日 delta 和这两个网络。
    读 p3/final_callnn_int/grid_curves.csv、eval_sim.csv，p3/final_callnn_why/why_parts.csv、why_credit.csv、why_info.json。"""
    import json
    Gc = pd.read_csv(INT / "grid_curves.csv")
    ES = pd.read_csv(INT / "eval_sim.csv")
    WP = pd.read_csv(WHY / "why_parts.csv").set_index("part")
    WC = pd.read_csv(WHY / "why_credit.csv")
    Rq = json.load(open(WHY / "why_info.json"))["R_quintile_mean"]
    NETS = {"ntb_cao_s0_c11": ("原口径训（种子 0）", PURPLE), "ntb_cao_s0_c11i": ("记上期权费利息训（种子 0）", TEAL)}
    fig = plt.figure(figsize=(9.6, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.5, wspace=0.28)
    for j, (tau, lab) in enumerate(((1.0, "剩余 12 个月"), (0.5, "剩余 6 个月"), (1 / 12, "剩余 1 个月"))):
        ax = fig.add_subplot(gs[0, j])
        h = Gc[np.isclose(Gc.tau, tau) & (Gc.x >= 0.9 - 1e-9) & (Gc.x <= 1.1 + 1e-9)]
        w = h[h.tag == "ntb_cao_s0_c11"]
        ax.fill_between(w.x, w.delta - w.ww, w.delta + w.ww, color=ORANGE, alpha=0.4, lw=0, label="WW 带 γ1000")
        for tg, (nm, col) in NETS.items():
            g = h[h.tag == tg]
            ax.fill_between(g.x, g.lo, g.hi, color=col, alpha=0.13, lw=0)
            ax.plot(g.x, g.lo, color=col, lw=1.0, label=f"{nm}：下沿、上沿")
            ax.plot(g.x, g.hi, color=col, lw=1.0)
        ax.plot(w.x, w.delta, color=NAVY, lw=1.0, ls="--", label="目标持股 δ（BS delta）")
        ax.axvline(1.0, color=GREY, lw=0.6, ls=":")
        ax.set_title(f"人造网格（vol 35%）{lab}", fontsize=8.5)
        ax.set_xlabel("S / K", fontsize=8)
        if j == 0:
            ax.set_ylabel("持股数量（%）", fontsize=8)
            h_, l_ = ax.get_legend_handles_labels()
        ax.tick_params(labelsize=7)
    # 下排左：按 R 分五组的平均盈亏
    ax = fig.add_subplot(gs[1, 0])
    q = [f"q{k + 1}" for k in range(5)]
    tot = WP.loc["总盈亏", q].values.astype(float)
    cred = tot - WP.loc["① 没记的期权费利息（−）", q].values.astype(float)
    xx = np.arange(5)
    ax.bar(xx - 0.19, tot, 0.36, color=GREY, label="原口径")
    ax.bar(xx + 0.19, cred, 0.36, color=NAVY, label="补上期权费利息")
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xticks(xx); ax.set_xticklabels([f"{v * 100:+.0f}%" for v in Rq], fontsize=7)
    ax.set_xlabel("整段涨跌 R 分五组（组内平均）", fontsize=8)
    ax.set_ylabel("平均盈亏（bp）", fontsize=8)
    ax.set_title("每日 delta｜收盘：按整段涨跌 R 分五组", fontsize=8.5)
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    ax.tick_params(labelsize=7)
    # 下排中、右：均值–标准差图
    for c_, (book, ecol, lab) in enumerate((("原口径", "orig", "原口径"), ("补上利息", "int", "补上期权费利息"))):
        ax = fig.add_subplot(gs[1, c_ + 1])
        b = WC[(WC.rule == "每日 delta｜收盘") & (WC.book == book)].iloc[0]
        pts = [(b["sd"], b["mean"])]
        ax.scatter([b["sd"]], [b["mean"]], s=36, marker="s", color=NAVY, zorder=3, label="每日 delta｜收盘（基准）")
        for tg, (nm, col) in NETS.items():
            for ver, mk in (("收盘", "o"), ("每 30 分钟", "^")):
                r_ = ES[(ES.tag == tg) & (ES.ver == ver)].iloc[0]
                pts.append((r_[f"sd_{ecol}"], r_[f"mean_{ecol}"]))
                ax.scatter([r_[f"sd_{ecol}"]], [r_[f"mean_{ecol}"]], s=34, marker=mk, color=col, edgecolor="white", lw=0.6, zorder=3,
                           label=f"{'原口径训' if tg.endswith('c11') else '记上利息训'}｜{ver}")
        sx = np.array([p_[0] for p_ in pts]); sy = np.array([p_[1] for p_ in pts])
        xs = np.linspace(sx.min() - 6, sx.max() + 6, 50)
        ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(sy.min() - 15, sy.max() + 15)
        y0_, y1_ = ax.get_ylim()
        for d_ in (0, 25, 50):
            ax.plot(xs, b["score"] + d_ + 1.5 * xs, color=GREY, lw=0.6, ls=":" if d_ else "-")
            xt = (y1_ - b["score"] - d_) / 1.5                              # 等得分线碰到上边框的地方，标在那里
            if d_ and xs[0] < xt < xs[-1]:                                   # 实线（得分同基准）不标字，页面注释里说
                ax.text(xt - 0.6, y1_ - 0.8, f"+{d_}", fontsize=6.5, color=MUTED, ha="right", va="top")
        ax.set_ylim(y0_, y1_)
        ax.set_xlabel("标准差（bp）", fontsize=8)
        ax.set_ylabel("均值（bp）", fontsize=8)
        ax.set_title(f"模拟验证集，{lab}", fontsize=8.5)
        ax.tick_params(labelsize=7)
        if c_ == 1:
            hh, ll = ax.get_legend_handles_labels()
    fig.legend(h_ + hh, l_ + ll, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, fontsize=7.2, frameon=False)
    save(fig, "nets_int.png")


HV = P3 / "final_callnn210"


def fig_nets_hv():
    """第 210 步（11-18 用户："让它也能学习那些就是没见过行情的"）：「模拟训」加 20% 高波动模拟路径重训（_c12）跟原来的 _c11 比。
    上排 = 人造网格（vol 35%，S/K 0.7～1.4）上两族 5 个种子的下沿、上沿（持股本身，按股数 %）；下排左 = 种子之间带中点的标准差、中 = 带的半宽（5 个种子平均），
    分 5 类状态；下排右 = 711 只 1 月起息的均值–标准差图（平均多赚 vs 对冲误差，同结果页）。读 p3/final_callnn196/grid.csv、p3/final_callnn210/grid.csv、seeds.csv、eval_table.csv。"""
    G11 = pd.read_csv(N196 / "grid.csv"); G11 = G11[G11.fam == "c11"]
    G12 = pd.read_csv(HV / "grid.csv")
    SD = pd.read_csv(HV / "seeds.csv")
    T = pd.read_csv(HV / "eval_table.csv").set_index("rule")
    FR = pd.read_csv(N196 / "nets_frontier.csv").set_index("rule")
    FAMS = (("c11", G11, "原来的「模拟训」（_c11）", PURPLE), ("c12", G12, "加高波动路径重训（_c12）", TEAL))
    fig = plt.figure(figsize=(9.6, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.0], hspace=0.55, wspace=0.28)
    for j, (tau, lab) in enumerate(((1.0, "剩余 12 个月"), (0.5, "剩余 6 个月"), (1 / 12, "剩余 1 个月"))):
        ax = fig.add_subplot(gs[0, j])
        for fam, g0, nm, col in FAMS:
            h = g0[np.isclose(g0.tau, tau) & (g0.x >= 0.9 - 1e-9) & (g0.x <= 1.1 + 1e-9)]
            if fam == "c11":
                w = h[h.tag == "ntb_cao_s0_c11"]
                ax.fill_between(w.x, w.delta - w.ww, w.delta + w.ww, color=ORANGE, alpha=0.35, lw=0, label="WW 带 γ1000", zorder=1)
            mn = h.groupby("x")[["lo", "hi", "delta"]].mean().reset_index()
            ax.fill_between(mn.x, mn.delta + mn.lo, mn.delta + mn.hi, color=col, alpha=0.12, lw=0, zorder=2)
            for k, (tg, g) in enumerate(h.groupby("tag")):
                ax.plot(g.x, g.delta + g.lo, color=col, lw=0.6, alpha=0.85, zorder=3, label=f"{nm}：5 个种子各自的下沿、上沿" if k == 0 else None)
                ax.plot(g.x, g.delta + g.hi, color=col, lw=0.6, alpha=0.85, zorder=3)
        ax.plot(w.x, w.delta, color=NAVY, lw=1.0, ls="--", label="目标持股 δ（BS delta）", zorder=4)
        ax.axvline(1.0, color=GREY, lw=0.6, ls=":")
        ax.set_title(f"人造网格（vol 35%）{lab}", fontsize=8.5)
        ax.set_xlabel("S / K", fontsize=8)
        if j == 0:
            ax.set_ylabel("持股数量（%）", fontsize=8)
            h_, l_ = ax.get_legend_handles_labels()
        ax.tick_params(labelsize=7)
    SETS = [("示例合约 002491：S/K < 1.5", "示例合约\nS/K < 1.5"), ("示例合约 002491：1.5～3", "示例合约\n1.5～3"), ("示例合约 002491：≥ 3（登记的）", "示例合约\n≥ 3"),
            ("711 只 1 月起息：原训练集没见过的收盘状态（没登记）", "711 只\n原训练集\n没见过的"), ("711 只 1 月起息：见过的收盘状态，抽 2 万个（没登记）", "711 只\n原训练集\n见过的")]
    xx = np.arange(len(SETS))
    for c_, (col_, ttl, yl) in enumerate((("mid_sd_med", "种子之间带中点的标准差", "个百分点（中位数）"), ("half_ens_med", "带的半宽（5 个种子平均）", "个百分点（中位数）"))):
        ax = fig.add_subplot(gs[1, c_])
        for k, (fam, _, nm, col) in enumerate(FAMS):
            v = [float(SD[(SD.set == s) & (SD.fam == f"_{fam}")][col_].iloc[0]) for s, _ in SETS]
            ax.bar(xx + (k - 0.5) * 0.38, v, 0.36, color=col, label=nm if c_ == 0 else None)
        ax.set_xticks(xx); ax.set_xticklabels([t for _, t in SETS], fontsize=6.3)
        ax.set_ylabel(yl, fontsize=7.5)
        ax.set_title(ttl, fontsize=8.5)
        ax.tick_params(axis="y", labelsize=7)
    ax = fig.add_subplot(gs[1, 2])
    b = FR.loc["每日 delta（基准）｜收盘"]
    ax.scatter([b.err], [0.0], s=40, marker="s", color=NAVY, zorder=4, label="每日 delta｜收盘（基准）")
    PTS = (("_c11 集成", PURPLE, "o", "原来的集成"), ("_c11 集成 + 保险", PURPLE, "D", "原来的 + 第 209 步保险"), ("_c12 集成", TEAL, "o", "重训的集成"), ("_c12 集成 + 保险", TEAL, "D", "重训的 + 保险"))
    for ver, filled in (("收盘", False), ("每 30 分钟", True)):
        for k_, col, mk, nm in PTS:
            r_ = T.loc[f"{k_}｜{ver}"]
            ax.scatter([r_.err], [r_.gain], s=30, marker=mk, facecolor=col if filled else "white", edgecolor=col, lw=1.0, zorder=3, label=nm if not filled else None)
        for fam, col in (("c11", PURPLE), ("c12", TEAL)):
            m_ = T[(T.kind == "成员") & (T.fam == f"_{fam}") & (T.ver == ver)]
            ax.scatter(m_.err, m_.gain, s=7, color=col, alpha=0.5, zorder=2)
    ax.set_xlim(705, 900); ax.set_ylim(-20, 72)
    xs_ = np.array([705.0, 900.0])
    ax.plot(xs_, 1.5 * (xs_ - b.err), color=MUTED, lw=0.8, ls="--", zorder=1)
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel("对冲误差（标准差，bp / 份）", fontsize=8)
    ax.set_ylabel("平均多赚（bp / 份）", fontsize=8)
    ax.set_title("711 只 1 月起息：均值–标准差", fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.text(0.03, 0.04, "空心 = 只在收盘，实心 = 每 30 分钟\n小点 = 各个种子；虚线 = 得分同基准", transform=ax.transAxes, fontsize=6.3, color=MUTED, va="bottom")
    hh, ll = ax.get_legend_handles_labels()
    fig.legend(h_ + hh, l_ + ll, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=7.0, frameon=False)
    save(fig, "nets_hv.png")


if __name__ == "__main__":
    fig_band_static(); print(fig_band_path()); fig_frontier(); fig_gain_parts(); fig_batch_parts(); tab_limup_updown(); fig_cap()
    for w in pd.read_csv(G / "years_picked.csv", index_col=0).iloc[:, 0]:
        fig_year(str(w))
    if (N196 / "grid.csv").exists() and (N196 / "nets_path_days.csv").exists():
        fig_nets_grid(); fig_nets_path()
    if (TYP / "typ_path_days.csv").exists():
        fig_nets_typ()
    if (INT / "grid_curves.csv").exists():
        fig_nets_int()
    if (HV / "eval_table.csv").exists() and (HV / "seeds.csv").exists():
        fig_nets_hv()
    print("figs ->", FIG)
