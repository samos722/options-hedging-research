"""第 202 步：雪球、call 两份每 30 分钟主报告里加的"止损线"页的图和表（用户 11-17："放进那个原来那 PDF 里对比一下吧"）。
放三种止损线：第 199 步带教的止损线（累计亏损）、第 200 步带教的回撤版、第 202 步推荐规则 + 止损线（我设计的），跟每日对冲（基准）和两条推荐规则并列。
组别同报告结果页：711 只 1 月起息；判定（四组）读各步的 judge_*.csv。逐份损益跟报告的 p3/final_report30(c)/pnl.npz 对齐（同一批合约、同一顺序，下面断言）。
    python -m report.stop202_figs      → outputs/report_stop202/stop_frontier_{sb,call}.png、page_{sb,call}.csv
11-17 用户改了要求（"把这个规则放在那表里头，跟其他的那些规则一起对比"）：单独那一页不放进 PDF 了，这里的图和表只留作第 202 步的记录；带教的止损线进结果表见 src/final_stop_tab.py。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
OUT = ROOT / "outputs" / "report_stop202"
OUT.mkdir(parents=True, exist_ok=True)
for fp in ("/tmp/fonts/NotoSansSC-Regular.otf", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams.update({"axes.unicode_minus": False, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False, "figure.dpi": 100})
NAVY, ORANGE, TEAL, GREY, RED, GREEN, PURPLE, BLUE, MUTED = "#1b2a3a", "#e07a3f", "#2a9d8f", "#9aa5b1", "#b3261e", "#3d7a3d", "#7b5ea7", "#2f6db5", "#52514e"
DAILY = "每日 delta（基准）｜收盘"
BASE = "每日 delta｜收盘"                       # 第 199、200、202 步 npz 里的键
D30 = "每 30 分钟调到 delta｜盘中"
MAIN = "711 1 月起息"
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
LS = (2, 5, 10, 20, 50, 100, 200, 500)
VERS = ("收盘", "每 30 分钟")
CFG = {"sb": dict(rep="final_report30", fig=ROOT / "outputs" / "report_stop202", A="WW γ100｜每 30 分钟", B="WW γ1000｜收盘", gam={"收盘": 1000, "每 30 分钟": 100}, names={"收盘": "收盘推荐", "每 30 分钟": "盘中推荐"}, fam202="推荐规则 + 止损线"),
       "call": dict(rep="final_report30c", fig=ROOT / "outputs" / "report_stop202", A="WW γ1000｜每 30 分钟", B="WW γ1000｜收盘", gam={"收盘": 1000, "每 30 分钟": 1000}, names={"收盘": "收盘规则", "每 30 分钟": "盘中规则"}, fam202="两条规则 + 止损线")}
FAM = {"199": ("final_stop199", "止损线 {L}bp｜{v}", "带教的止损线（累计亏损）"),
       "200": ("final_stop200", "回撤止损 {L}bp｜{v}", "带教的止损线（从最高点回撤）"),
       "202": ("final_stop202", "推荐 + 止损线 {L}bp｜{v}", "推荐规则 + 止损线")}
FCOL = {"199": GREY, "200": PURPLE, "202": ORANGE}


def _cv(x):
    q = np.quantile(x, 0.05)
    return x[x <= q].mean()                     # 同 src/final_report30.stats 的最差 5%


def load(prod):
    c = CFG[prod]
    CT = pd.read_csv(P3 / c["rep"] / "contracts.csv", dtype={"window": str, "code": str})
    PX = np.load(P3 / c["rep"] / "pnl.npz")
    Z = {k: np.load(P3 / FAM[k][0] / f"pnl_{prod}_late.npz") for k in FAM}
    T = {k: pd.read_csv(P3 / FAM[k][0] / f"table_{prod}.csv") for k in FAM}
    J = {k: pd.read_csv(P3 / FAM[k][0] / f"judge_{prod}.csv").set_index("rule") for k in FAM}
    b = PX[DAILY].astype(np.float64)
    chk = []
    for k, z in Z.items():                                                     # 同一批合约、同一顺序
        assert (z["_grp"].astype(str) == CT.grp.astype(str).values).all(), (prod, k)
        chk.append(dict(prod=prod, check=f"第 {k} 步的每日 delta vs 报告 pnl.npz（逐份最大差，bp）", value=float(np.abs(z[BASE].astype(np.float64) - b).max())))
    for v, key in (("收盘", c["B"]), ("每 30 分钟", c["A"])):
        r = f"推荐 WW γ{c['gam'][v]}｜{v}"
        chk.append(dict(prod=prod, check=f"第 202 步的{r} vs 报告 {key}（逐份最大差，bp）", value=float(np.abs(Z["202"][r].astype(np.float64) - PX[key].astype(np.float64)).max())))
    for x in chk:
        assert x["value"] < 0.01, x
    return CT, PX, Z, T, J, chk


def stats(x, b, m, batch):
    d = x - b
    bt = pd.Series(d[m]).groupby(batch[m]).mean()
    return dict(mean=x[m].mean(), sd=x[m].std(), d_mean=d[m].mean(), d_sd=x[m].std() - b[m].std(), d_cvar5=_cv(x[m]) - _cv(b[m]),
                d_score=(x[m].mean() - 1.5 * x[m].std()) - (b[m].mean() - 1.5 * b[m].std()), pos=int((bt > 0).sum()), nb=len(bt))


def page(prod):
    c = CFG[prod]
    CT, PX, Z, T, J, chk = load(prod)
    m = (CT.grp == MAIN).values
    batch = CT.batch.astype(str).values
    b = PX[DAILY].astype(np.float64)
    rows, pts = [], []

    def add(label, fam, x, trow, judge=None, L=None, ver=None, kind="row"):
        s = stats(x, b, m, batch)
        rec = dict(label=label, fam=fam, L=L, ver=ver, kind=kind, **s, fee=trow.fee, imp=trow.imp, trade_days=trow.trade_days,
                   stops=(trow.stop_open + trow.stop_in + trow.stop_close) if "stop_open" in trow else np.nan,
                   stop_open=trow.get("stop_open", np.nan), crit1=None if judge is None else bool(judge.crit1), crit2=None if judge is None else bool(judge.crit2))
        return rec

    t202 = T["202"][T["202"].group == MAIN].set_index("rule")
    J202 = J["202"]
    rows.append(add("每日对冲（基准）", "基准", b, t202.loc[BASE]))
    for v, key in (("收盘", c["B"]), ("每 30 分钟", c["A"])):
        r = f"推荐 WW γ{c['gam'][v]}｜{v}"
        rows.append(add(f"推荐 WW γ{c['gam'][v]}｜{v}", "推荐", Z["202"][r].astype(np.float64), t202.loc[r], J202.loc[r], ver=v))
    for k, (d_, pat, nm) in FAM.items():
        t = T[k][T[k].group == MAIN].set_index("rule")
        sel = set(J[k][J[k].selected].index)
        for v in VERS:
            for L in LS:
                r = pat.format(L=L, v=v)
                x = Z[k][r].astype(np.float64)
                is_sel = r in sel
                keep = is_sel or (L == 500 and k != "202")
                pts.append(add(r, k, x, t.loc[r], J[k].loc[r] if r in J[k].index else None, L=L, ver=v, kind="sel" if is_sel else "pt"))
                if keep:
                    rows.append(dict(pts[-1], kind="sel" if is_sel else "500"))
    R = pd.DataFrame(rows)
    P = pd.DataFrame(pts)
    R.to_csv(OUT / f"page_{prod}.csv", index=False, encoding="utf-8-sig")
    P.to_csv(OUT / f"points_{prod}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(chk).to_csv(OUT / f"check_{prod}.csv", index=False, encoding="utf-8-sig")
    # 报告结果页上的同一行（检查 4）：每日对冲的标准差、两条推荐的多赚和得分差
    FRr = pd.read_csv((ROOT / "outputs" / ("report_sb30" if prod == "sb" else "report_call30") / "tables" / "frontier_主口径.csv")).drop_duplicates("rule").set_index("rule")
    c4 = [dict(prod=prod, check="检查 4：每日对冲标准差 本页 / 报告", value=f"{R.iloc[0].sd:.4f} / {FRr.loc[DAILY].err:.4f}")]
    for v, key in (("收盘", c["B"]), ("每 30 分钟", c["A"])):
        r_ = R[(R.fam == "推荐") & (R.ver == v)].iloc[0]
        c4.append(dict(prod=prod, check=f"检查 4：{key} 多赚 / 得分差 本页 vs 报告", value=f"{r_.d_mean:.4f} / {r_.d_score:.4f} vs {FRr.loc[key].gain:.4f} / {FRr.loc[key].score_d:.4f}"))
        assert abs(r_.d_mean - FRr.loc[key].gain) < 0.01 and abs(r_.d_score - FRr.loc[key].score_d) < 0.01, (key, r_.d_mean, FRr.loc[key].gain)
    assert abs(R.iloc[0].sd - FRr.loc[DAILY].err) < 0.01
    pd.DataFrame(c4).to_csv(OUT / f"check4_{prod}.csv", index=False, encoding="utf-8-sig")
    return R, P


def fig(prod, R, P):
    c = CFG[prod]
    fig_ = plt.figure(figsize=(11.0, 4.6))
    gs = fig_.add_gridspec(2, 2, width_ratios=[1.35, 1.0], wspace=0.28, hspace=0.55)
    ax = fig_.add_subplot(gs[:, 0])
    zs = {"收盘": fig_.add_subplot(gs[0, 1]), "每 30 分钟": fig_.add_subplot(gs[1, 1])}
    rec = R[R.fam == "推荐"]
    vt = {"收盘": "只在收盘查", "每 30 分钟": "每 30 分钟查"}
    # 左图：全部止损线
    for k in FAM:
        for v in VERS:
            p = P[(P.fam == k) & (P.ver == v)].sort_values("L")
            xs, ys = list(p.d_sd), list(p.d_mean)
            if k == "202":                                                      # L = ∞ 就是推荐规则本身，线接到推荐规则上
                r0 = rec[rec.ver == v].iloc[0]
                xs, ys = xs + [r0.d_sd], ys + [r0.d_mean]
            ax.plot(xs, ys, color=FCOL[k], lw=1.3 if k == "202" else 1.0, ls="-" if v == "每 30 分钟" else "--", marker="o", ms=3 if k == "202" else 2.4,
                    zorder=3 if k == "202" else 2, label=f"{c['fam202'] if k == '202' else FAM[k][2]}，{vt[v]}")
            s_ = p[p.kind == "sel"]
            ax.scatter(s_.d_sd, s_.d_mean, s=90, facecolor="none", edgecolor=FCOL[k], lw=1.2, zorder=5)
    ax.scatter([0], [0], s=120, marker="*", color=NAVY, zorder=6, label="每日对冲（基准）")
    for _, r0 in rec.iterrows():
        ax.scatter([r0.d_sd], [r0.d_mean], s=70, marker="D", color=TEAL if r0.ver == "每 30 分钟" else "white", edgecolor=TEAL, lw=1.3, zorder=6,
                   label=f"{c['names'][r0.ver]}（{'每 30 分钟' if r0.ver == '每 30 分钟' else '只在收盘'}）")
    ax.axhline(0, color=GREY, lw=0.6, zorder=1)
    ax.axvline(0, color=GREY, lw=0.6, zorder=1)
    xl = np.array(ax.get_xlim())
    ax.plot(xl, 1.5 * xl, color=MUTED, lw=0.7, ls=":", zorder=1, label="得分跟每日对冲相同（线左上方更好）")
    ax.set_xlim(*xl)
    ax.set_xlabel("标准差比每日对冲多（bp / 份）", fontsize=8)
    ax.set_ylabel("平均比每日对冲多赚（bp / 份）", fontsize=8)
    ax.set_title("三种止损线，L = 2～500bp", fontsize=9)
    # 右边两个小图：只放大推荐规则 + 止损线，每个点标 L
    for v, a_ in zs.items():
        p = P[(P.fam == "202") & (P.ver == v)].sort_values("L")
        r0 = rec[rec.ver == v].iloc[0]
        a_.plot(list(p.d_sd) + [r0.d_sd], list(p.d_mean) + [r0.d_mean], color=ORANGE, lw=1.2, marker="o", ms=3.5, zorder=3)
        s_ = p[p.kind == "sel"]
        a_.scatter(s_.d_sd, s_.d_mean, s=90, facecolor="none", edgecolor=ORANGE, lw=1.2, zorder=5)
        a_.scatter([r0.d_sd], [r0.d_mean], s=60, marker="D", color=TEAL if v == "每 30 分钟" else "white", edgecolor=TEAL, lw=1.3, zorder=6)
        lab = {2: "2bp"} | {int(L): f"{int(L)}bp（选出）" for L in s_.L}
        for _, q in p[p.L.isin(list(lab))].iterrows():
            sel_ = int(q.L) in set(int(L) for L in s_.L)
            a_.annotate(lab[int(q.L)], (q.d_sd, q.d_mean), xytext=(-7, -12) if sel_ else (5, -9), textcoords="offset points", fontsize=6.5, color=ORANGE, ha="right" if sel_ else "left")
        a_.annotate("不加止损（推荐规则本身）", (r0.d_sd, r0.d_mean), xytext=(6, 5), textcoords="offset points", fontsize=6.5, color=TEAL)
        xs = np.r_[p.d_sd.values, r0.d_sd]
        ys = np.r_[p.d_mean.values, r0.d_mean]
        a_.set_xlim(xs.min() - 0.6 * max(np.ptp(xs), 0.5), xs.max() + 1.6 * max(np.ptp(xs), 0.5))
        a_.set_ylim(ys.min() - 0.6 * max(np.ptp(ys), 0.5), ys.max() + 0.6 * max(np.ptp(ys), 0.5))
        a_.set_title(f"放大：{c['names'][v]} + 止损线（{vt[v]}）", fontsize=8.5)
        a_.set_xlabel("标准差比每日对冲多（bp / 份）", fontsize=7.5)
        a_.set_ylabel("多赚（bp / 份）", fontsize=7.5)
        a_.tick_params(labelsize=7)
    fig_.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, -0.12), columnspacing=1.0, handlelength=1.8)
    fig_.savefig(c["fig"] / f"stop_frontier_{prod}.png", dpi=200, bbox_inches="tight")
    plt.close(fig_)


if __name__ == "__main__":
    for prod in ("sb", "call"):
        R, P = page(prod)
        fig(prod, R, P)
        pd.set_option("display.width", 300)
        print(prod)
        print(R[["label", "d_mean", "d_sd", "d_cvar5", "d_score", "pos", "fee", "imp", "trade_days", "stops", "crit1", "crit2"]].round(1).to_string(index=False))
        print(pd.read_csv(OUT / f"check_{prod}.csv").to_string(index=False))
        print(pd.read_csv(OUT / f"check4_{prod}.csv").to_string(index=False))
