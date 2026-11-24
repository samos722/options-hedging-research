"""卖出个股欧式 call 的对冲，每 30 分钟可以调一次：照 11-16 雪球每 30 分钟版（report/build_sb30b.py → 卖出个股雪球对冲_每30分钟.pdf）的版式和写法重排。
用户 11-16："call能放照这个也做一下吗？"。不改 report/build_call30b.py（11-13 那版）和雪球的文件（另一个会话在用），只读它们的输出。
数字读 outputs/report_call30/tables（src/final_report30c）、p3/final_report30c、p3/final_intraday178b/sens_call.csv、p3/final_gain195c（第 195c 步，src/final_gain195c），
图读 outputs/report_call30c/figs（report/call30c_figs.py）。
跟雪球版的不同：call 上训过的两族网络（常数 vol 的几何布朗运动训、分块重抽样训）按雪球版的入选条件（训练时 vol 每天更新、不用分块重抽样）都不放，所以没有网络的几页；
HedgeNet 没在 call 上做；最后两页是盘中规则多赚最多、最少的两批（2024、2023）。
排版：<venv311>/bin/python -m report.build_call30c
"""
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
TABC = ROOT / "outputs" / "report_call30" / "tables"
RC = ROOT / "outputs" / "report_call30c"
TAB, FIG = RC / "tables", RC / "figs"
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
P30C = P3 / "final_report30c"
OUTD_ = P3
GC = P3 / "final_gain195c"
OUTFILE = ROOT / "report" / "exports" / "卖出个股call对冲_每30分钟_v2.pdf"
DAILY = "每日 delta（基准）｜收盘"
A, B = "WW γ1000｜每 30 分钟", "WW γ1000｜收盘"
NAME = {A: "盘中规则：WW 带 γ1000，每 30 分钟可以调", B: "收盘规则：WW 带 γ1000，只在收盘调", DAILY: "每日对冲（基准）"}
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
GL = {"711 1 月起息": "711 只 · 1 月起息", "711 7 月起息": "711 只 · 7 月起息", "另外 249 只 1 月起息": "另外 249 只 · 1 月起息", "711 其余月份": "711 只 · 其余月份起息"}
MAIN = G4[0]
YEARS = ["2021", "2022", "2023", "2024", "2025", "last1y"]
YL = {y: ("近 1 年" if y == "last1y" else y) for y in YEARS}
NY = len(YEARS)
if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"


def rd(name, **k):
    return pd.read_csv(TABC / name, **k)


def daily_rebal(name):
    """同 report/build_sb30b.py：没有不交易带、每期都调到目标的方法（前馈、不加 WW 带的回归）不放。"""
    base = str(name).split("｜")[0]
    if base.startswith(("前馈", "LSTM", "DDPG")):
        return True
    return base.startswith(("HedgeNet", "Delta-only", "Delta-Vega", "Hull-White", "Relaxed Hull-White")) and "+ WW 带" not in base


FR = rd("frontier_主口径.csv").set_index("rule")
SC = pd.read_csv(P30C / "scores.csv")
CRIT = SC.drop_duplicates("mid").set_index("mid")[["crit1", "crit2"]]
FR = FR.join(CRIT)
assert FR.crit1.notna().all()
NETS = [r for r in FR.index if FR.loc[r, "cat"] == "机器学习"]
assert len(NETS) == 16 and all(("_c2" in r) or ("_c6" in r) for r in NETS)      # 常数 vol 的几何布朗运动训 / 分块重抽样训：按雪球版的入选条件都不放
FR = FR[~FR.index.map(daily_rebal) & (FR["cat"] != "机器学习")]
assert len(FR) == 26, len(FR)                                          # 2 个基准 + 14 条带 + 5 个回归 × 两种频率（加 WW 带）
# 11-17 用户："你就把这个规则放在那表里头，跟其他的那些规则一起对比就行了"：带教的止损线（第 199、200 步，早期样本选出的 L + 带教的 −5%）进结果表和前沿图；
# 数字由 src/final_stop_tab.py 按本表的口径算（同一批合约、同样的列），逐份损益跟第 199、200 步存下的一致（脚本里断言）
STOPF = ROOT / "outputs" / "report_stop202"
_FS = pd.read_csv(STOPF / "frontier_stop_call.csv").set_index("rule")
FR = pd.concat([FR, _FS[[c_ for c_ in FR.columns if c_ in _FS.columns]]])
# 11-18 第 208 步（用户："你也不要去开什么上帝视角……根据一些那种什么大事件……把它那个什么敞口调掉……在那个 WW 条带之上……加这么一条规则，然后你去对比一下"）：
# WW 带 + 大事件前调回 δ（第 197 步存的逐份损益）进结果表和前沿图；数字由 src/final_tab208.py 算。止损线的行不动（用户这次说的是雪球）
_FX = pd.read_csv(STOPF / "frontier_extra_call.csv").set_index("rule")
FR = pd.concat([FR, _FX[[c_ for c_ in FR.columns if c_ in _FX.columns]]])
assert FR.index.is_unique and int((FR["cat"] == "止损线").sum()) == 6 and int((FR["cat"] == "大事件").sum()) == 8
LAST = rd("last1y_主口径.csv").set_index("rule")
WIN = rd("windows_主口径.csv", dtype={"window": str})
LC = rd("limitcost.csv").set_index("rule").cost
ST = rd("settings.csv")
CT = pd.read_csv(P30C / "contracts.csv", dtype={"window": str, "code": str})
PX = dict(np.load(P30C / "pnl.npz"))
PX.update(dict(np.load(STOPF / "stop_pnl_call.npz")))
PX.update(dict(np.load(STOPF / "extra_pnl_call.npz")))               # 11-18 第 208 步：大事件，合约顺序同上（src/final_tab208.py 断言过）                # 11-17：带教的止损线，合约顺序同上（src/final_stop_tab.py 断言过）
_m = (CT.grp == MAIN).values
_up, _dn = _m & (CT.own.values > 0), _m & (CT.own.values <= 0)
X5 = pd.read_csv(GC / "extra.csv")
BW = pd.read_csv(GC / "batches.csv", dtype={"window": str}).set_index("window")
EX = pd.read_csv(TAB / "example.csv", dtype={"code": str}).iloc[0]
FC_MAX_IDLE = 7                                                        # 连续 7 天没调就强制调回 δ（src/final_core.MAX_IDLE；新页"一份普通的合约"用）
G_EX = GC / "example.npz"                                              # 第 195c 步的示例合约（原来那页用）
BSC = pd.read_csv(TAB / "band_static_curves.csv")
SENS = pd.read_csv(P3 / "final_intraday178b" / "sens_call.csv")
CK = pd.read_csv(GC / "check.csv")
LUD = pd.read_csv(TAB / "limup_updown.csv").iloc[0]
N196 = P3 / "final_callnn196"
NN_OK = (N196 / "nets_frontier.csv").exists() and (N196 / "criteria.csv").exists()          # 第 196 步的网络评价完了才放网络几页


def sg(v, nd=0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{float(v):+.{nd}f}".replace("-", "−")
    if float(f"{float(v):+.{nd}f}") == 0:                               # 同雪球版 11-16：只有正好是 0 才写"0"，−0.017 写"−0.0"
        return "0" if float(v) == 0 else ("+" if float(v) > 0 else "−") + f"{0:.{nd}f}"
    return s


def f0(v, nd=0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    v = float(v)
    if float(f"{v:.{nd}f}") == 0:
        v = 0.0
    return f"{v:.{nd}f}".replace("-", "−")


def pct(v, nd=0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{float(v) * 100:.{nd}f}%"


f1 = lambda v: f0(v, 1)


def show(rule):
    if rule in (A, B):
        return NAME[rule].split("：")[0] + "：" + rule.replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）")
    if rule == DAILY:
        return "每日对冲（基准）"
    return rule.replace("Relaxed Hull-White", "放宽的 Hull-White").replace("调到 delta", "调到 δ").replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）")


def jg(rule):
    if rule == DAILY:
        return "—"
    x = FR.loc[rule]
    return ("过" if x.crit1 else "否") + " / " + ("过" if x.crit2 else "否")


def xp(rr, what, part, col="per_contract"):
    r = X5[(X5.rule == rr) & (X5.what == what) & (X5.part == part)]
    assert len(r) == 1, (rr, what, part)
    return float(r[col].iloc[0])


P1, P2, P3_ = "① 前一天收盘留下的持仓差", "② 开盘那一笔", "③ 10:00–14:30 各笔"
OTH = ("收盘封跌停", "只在盘中检查点碰到涨跌停", "其余日子")
oth = lambda rr, q: sum(xp(rr, f"涨跌停日｜{q}", p_) for p_ in OTH)
_jd = lambda r_, g_, c_: float(SC[(SC.mid == r_) & (SC.group == g_)][c_].iloc[0])
_wg = lambda r_, w_: float(WIN[(WIN.rule == r_) & (WIN.window == w_)].gain.iloc[0])
_wgs = lambda r_: WIN[WIN.rule == r_].set_index("window").gain


def _ci(v):
    """6 批的平均 ± t(0.975, 5) × 标准误（同雪球版）。"""
    v = np.asarray(v.reindex(YEARS), float)
    assert len(v) == 6
    se = v.std(ddof=1) / np.sqrt(len(v))
    return v.mean() - 2.570582 * se, v.mean() + 2.570582 * se


def sens(rule, var):
    """盘中每笔加滑点 / 只算手续费时，四组得分差（比主口径下的每日对冲；只算手续费那一档比同口径的每日对冲）。"""
    s = SENS.assign(g=SENS["sample"].astype(str) + " " + SENS.kind)
    base = s[(s.rule == "每日 delta｜收盘") & (s.variant == ("只算手续费" if var == "只算手续费" else "主口径"))].set_index("g").score
    x = s[(s.rule == rule) & (s.variant == var)].set_index("g").score
    return (x - base.loc[x.index])


# 自查：第 195c 步的检查都过了；三块 + 资金差 + 省下的成本 = 多赚；跟表对得上
assert (CK[CK.check.str.contains("最大差")].value.abs() < 0.05).all(), CK
for rr, r_ in (("A", A), ("B", B)):
    tot = sum(xp(rr, "按成交时点", p_) for p_ in (P1, P2, P3_, "资金成本差")) + xp(rr, "成本和合计", "省下的手续费") + xp(rr, "成本和合计", "省下的冲击")
    assert abs(tot - FR.loc[r_].gain) < 0.01 and abs(xp(rr, "成本和合计", "合计（= 多赚）") - FR.loc[r_].gain) < 0.01, (rr, tot, FR.loc[r_].gain)
    dev = xp(rr, "按成交时点", P1) + xp(rr, "按成交时点", P2) + xp(rr, "按成交时点", P3_)
    assert abs(sum(xp(rr, "涨跌停日｜偏离盈亏", p_) for p_ in ("收盘封涨停",) + OTH) - dev) < 0.01
    for q in (P1, P2, P3_):
        assert abs(xp(rr, f"涨跌停日｜{q}", "其余日子") - xp(rr, f"涨跌停日｜{q}", "其余日子里：前一天收盘封涨停") - xp(rr, f"涨跌停日｜{q}", "其余日子里：前一天也没封涨停")) < 0.01
assert abs(_jd(A, MAIN, "sd") - FR.loc[A].err) < 0.05 and abs(_jd(DAILY, MAIN, "sd") - FR.loc[DAILY].err) < 0.05

CSS = open(ROOT / "report" / "build_call_report.py", encoding="utf-8").read().split('CSS = f"""')[1].split('"""')[0].replace("{{", "{").replace("}}", "}") \
    .replace("{F_REG}", F_REG).replace("{F_BOLD}", F_BOLD)
CSS += "\ntable.mid th, table.mid td {font-size: 8px; padding: 0.8px 4px; line-height: 1.24;}\n"


def table(head, body, cls="", hl=None, text_cols=1, widths=None):
    h = "".join(f'<th style="width: {w}px">{c}</th>' if w else f"<th>{c}</th>" for c, w in zip(head, widths or [None] * len(head)))
    out = []
    for i, r in enumerate(body):
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        cls_r = hl(i, r) if hl else ""
        out.append(f'<tr class="{cls_r}">{tds}</tr>' if cls_r else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def img(name, width):
    return f'<img src="{name}" style="width: {width}px"/>'


def hlrule(i, r):
    s = str(r[0])
    if s.startswith("盘中规则"):
        return "hl"
    if s.startswith("收盘规则"):
        return "hb"
    return ""


sections = []
r_a, r_b, r_d = FR.loc[A], FR.loc[B], FR.loc[DAILY]
ERR_D = r_d.err
_rg = FR[FR["cat"] == "回归"]
n_open = int(((CT.grp == MAIN) & (CT.end_kind == "open")).sum())
LUP_SHARE = xp("A", "涨跌停日｜偏离盈亏", "收盘封涨停", "contract_days") / sum(xp("A", "涨跌停日｜偏离盈亏", p_, "contract_days") for p_ in ("收盘封涨停",) + OTH)
DEV_UP = xp("A", "涨跌停日｜偏离盈亏", "收盘封涨停")
DEV_OTH = oth("A", "偏离盈亏")
DEV_AFTER = xp("A", "涨跌停日｜偏离盈亏", "其余日子里：前一天收盘封涨停")
SFO = sens("WW γ1000｜盘中", "只算手续费")
S0 = sens("WW γ1000｜盘中", "主口径")
assert all(abs(S0.loc[g_] - _jd(A, G4[i_], "d_score")) < 0.05 for i_, g_ in enumerate(S0.index))          # 敏感性表的主口径 = scores.csv
FO_A = float(ST[(ST.setting == "711 · 1 月起息") & (ST.scenario == "只算手续费") & (ST.rule == A)].gain.iloc[0])
SLOPE_B, SLOPE_D = _jd(B, MAIN, "slope"), _jd(DAILY, MAIN, "slope")
# 每份合约：封涨停日、连着封板日、其余日子的偏离盈亏（第 195c 步 contracts.csv，独立核对后补）
GCC = pd.read_csv(GC / "contracts.csv")
GA = GCC[GCC.rule == "A"].reset_index(drop=True)
assert len(GA) == int(_m.sum()) and abs(GA.dev_lup.mean() - DEV_UP) < 0.01 and abs(GA.dev_lup.mean() + GA.dev_oth.mean() - sum(xp("A", "按成交时点", p_) for p_ in (P1, P2, P3_))) < 0.01
_gup = (GA.own > 0).values
assert _gup.sum() == int(_up.sum())
UPD = {k_: (float(GA[k_][_gup].mean()), float(GA[k_][~_gup].mean())) for k_ in ("dev_lup", "dev_lup2", "dev_oth", "n_lup", "n_lup2")}
DEV_UP2 = float(GA.dev_lup2.mean())                                        # 连着封板（前一天也封涨停）的日子
_ibands = FR[(FR["cat"] == "公式带") & FR.index.str.endswith("｜每 30 分钟")]
_cbands = FR[FR["cat"].isin(["公式带", "止损线", "大事件"]) & FR.index.str.endswith("｜收盘")]      # 11-17：第 11 页只在收盘的规则里加了 3 条止损线
_c2pass = list(_cbands[_cbands.crit1 & _cbands.crit2].index)
assert _c2pass == ["WW γ1000 + 周末长假前调回 δ｜收盘"], _c2pass        # 11-18 第 208 步：第 1 页写的是"只有这一条两条判定都过"（第 197 步查过它的稳健性）

COVER_NN = ""
if NN_OK:
    _nf = pd.read_csv(N196 / "nets_frontier.csv").set_index("rule")
    _ne = [r_ for r_ in _nf.index if r_.startswith("不交易带网络")]
    _nc = pd.read_csv(N196 / "criteria.csv")
    COVER_NN = (f"神经网络（两族不交易带网络的集成）{int(sum(bool(_nf.loc[r_].crit1 and _nf.loc[r_].crit2) for r_ in _ne))} / {len(_ne)} 个过了两条判定，同样是多拿股票"
                f"（持仓比 δ 多 {f0(_nf.loc[_ne].nd.min(), 2)}% 到 {f0(_nf.loc[_ne].nd.max(), 2)}%），学出来的带都不合理（{int(_nc.reasonable.sum())} / {len(_nc)} 个种子合理；第 ⟦resml⟧ 页）。")

# ───────────────────────── 第 1 页：总结 ─────────────────────────
kt = [[NAME[DAILY], "0", "—", "—", "0", "—", "0", "0", f0(r_d.cost), f0(r_d.trades), f0(r_d.nd, 2) + "%"]]
for r in (A, B):
    x = FR.loc[r]
    kt.append([NAME[r], sg(x.gain, 1), f"{int(x.pos)}/{NY}", sg(x.worst, 1), sg(x.dcvar5), sg(x.dcvar5_min), sg(LAST.loc[r].gain, 1), sg(x.score_d, 1), f0(x.cost), f0(x.trades), f0(x.nd, 2) + "%"])
_jt = []
for r_ in (A, B):
    _jt.append([NAME[r_].split("：")[0] + "：得分差"] + [sg(_jd(r_, g_, "d_score"), 1) for g_ in G4] + [jg(r_)])
    _jt.append(["　对冲误差（标准差）"] + [f0(_jd(r_, g_, "sd")) for g_ in G4] + [""])
_jt.append(["每日对冲：对冲误差（标准差）"] + [f0(_jd(DAILY, g_, "sd")) for g_ in G4] + ["—"])
_sdA = [_jd(DAILY, g_, "sd") - _jd(A, g_, "sd") for g_ in G4]
_ciA, _ciB = _ci(_wgs(A)), _ci(_wgs(B))
_worstA = min(YEARS, key=lambda y: _wg(A, y))
_b2 = [g_ for g_ in G4 if abs(_jd(B, g_, "slope")) > abs(_jd(DAILY, g_, "slope")) + 1e-9]
sections.append(f"""
⟪cover⟫<h1>卖出个股欧式 call：每 30 分钟可以调一次对冲</h1>
<p class="sub">卖方对冲一年期平值欧式看涨（行权价 = 期初价，到期按 max(S/S0 − 1, 0) 结算）· 711 只深市个股，每只每年 1 月起息一份、持有到期 · 2021–2025 加近 1 年共 {NY} 批 · 所有方法都跟"每天收盘调到 δ"（每日对冲）比 · 成本 = 手续费 + 冲击</p>
<div class="box"><p><b>结论</b>：两条重点规则是同一条 Whalley–Wilmott（WW）不交易带 γ1000 的两种频率——带里不动、出带只调到带边，带宽由 γ 定（风险厌恶参数，越大带越窄；第 ⟦band⟧ 页）。γ1000 是研究一开始定的默认值，没按得分挑；每 30 分钟的版本按 2018–2020 起息的早期样本的得分挑，也是 γ1000（只在收盘的版本挑出来是 γ10000）。重点规则只在公式算的、以 δ 为中心对称的带里选；回归只作对照。</p>
<ul>
<li><b>盘中规则：WW 带 γ1000，每 30 分钟可以调</b>。每份合约比每日对冲多赚 {sg(r_a.gain, 1)}bp，两条判定都过（第 ⟦method⟧ 页：四组样本的得分 = 均值 − 1.5 × 标准差都比每日对冲高 {f0(min(_jd(A, g_, "d_score") for g_ in G4))} 到 {f0(max(_jd(A, g_, "d_score") for g_ in G4))}，剩余 delta 暴露 |β| 都不比每日对冲大）；第 ⟦res⟧ 页每 30 分钟可以调的 {len(_ibands)} 条带和容忍带里 {int((_ibands.crit1 & _ibands.crit2).sum())} 条两条判定都过。多赚来自<b>收盘封涨停</b>的日子（只占 {pct(LUP_SHARE, 1)} 的合约日，{sg(DEV_UP, 1)}）：盘中在封板前就买进了，每日对冲收盘买不进；其余日子开盘、盘中调完价格往回走，{sg(DEV_OTH, 1)}（第 ⟦gain⟧ 页）。所以好处跟"涨停价买不进"这条规则绑在一起：假设涨跌停价也能成交（同时去掉冲击），多赚变成 {sg(FO_A, 1)}。盘中按检查点的价格成交、冲击按全天日均成交额算，都偏乐观。按批：{int(r_a.pos)} / {NY} 批为正，最差的 {YL[_worstA]} 年那批 {sg(_wg(A, _worstA), 1)}。</li>
<li><b>收盘规则：WW 带 γ1000，只在收盘调</b>。多赚 {sg(r_b.gain, 1)}bp，几乎都是省下的手续费（{sg(xp("B", "成本和合计", "省下的手续费"), 1)}）；两条判定都没过：四组得分差 {"、".join(sg(_jd(B, g_, "d_score"), 1) for g_ in G4)}；{"、".join(f"{GL[g_]}（|β| {f1(abs(_jd(B, g_, 'slope')))} 对每日对冲 {f1(abs(_jd(DAILY, g_, 'slope')))}）" for g_ in _b2)} 判定 2 没过。第 ⟦res⟧ 页只在收盘调的 {len(_cbands)} 条规则里，只有“WW γ1000 + 周末长假前调回 δ”两条判定都过；第 197 步查过：它比不加这一条多赚的约 8bp（711 只三组合起来）集中在大约 10 个周末 / 长假后的交易日（去掉这 10 天只剩约 1bp），按起息年 4 / 6 年变好，多重检验（Holm）后不显著，不算候选。</li>
<li>对照：回归（加 WW 带）{int((_rg.crit1 & _rg.crit2).sum())} / {len(_rg)} 条过了两条判定，但它们的对冲目标比 BS delta 多拿一点股票，多赚主要在股价上涨的合约上（第 ⟦resreg⟧ 页）。{COVER_NN}</li>
</ul></div>
{table(["", "平均多赚", "为正批次", "最差一批", "最差 5% 合约", "尾部最差一批", "近 1 年", "得分差", "交易成本", "调仓天数", "持仓 − δ"], kt, cls="wide", hl=hlrule)}
<p class="note">711 只、1 月起息、默认成本。单位：每份合约从起息到平仓一共多少 bp（占名义本金），都是相对每日对冲；成本、调仓天数、持仓 − δ 是绝对值。得分 = 均值 − 1.5 × 标准差；交易成本 = 手续费 + 冲击；近 1 年 = 最后一批（2025-10-30 起息）。其余各列的定义见第 ⟦method⟧ 页。好处要靠很多份合约平均出来：单份合约 {pct(1 - r_a.better)}（盘中规则）、{pct(1 - r_b.better)}（收盘规则）比每日对冲差；按 {NY} 批的多赚算 95% 区间（批数少，用 t 分布；没考虑近 1 年那批跟 2025 批有重叠），盘中规则 [{sg(_ciA[0], 1)}, {sg(_ciA[1], 1)}]{"，不含 0" if _ciA[0] > 0 else "，含 0"}；收盘规则 [{sg(_ciB[0], 1)}, {sg(_ciB[1], 1)}]{"，不含 0" if _ciB[0] > 0 else "，含 0"}。</p>
{table(["四组样本上的两条判定", *[GL[g_] for g_ in G4], "判定 1 / 2"], _jt, cls="wide small", hl=hlrule, text_cols=1, widths=[205, 95, 95, 105, 105, 60])}
<p class="note">对冲误差 = 每份合约从起息到平仓的总盈亏在合约之间的标准差（bp），越小越稳；比每日对冲小的组数：盘中规则 {sum(_jd(A, g_, "sd") < _jd(DAILY, g_, "sd") for g_ in G4)} / 4，收盘规则 {sum(_jd(B, g_, "sd") < _jd(DAILY, g_, "sd") for g_ in G4)} / 4。判定 1：四组得分差都 &gt; 0；判定 2：剩余 delta 暴露 |β| 不比每日对冲大（定义见第 ⟦method⟧ 页）。</p>
""")

# ───────────────────────── 第 2 页：假设 ─────────────────────────
sections.append(f"""
⟪setup⟫<h2>一、假设</h2>
<table class="wide">
<tr><th style="width: 110px">项目</th><th>假设</th></tr>
<tr><td>标的和样本</td><td>711 只深市个股（每个起息窗口的数据都够：起点前至少 60 个交易日、窗口内至少 200 个交易日；只含没退市的股票。这两条用到了起息以后的信息，会漏掉后来退市、长期停牌的股票，有幸存者偏差），日线（前复权；涨跌停价按不复权价算）和 30 分钟线。比较只用 2021 年以后起息的合约；2018-02 到 2020-12 起息的（除 1、7 月以外的月份）用来选带的参数；回归按滚动窗口估，只用当时以前的数据（第 ⟦reg⟧ 页）。<b>检验样本</b>：另外 249 只深市股票（数据里其余的股票，有的起息窗口数据不够、不在 711 只里，不是随机留出的；从没用来选参数或拟合）；711 只的 7 月起息、其余月份起息（除 1、7 月以外，每月第一个交易日起息）。</td></tr>
<tr><td>合约</td><td>一年期（252 个交易日）欧式看涨，行权价 = 期初价（平值），名义本金 300 万元，我们是<b>卖方</b>。到期按 max(S/S0 − 1, 0) 结算，当天平掉对冲；不续作。卖方一直是 <b>short gamma</b>：涨了要买、跌了要卖。</td></tr>
<tr><td>批次</td><td>每只股票每年 1 月第一个交易日起息一份，2021–2025 共 5 批，加上"近 1 年"那批（2025-10-30 起息，数据到 2026-10-29），共 {NY} 批；到数据末尾还没到期的 {n_open} 份（就是近 1 年那批）按模型价值记。"近 1 年"那批跟 2025 批在 2025-10-30 到 2026-01 有重叠，下文"1 月起息"的组都含这一批。</td></tr>
<tr><td>定价</td><td><b>Black–Scholes</b>，无风险利率 2%、不考虑分红；参数里只有 vol 每天更新。每只股票每天收盘后重算 σ = 0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250（HVn = 最近 n 天日收益的年化标准差；权重是本研究的设定；历史不足 n 天的那项不用，其余几项的权重重新归一）。</td></tr>
<tr><td>两种 vol</td><td><b>报价 vol</b> = 起息日的 σ，卖出价格（权利金）按它定；<b>估值 vol</b> = 每天重算的 σ，用来估值、算 δ（所有方法记账都用它）。</td></tr>
<tr><td>对冲目标</td><td>目标持股 δ = BS delta × 名义本金 ÷ 期初价（股数），在 0 到 100% 之间。连续 7 个交易日没成交就调回 δ。</td></tr>
<tr><td>什么时候能调</td><td>每天 9 个时点：开盘、10:00–14:30 每根 30 分钟线的收盘、收盘。盘中用昨天收盘时的 vol、剩余天数，加上盘中价格算 δ。<b>涨停价买不进、跌停价卖不出</b>（盘中、收盘都是；这条规则让每日对冲每份少赚 {f0(-LC.loc[DAILY], 1)}bp、盘中规则 {f0(-LC.loc[A], 1)}、收盘规则 {f0(-LC.loc[B], 1)}：假设涨跌停价也能成交再跑一遍，连成本一起比）。起息当天建仓，到期当天平仓。30 分钟线只用"当时价格 ÷ 当天收盘价"的比例，乘到前复权的日线收盘价上，所以除权除息不会造成假的隔夜跳空。</td></tr>
<tr><td>手续费</td><td>买入万 2，卖出万 7（含印花税）。全期都按 2023-08-28 印花税减半以后的费率算，之前卖出实际约万 12，所以 2023 年 8 月以前的手续费算少了。</td></tr>
<tr><td>冲击成本</td><td>冲击率 = Y × 日波动 × √φ × min(1, √(φ / 0.1%))（日波动 = σ ÷ √252），φ = 成交金额 ÷ 前 20 日日均成交额，Y = 0.2；φ 小于 0.1% 时按线性、大于时按平方根（Bucci 等 2019）。盘中每笔单独算，φ 的分母也是日均成交额（所以一天拆成几笔，冲击算得少一点）。</td></tr>
</table>
""")
sections.append(f"""
⟪methods⟫<h2>一（续）：比较的方法</h2>
{table(["类别", "方法：怎么调", "出处", "页"], [
    ["基准", "每日对冲：每天收盘调到 δ", "—", "—"],
    ["对照", "每 30 分钟调到 δ", "—", "⟦res⟧"],
    ["不交易带", "<b>WW 带 γ</b>、<b>Zakamouline 带 γ</b>：带宽按 gamma 和成本算（γ 是风险厌恶参数，越大带越窄），带里不动、出带调到带边（详见第 ⟦band⟧ 页）", "Whalley–Wilmott 1997；Zakamouline 2005", "⟦band⟧、⟦res⟧"],
    ["", "<b>LMKW 带 η</b>：WW 带再算上冲击成本（η 跟 γ 一样是风险厌恶参数）；出带后不一步到带边，按有限速度往带边靠（速度由 η、波动和冲击成本定）", "Liu–Muhle-Karbe–Weber 2017", "⟦res⟧"],
    ["", "<b>delta 容忍带 H</b>：|持仓 − δ| 超过 H（按名义本金的比例）时调回 δ；<b>固定带宽 H</b>：超过 H 时只调到带边", "Whalley–Wilmott 1993；Martellini–Priaulet 2002", "⟦res⟧"],
    ["", "<b>LASSO 带 α</b>：把手续费写成持仓变化的惩罚项（α 是惩罚的权重），解出来是以 δ 为中心、半宽 = α × 费率 ÷（2σ²Δt）的带，只随波动率变；带里不动、出带调到带边。结果单独一页，不在第 ⟦res⟧ 页的结果表里", "Cont–Vuletić 2025（原文用生成模型定中心；个股没有期权，这里中心用 δ）", "⟦lasso⟧"],
    ["按时间调", "<b>每 N 天</b>：不看偏离，每 N 天调回 δ", "Martellini–Priaulet 2002", "⟦res⟧"],
    ["按股价调", "<b>股价容忍带 h</b>：股价比上次调仓时涨跌超过 h（比例）时调回 δ", "Henrotte 1993", "⟦res⟧"],
    ["止损线", "<b>带教的止损线 L</b>：平时不调仓；自上次调仓以来，因为没调到 δ、比一直调到 δ 多亏的钱（偏离盈亏，按名义本金，不含成本）累计到 L 就调回 δ，有成交就清零。<b>回撤版</b>：这笔偏离盈亏从上次调仓以来的最高点（起点算 0）回落 L 就调回 δ。7 天上限同其他规则（第 ⟦setup⟧ 页）。累计版另放 L = 500bp，就是带教举的 −5%", "带教（11-16）；回撤版是本研究对带教“不能持续扩大”的理解，看过累计版的结果后加的；文献里没找到", "⟦res⟧"],
    ["大事件调回 δ", "<b>WW 带 + 大事件前调回 δ</b>：两条规则照旧，碰到大事件提前调回 δ：宏观数据公布前一晚（13 类）、前一晚标普 500 大动（|收益| 进 2016–2020 年前 10%；盘中规则当天开盘、收盘规则当天收盘调回 δ）、周末和长假前（按这只股票的下一个交易日算，停牌前也算）、定期报告预约披露日前一晚。call 卖方做空 gamma，前一晚美股大动后开盘调回 δ 会碰上跳空在盘中回吐而亏；周末长假前那一条在收盘规则上多赚的，是行情跨过周末接着走的那几天（第 197 步），也不是降风险", "宏观、美股、财报：带教 11-05 第 5 条（关键新闻）；周末和长假前是本研究的想法；研究日志第 197 步", "⟦res⟧"],
    ["回归", "用历史数据估对冲比例，当带的中心，外面套 WW 带：Delta-only、Delta-Vega-Vanna、Delta-Vega-Gamma-Vanna、Hull–White、放宽的 Hull–White", "Hull–White 2017；Ruf–Wang 2022", "⟦reg⟧、⟦resreg⟧"],
] + ([["机器学习", "不交易带网络：网络直接给带的上下沿，带里不动、出带调到带边", "Imaki 等 2021", "⟦nn⟧–⟦nnhv⟧、⟦resml⟧"]] if NN_OK else []), cls="wide", text_cols=4, widths=[58, 410, 150, 73])}
<p class="note">带的参数在 2018-02 到 2020-12 起息的早期样本上按得分选，"只在收盘"和"每 30 分钟"各选一组（止损线也是，选出的都是网格最下沿的 2bp）；WW γ1000、LMKW η1000 是事先定的数，累计版止损线另放带教举的 500bp（−5%）；大事件每类取最宽的定义（宏观取全部 13 类、美股取前 10%、长假取 ≥ 3 天），这几条的结果第 197 步已经看过。</p>
""")

# ───────────────────────── 第 3 页：记账、评价 ─────────────────────────
sections.append(f"""
⟪method⟫<h2>二、怎么记账、怎么比</h2>
<h3>每份合约的日盈亏（卖方，名义本金记为 1）</h3>
<div class="box">
<p>日盈亏 = 期权重估 + 股票盈亏 − 资金成本 − 手续费 − 冲击，其中 期权重估 = −(V<sub>t</sub> − V<sub>t−1</sub>)（V 是 call 的价值，负号是因为我们是卖方），资金成本按持股市值、年利率 2%（本研究的设定）。</p>
<p>期权重估按 greeks 拆开（都是前一天收盘的值）：−[ δ·ΔS + ½Γ·ΔS² + θ·Δt + ν·Δσ ] − 残差；<b>残差</b> = 展开式解释不了的部分（三阶以上的项、股价和 vol 一起动的交叉影响）。</p>
<p><b>delta 净额</b> = −δ·ΔS + 股票盈亏，即持仓偏离 δ 时赚或亏的钱。每日对冲也有一点，主要来自<b>涨跌停</b>（收盘涨停买不进、跌停卖不出，持仓停在前一天）。方法在这一项上比每日对冲多出来的部分叫<b>偏离盈亏</b> = Σ（方法的持仓 − 每日对冲的持仓）× 之后的股价变动。持仓差在股价变动之前就定了，股价变动要是不可预测（跟之前的涨跌、跳空都无关），平均应该是 0；不为 0，说明股价变动里有可以吃的规律（第 ⟦gain⟧ 页）。</p>
</div>
<p>所以 <b>方法 − 每日对冲 = 偏离盈亏 + 省下的手续费 + 省下的冲击</b>（另有一项资金成本差，两条重点规则都不到 0.4bp）；gamma、theta、vega 这些各方法都一样，对冲方法改变不了。每份合约从起息算到到期（252 个交易日；近 1 年那批算到数据末尾），不折成每年。</p>
<h3>评价指标（平均多赚、最差 5% 合约、得分差是方法减每日对冲；其余是方法自己的数）</h3>
<table class="wide">
<tr><th style="width: 150px">指标</th><th>定义</th></tr>
<tr><td>平均多赚</td><td>每批合约"方法 − 每日对冲"的平均，再对 {NY} 批取平均（bp / 份）。另报为正的批次数、最差一批。</td></tr>
<tr><td>最差 5% 合约</td><td>每批里方法自己最差 5% 合约的平均，减每日对冲自己最差 5% 的平均，再对 {NY} 批取平均；正 = 尾部更好。另报最差的一批（"尾部最差一批"）。</td></tr>
<tr><td>对冲误差</td><td>方法自己每份合约总盈亏在合约之间的标准差（每日对冲 {f0(ERR_D)}bp），越小越稳。</td></tr>
<tr><td>手续费、冲击</td><td>方法自己每份合约付出去的（bp，正数）。</td></tr>
<tr><td>调仓天数</td><td>每份合约有成交的天数（平均）。</td></tr>
<tr><td>持仓 − δ</td><td>存续期内（持仓 − δ）× 股价的平均，占名义本金；正 = 平均多拿了股票。</td></tr>
<tr><td>得分差</td><td>得分 = 均值 − 1.5 × 标准差（Cao 等 2021），用一组里全部合约的总盈亏算（不分批），方法减每日对冲。</td></tr>
</table>
<h3>两条判定（两条都满足才算"过"）</h3>
<div class="box">
<p><b>四组样本</b>：711 只 1 月起息、711 只 7 月起息、另外 249 只 1 月起息、711 只其余月份起息（都是 2021 年以后起息；"1 月起息"那两组含"近 1 年"那批，2025-10-30 起息）。每组把组里全部合约放在一起算，不分批。X<sub>i</sub> = 第 i 份合约从起息到平仓的总盈亏（bp / 份）。</p>
<p><b>判定 1</b>：得分 = mean(X) − 1.5 · sd(X)。四组都要 得分(方法) &gt; 得分(每日对冲)。</p>
<p><b>判定 2（剩余 delta 暴露不更大）</b>：每组做回归 X<sub>i</sub> = α + β · ln(S<sub>结束,i</sub> / S<sub>0,i</sub>) + e<sub>i</sub>，S<sub>0</sub> = 起息日收盘价，S<sub>结束</sub> = 合约结束那天的收盘价；β 叫剩余 delta 暴露（bp / 单位对数涨跌）。四组都要 |β(方法)| ≤ |β(每日对冲)|。</p>
</div>
<p class="note">判定 1 要四组都赢，不能只在一组碰巧好；但四组共用同一段行情（同样的大涨大跌日子），不是独立样本。两条判定都按点估计判，没有考虑抽样误差。判定 2 防止靠多拿或少拿股票赌涨跌，但<b>在 call 上分不出"降低方向暴露"和"多拿股票"</b>：卖出 call 的每日对冲 β 本来就很负（711 只 1 月起息 {f0(SLOPE_D)}：涨得多的合约亏得多），多拿股票的规则 |β| 都会变小、判定 2 也会过。所以另看"持仓 − δ"和股价涨、跌两类合约分开的多赚（第 ⟦resreg⟧ 页）。</p>
""")

# ───────────────────────── 第 4 页：不交易带 ─────────────────────────
_atm = lambda tau, c: float(BSC[(BSC.tau.round(4) == round(tau, 4)) & (BSC.x.between(0.995, 1.005))][c].median())
_zs = BSC[BSC.tau == 1.0]
_zlo = _zs[_zs.x < 0.9].zak_shift.mean()
_zhi = _zs[_zs.x > 1.2].zak_shift.mean()
sections.append(f"""
⟪band⟫<h2>三、不交易带：WW 带和 Zakamouline 带</h2>
<table class="wide"><tr>
<td class="lay" style="width: 460px">{img("band_static.png", 455)}</td>
<td class="lay" style="font-size: 8.6px; padding-left: 8px">
<p><b>怎么调</b>：带里不动，出了带只调到最近的带边（Hodges–Neuberger 1989 的最优形状，据 Zakamouline 2005 第 3 节）。<b>两条重点规则都是 WW 带 γ1000</b>：盘中规则每 30 分钟查一次（一天 9 次），收盘规则只在收盘查。Zakamouline 带只作对照。</p>
<p class="note">左图：vol 35% 的 call，三个时点；纵轴 = 持股数本身（100% = 起息日名义本金能买的股数）；虚线 = 目标持股 δ，橙线 = WW 带的上沿、下沿，青色 = Zakamouline 带；竖线 = 行权价。带的半宽只有零点几到两个百分点，画在绝对位置上就贴着 δ，宽度看下面的数。</p>
<ul>
<li><b>WW 带宽跟着 gamma 走</b>：平值时剩余 12 / 6 / 1 个月的半宽是 {f1(_atm(1.0, "ww_half"))}% / {f1(_atm(0.5, "ww_half"))}% / {f1(_atm(1 / 12, "ww_half"))}%：越近到期越宽，快到期时平值附近最宽；深度价内、价外时 gamma ≈ 0，带缩到 ≈ 0。</li>
<li><b>Zakamouline 带</b>中心不在 δ：用调高的 vol 算 delta，剩余 12 个月时价外（S/K &lt; 0.9）平均多持 {sg(_zlo, 1)}%、深度价内（S/K &gt; 1.2）平均 {sg(_zhi, 1)}%。</li>
</ul>
<p class="note">其余几种方法见第 ⟦methods⟧ 页，结果在第 ⟦res⟧ 页。</p>
</td></tr></table>
{table(["带", "公式（我们的用法）", "原文的假设", "用到个股 call 上的问题", "参数"], [
    ["<b>WW 带</b><br>Whalley–Wilmott 1997",
     "中心 = δ（BS delta）。<br>半宽 h = (1.5λxΓ²/γ)<sup>1/3</sup>；λ = 买卖平均费率（万 4.5），x = S/S0（名义本金记为 1），Γ = BS gamma。",
     "股价几何布朗运动、vol 不变；只有比例手续费，且很小；指数效用（风险厌恶 γ）；连续交易。",
     "① 带宽只看 gamma：快到期时平值附近最宽，深度价内、价外缩到 0；② 不含冲击，买卖费率不同只能用平均；③ 不能连续调：一天 9 次或只在收盘，还有涨跌停。",
     "γ1000：研究一开始定的默认值。每 30 分钟的版本按早期样本挑出来的也是 γ1000；只在收盘的版本挑出来的是 γ10000。"],
    ["<b>Zakamouline 带</b><br>Zakamouline 2005",
     "中心 = 用调高的 vol σ<sub>m</sub> = σ√(1 + K) 算的 delta（卖方 short gamma）；K = 6.85λ<sup>0.78</sup>σ<sup>−0.25</sup>(γx²Γ)<sup>0.15</sup>。<br>半宽 = 1.08λ<sup>0.31</sup>σ<sup>−0.25</sup>(Γ/γ)<sup>0.5</sup> + λ/(γxσ²τ)；τ = 剩余期限（年）。",
     "同 WW；系数是对数值解回归拟合的（vol 10%–40%、费率 0.1%–2%），拟合的就是卖出欧式 call。",
     "① 我们的费率（万 4.5）和 vol 超过 40% 的日子都在拟合范围外，是外推；② 中心偏离 δ，会系统性多拿或少拿股票。",
     "每 30 分钟 γ100、只在收盘 γ3000（都按早期样本选），只作对照。"],
], cls="wide mid", text_cols=5, widths=[96, 200, 130, 214, 85])}
""")

# ───────────────────────── 第 5 页：一份真实合约 ─────────────────────────
sections.append(f"""
⟪bandpath⟫<h2>三（续）：一份真实合约上的两条重点规则</h2>
<table class="wide"><tr>
<td class="lay" style="width: 560px">{img("band_path.png", 555)}</td>
<td class="lay" style="font-size: 8.6px; padding-left: 8px">
<p class="note">{EX["name"]}（{EX.code}）近 1 年那批的一份：{EX.start} 起息，算到数据末尾 {EX.stop}（{int(EX.days)} 个交易日）。按规则挑：近 1 年那批里收盘封涨停天数最多的一份（{int(EX.nup)} 天，红色三角），不按结果挑；但这也是最有利于盘中规则的一类合约，不是典型的。</p>
<p class="note">下两排：深色 = 目标持股 δ，浅橙 = WW γ1000 带，灰线 = 每日对冲的持仓；第二排绿线 = 收盘规则的持仓，第三排紫虚线 = 盘中规则收盘时的持仓。纵轴都是持股数本身，不减 δ。</p>
<ul>
<li>股价最高涨到期初价的 {f1(EX.S_max)} 倍，δ 从 {f0(EX.d_min)}% 升到 {f0(EX.d_max)}%。深度价内以后 gamma ≈ 0、带缩到 ≈ 0，三种对冲的持仓都贴着 δ。</li>
<li><b>收盘封涨停的日子</b>，每日对冲和收盘规则买不进，持仓平均比 δ 少 {f1(-EX.gapD_up)}% / {f1(-EX.gapB_up)}%；盘中规则在封板前已经买了一部分，只少 {f1(-EX.gapA_up)}%。</li>
<li>这一份各自的总盈亏：每日对冲 {sg(EX.pD)}bp，盘中规则 {sg(EX.pA)}，收盘规则 {sg(EX.pB)}；调仓天数依次 {f0(EX.td_D)}、{f0(EX.td_A)}、{f0(EX.td_B)}。只是一份示例。</li>
</ul>
</td></tr></table>
""")

# ───────────────────────── 第 6 页：回归 ─────────────────────────
sections.append(f"""
⟪reg⟫<h2>三（续二）：回归——换一个对冲目标</h2>
<p>回归不直接用 BS delta，而是用历史数据估一个对冲比例：让一天（今天到明天）的对冲误差方差最小（最小方差对冲）。δ、vega、vanna、gamma 都是 BS 的解析式（vol = 当天的估值 vol），回归只决定怎么组合。</p>
{table(["方法", "目标持股", "出处"], [
    ["Delta-only", "a · δ", "Ruf–Wang 2022"],
    ["Delta-Vega-Vanna", "a · δ + b · vega + c · vanna", "Ruf–Wang 2022"],
    ["Delta-Vega-Gamma-Vanna", "a · δ + b · vega + c · vanna + d · gamma", "Ruf–Wang 2022"],
    ["Hull–White", "δ + vega ÷ (S√τ) · (a + b·δ + c·δ²)（股价动、vol 跟着动的修正）", "Hull–White 2017"],
    ["放宽的 Hull–White", "同上，δ 前面的系数也拟合", "Ruf–Wang 2022"],
], cls="wide", text_cols=3, widths=[135, 470, 120])}
<ul>
<li><b>拟合</b>：滚动窗口——用之前 900 个交易日拟合，用到之后 180 天，再往后滚；每个窗口一个回归（call 只有一种状态）。拟合用 711 只的合约（含 2016–2020 起息的），只用当时以前的数据；另外 249 只不进拟合。</li>
<li><b>跟带配合</b>：回归给出目标持股（带的中心），外面套 WW γ1000 的带。</li>
<li><b>假设</b>：系数按"一天调一次"估，每 30 分钟时照用；Ruf–Wang 原文用的是标普 500 期权的隐含波动，这里是历史波动；Hull–White 的修正形式来自标普 500 期权，不一定适合个股。</li>
</ul>
""")


# ───────────────────────── 网络（第 196 步）：数据和假设 ─────────────────────────
if NN_OK:
    _BC = pd.read_csv(N196 / "build_check.csv").set_index("set")
    _WJ = json.load(open(N196 / "weights_dr.json"))
    _LS = json.load(open(N196 / "limit_share.json"))
    _SA1 = pd.read_csv(sorted(N196.glob("sa_eval_ffn_ent*_s0_sa.csv"))[0])
    _SA2 = pd.read_csv(sorted(N196.glob("sa_eval_ffn_ent*_s1_sa2.csv"))[0])
    _ntr = lambda nm: int(pd.read_csv(OUTD_ / f"dl9_{nm}_meta.csv").shape[0])
    _sa_tr = _SA1.iloc[0]                                                  # 统计套利 1：训练集（Stutzer 加权）
    _sa2_tr = _SA2.iloc[0]
    _iter = str(_SA2.set.iloc[-1])
    _VQ = pd.read_csv(N196 / "vol_q.csv").set_index("set")
    assert _SA2.set.iloc[1].startswith("train（再乘") and _SA2.set.iloc[3].startswith("val（再乘")
    sections.append(f"""
⟪nn⟫<h2>三（续三）：不交易带网络：用了什么数据、做了哪些假设</h2>
<p>不交易带网络（Imaki 等 2021）的调法跟 WW 带一样——带里不动、出带只调到带边——只是带的宽度和偏向由网络给，不用公式。每个检查点网络看 3 个数：ln(S/K)、剩余期限、vol；输出带的下沿 δ − a 和上沿 δ + b（a、b 可以不一样，所以带可以偏到 δ 一边）。δ 照样是 BS delta，网络不改 δ。结构照官方代码：4 个隐藏层，每层 32 个节点。</p>
{table(["", "两类不交易带网络共同的设定"], [
    ["训练目标", "在一组合约路径上把整个对冲过程跑一遍，最小化“成本均值 + 1.5 × 成本标准差”（成本 = −整份合约对冲后的盈亏；Cao 等 2021），跟评价用的得分是同一个式子。"],
    ["训练时的成本和规则", "跟回测完全一样（手续费、冲击、涨跌停、连续 7 天不成交调回 δ，见第 ⟦setup⟧ 页）。"],
    ["怎么训、怎么挑", "每轮抽 1 万份合约，共 1000 轮；第 200、500、1000 轮在验证集上各算一次损失，挑最低的那一轮。同一设定训 5 个随机种子，输出取平均（叫“集成”）。"],
    ["跟评价数据的关系", "训练、验证用的价格都在 2021 年以前；评价在 2021 年以后起息的真实合约上（第 ⟦method⟧ 页的四组）。"],
], cls="wide small", text_cols=2, widths=[100, 610])}
{table(["名字", "训练用的行情", "份数（训练 / 验证）", "vol 和 δ", "训练时怎么调", "主要假设、已知跟真实的差别"], [
    ["模拟训",
     "风险中性的几何布朗运动（平均只涨无风险利率），从 711 只 2016–2020 年 1 月、2018–2020 年 7 月的真实起息日、起息价、起息 vol 出发；每天的波动 = 前一天收盘后按模拟价格重算的 σ（截在 10%–100%）",
     f"{int(_BC.loc['train'].n):,} / {int(_BC.loc['val'].n):,}",
     "vol 每天按模拟价格重算（跟回测同一个公式），δ 同回测",
     "每 30 分钟可以调：一天 9 个检查点，盘中价用布朗桥插（一天里各段的波动占比按 2016–2020 的 30 分钟线定）",
     f"模拟价格没有真实那种大跳空、连着封板：收盘封涨停的合约日只有 {pct(_LS['call196_sim_train']['up'], 2)}，真实 2016–2018 是 {pct(_LS['call196_dr_train']['up'], 2)}、2021 年以后 {pct(_LS['call172_real']['up'], 2)}；vol 的 99% 分位 {f0(_VQ.loc['call196_sim_train'].p99 * 100)}%，比真实 2016–2018 的 {f0(_VQ.loc['call196_dr_train'].p99 * 100)}% 长，跟 2021 年以后的 {f0(_VQ.loc['call172_real'].p99 * 100)}% 差不多。第 ⟦resml⟧ 页“只在收盘”“每 30 分钟”两行是同一组网络"],
    ["真实训·去漂移",
     "711 只真实收盘价，2016-05 到 2018-12 每月起息；每只股票的日收益整体平移，使平均涨幅等于无风险利率，再给合约加权去掉剩下的趋势（Stutzer 1996；Buehler 等 2022）",
     f"{_ntr('call196_dr_train'):,} / {_ntr('call172_dr_val'):,}",
     "同回测（平移不改变波动）",
     "只在收盘",
     f"每份合约只有一条真实路径；平移以后训练期里一年期合约还是整体跌（加权以前每日对冲的股票腿平均 {sg(_WJ['train']['股票腿前bp'])}bp），靠加权拉回 0。"
     f"统计套利检查：只交易股票的策略在 Stutzer 加权的训练集上还能赚（每份 {sg(_sa_tr.mean_bp, 1)}bp，按合约 t {f1(_sa_tr.t_iid)}），所以再乘一次 Buehler 的权重；第二轮 {sg(_sa2_tr.mean_bp, 1)}bp、t {f1(_sa2_tr.t_iid)}，{'没再加权' if '不变' in _iter else '又加权一次'}；两轮以后同一个策略在训练集上还剩 {sg(_SA2.iloc[1].mean_bp, 1)}bp（t {f1(_SA2.iloc[1].t_iid)}），没去干净。验证集用最后的权重，有效样本只有 {pct(_SA2.iloc[3].ess_ratio)}"],
], cls="wide small", text_cols=6, widths=[62, 160, 52, 90, 104, 236])}
<ul>
<li><b>为什么多用模拟行情</b>：真实行情每份合约只有一条路径、还带着那几年的涨跌趋势，网络容易学成押方向；模拟行情可以生成很多条、平均只涨无风险利率。代价是模拟比真实规整（见上表最后一列）。</li>
<li><b>怎么判断学得合不合理</b>：三条判据——δ 在带里的天 ≥ 50%，带宽跟 WW 带宽的秩相关 ≥ 0.3，带中点偏离 δ ÷ 半宽的中位数不超过 25%（本研究的设定）。结果在第 ⟦resml⟧ 页，带的形状在第 ⟦nngrid⟧、⟦nnpath⟧、⟦nntyp⟧ 页。</li>
</ul>
""")

# ───────────────────────── 网络（第 196 步）：学出来的带 ─────────────────────────
if NN_OK:
    NGR = pd.read_csv(N196 / "grid.csv")
    NPT = pd.read_csv(N196 / "nets_path.csv").set_index("fam")
    NCR = pd.read_csv(N196 / "criteria.csv")
    FAMN = {"c11": "模拟训", "c5": "真实训·去漂移"}

    def _gs(fam, tau=None):
        h = NGR[NGR.fam == fam]
        if tau is not None:
            h = h[np.isclose(h.tau, tau)]
        half, mid = (h.hi - h.lo) / 2, (h.hi + h.lo) / 2
        return dict(half=float(half.median()), mid=float(mid.median()), inb=float(((h.lo <= 1e-9) & (h.hi >= -1e-9)).mean()),
                    above=float((h.lo > 0.1).mean()), below=float((h.hi < -0.1).mean()), ww=float(h.ww.median()),
                    lo=float(h.lo.median()), hi=float(h.hi.median()))
    _G = {f_: _gs(f_) for f_ in FAMN}
    _GT = {(f_, t_): _gs(f_, t_) for f_ in FAMN for t_ in (1.0, 0.5, 1 / 12)}
    _side = lambda g_: ("上方" if g_["above"] > g_["below"] else "下方")
    _look = lambda g_: (f"下沿几乎贴着 δ，带在 δ {'上' if g_['mid'] > 0 else '下'}侧" if min(abs(g_["lo"]), abs(g_["hi"])) < 0.1 else f"带整个在 δ {_side(g_)}")
    sections.append(f"""
⟪nngrid⟫<h2>三（续四）：神经网络学出来的带（一）：人造网格</h2>
{img("nets_grid.png", 640)}
<p class="note">人造状态：vol 35%，剩余 12 / 6 / 1 个月，只改 S/K（网络的输入就是这三个数）。纵轴 = 持股数本身（%，不减 δ）；虚线 = 目标持股 δ，浅橙 = WW γ1000 带（很窄，贴着 δ）；彩色细线 = 每个种子学出来的带的下沿、上沿（昨天持仓取 −10 / +10 时网络给的持仓）。两行纵轴范围不同。下面的数是带边减 δ。</p>
<ul>
""" + "".join(f"""<li><b>「{FAMN[f_]}」</b>：半宽中位数 {f1(_G[f_]['half'])}%（同一批点上 WW 带 {f1(_G[f_]['ww'])}%）；下沿、上沿的中位数分别是 δ {sg(_G[f_]['lo'], 2)}、δ {sg(_G[f_]['hi'], 1)} 个百分点；{pct(_G[f_]['inb'])} 的点上带包住 δ，{pct(max(_G[f_]['above'], _G[f_]['below']))} 的点上带离 δ 超过 0.1 个百分点、整个在 δ {_side(_G[f_])}。{_look(_G[f_])}。剩余 12 / 6 / 1 个月半宽 {f1(_GT[(f_, 1.0)]['half'])}% / {f1(_GT[(f_, 0.5)]['half'])}% / {f1(_GT[(f_, 1 / 12)]['half'])}%。</li>
""" for f_ in FAMN) + """</ul>
""")
    sections.append(f"""
⟪nnpath⟫<h2>三（续五）：神经网络学出来的带（二）：一份真实合约</h2>
<table class="wide"><tr>
<td class="lay" style="width: 545px">{img("nets_path.png", 540)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">同第 ⟦bandpath⟧ 页那份合约；「模拟训」每 30 分钟可以调，「真实训·去漂移」只训了只在收盘的版本，这里也只在收盘调。深色 = δ，浅橙 = WW 带，彩色浅底 = 5 个种子的下沿、上沿各取平均（调完以后持仓落在这里面；5 个种子都不动的范围是它们的交集，更窄），彩色虚线 = 网络收盘时的持仓。纵轴是持股本身（按股数），不是持仓减 δ。</p>
<ul style="font-size: 8.2px">
""" + "".join(f"""<li><b>「{FAMN[f_]}」</b>：δ 在带里的天 {pct(NPT.loc[f_].in_band)}，带的半宽平均 {f1(NPT.loc[f_].half_mean)}%、中点比 δ {('高' if NPT.loc[f_].mid_dev > 0 else '低')} {f1(abs(NPT.loc[f_].mid_dev))} 个百分点；持仓平均比 δ {('多' if NPT.loc[f_].dev_mean > 0 else '少')} {f1(abs(NPT.loc[f_].dev_mean))}%。这一份的总盈亏 {sg(NPT.loc[f_].pnl, 1)}（每日对冲 {sg(NPT.loc[f_].pnl_base, 1)}）。</li>
""" for f_ in FAMN) + """<li>这一份是按"近 1 年那批里收盘封涨停最多"挑的极端合约（S/K 最高 """ + f1(float(np.load(G_EX)["S"].max())) + """ 倍），落在训练很少见到的状态里；一份普通的合约见第 ⟦nntyp⟧ 页，整体见第 ⟦resml⟧ 页。</li>
</ul></td></tr></table>
""")

    # 11-18 用户："你给我现在展现的这个，貌似是那种没见过的……那你是不是展现一些就不说做得好的，就是比较正常一点的……中位数的这种……给出的这个条带"：
    # 加一页，按两族网络带的平均半宽都最接近中位数挑一份（src/final_callnn_typ.py；挑法事先登记在研究日志"call PDF 加一页：网络学出来的带，换一份'普通'的合约"）
    TYP = P3 / "final_callnn_typ"
    TI = json.load(open(TYP / "typ_pick.json"))
    TP = pd.read_csv(TYP / "typ_path.csv").set_index("fam")
    TD = pd.read_csv(TYP / "typ_dist.csv", index_col=0)
    _info = pd.read_csv(ROOT / "data" / "stock_info.csv", dtype={"code": str}).set_index("code")
    _tnm = _info.loc[TI["code"], "name"] if TI["code"] in _info.index else TI["code"]
    _FS = {"c11": "「模拟训」", "c5": "「真实训」"}
    _TD = pd.read_csv(TYP / "typ_path_days.csv", parse_dates=["date"])                       # 含最后一天（到期那天）
    _im = int(_TD.S_K.idxmin())
    _dv5 = _TD["q|c5"] - _TD.delta                                                            # 持仓 − δ（按股数，%）
    _dd5 = _TD["pd|c5"] - _TD["pd|daily"]                                                     # 「真实训」减每日对冲的逐天损益（bp，含成本；11-18 独立核对后改用精确数，原来是按收盘粗算）
    assert abs(_dd5.sum() - (TP.loc["c5"].pnl - TP.loc["c5"].pnl_base)) < 0.01

    def _dr(lab, k, fmt):
        r = TD.loc[k]
        return [lab, fmt(r.p10), fmt(r.p50), fmt(r.p90), f"{fmt(r.pick)}（{pct(r.pick_pct)}）"]

    def _ds(fam):
        lo_, hi_ = TD.loc[f"{fam}_spread_lo"], TD.loc[f"{fam}_spread_hi"]
        return [f"{_FS[fam]}种子之间带边的差：下沿 / 上沿（个百分点）"] + [f"{f1(lo_[c_])} / {f1(hi_[c_])}" for c_ in ("p10", "p50", "p90")] + \
               [f"{f1(lo_.pick)} / {f1(hi_.pick)}（{pct(lo_.pick_pct)} / {pct(hi_.pick_pct)}）"]
    _trows = [_dr("WW 带 γ1000 的半宽（%）", "ww_half", f1)]
    _trows += [_dr(f"{_FS[f_]}带的半宽（%）", f"{f_}_half", f1) for f_ in FAMN]
    _trows += [_dr(f"{_FS[f_]}δ 在带里的天", f"{f_}_inband", pct) for f_ in FAMN]
    _trows += [_dr(f"{_FS[f_]}δ 在带下面的天（带偏在 δ 上方）", f"{f_}_below", pct) for f_ in FAMN]
    _trows += [_dr(f"{_FS[f_]}持仓 − δ（%，按市值，同第 ⟦method⟧ 页）", f"{f_}_dev", f1) for f_ in FAMN]
    _trows += [_ds(f_) for f_ in FAMN]
    _trows += [_dr(f"{_FS['c5']}带缩成一个点的“种子 × 天”", "c5_collapse", pct)]
    _trows += [_dr(f"{_FS['c11']}总盈亏 − 每日对冲（bp，每 30 分钟可以调）", "c11_dpnl", sg), _dr(f"{_FS['c5']}总盈亏 − 每日对冲（bp，只在收盘调）", "c5_dpnl", sg)]
    _ttab = table(["4,266 份合约（每份先在存续期内平均；盈亏是整份合计）", "10%", "中位数", "90%", "这一份（排位）"], _trows, cls="small", widths=[200, 42, 42, 42, 84])

    def _fam_li(f_):
        t_ = TP.loc[f_]
        dp = t_.pnl - t_.pnl_base
        ib = "δ 一天都不在带里" if t_.inband == 0 else f"δ 在带里的天 {pct(t_.inband)}（本研究的判据要 ≥ 50%）"
        if f_ == "c11":
            assert t_.above == 0
            look = (f"下沿贴着 δ、整条带偏在 δ 上方，比 WW 带略宽：半宽平均 {f1(t_.half_mean)}%（这一份 WW 带 {f1(TD.loc['ww_half'].pick)}%），中点比 δ 高 {f1(t_.mid)} 个百分点；"
                    f"δ 在带下面的天 {pct(t_.below)}、在带上面的天没有，{ib}。5 个种子比较一致（下沿、上沿种子之间平均差 {f1(t_.spread_lo)}、{f1(t_.spread_hi)} 个百分点），"
                    f"比一般合约更一致（见表）")
            extra = ""
        else:
            look = (f"带宽得多、整个在 δ 上方：半宽平均 {f1(t_.half_mean)}%，中点比 δ 高 {f1(t_.mid)} 个百分点，{ib}。种子之间很不一致（上沿平均差 {f1(t_.spread_hi)} 个百分点），"
                    f"一部分原因是有 {pct(t_.collapse)} 的“种子 × 天”网络算出来的下沿比上沿还高，带缩成一个点，不管昨天持仓多少都调到这个点"
                    f"（中位数合约 {pct(TD.loc['c5_collapse'].p50)}）；{pct(1 - t_.inter_nonempty)} 的天 5 个种子的带没有交集")
            extra = (f"持仓有 {int(t_.out_lim + t_.out_idle)} 天落到浅底外面：{int(t_.out_lim)} 天涨跌停买卖不进，{int(t_.out_idle)} 天是连续 {FC_MAX_IDLE} 天没调、按规则强制调回 δ"
                     f"（放大图里虚线碰到 δ 的那两下）。")
        why = f"成本差 {f1(t_.d_cost)}bp（正 = 网络省了），其余 {sg(t_.d_hold)}bp 来自持仓跟每日对冲不同（持仓 − δ 平均 {sg(t_.dev, 1)}%，按市值）"
        return (f"<li><b>{_FS[f_]}</b>：{look}。调仓 {f0(t_.ntr)} 天（每日对冲 {f0(t_.ntr_base)} 天）。{extra}这一份比每日对冲{'多' if dp > 0 else '少'}赚 {f0(abs(dp))}bp"
                f"（排位 {pct(TD.loc[f_ + '_dpnl'].pick_pct)}）：{why}。</li>")
    sections.append(f"""
⟪nntyp⟫<h2>三（续六）：神经网络学出来的带（三）：一份普通的合约</h2>
<table class="wide"><tr>
<td class="lay" style="width: 465px">{img("nets_typ.png", 460)}
{_ttab}
<p class="note" style="font-size: 7.2px">排位 = 4,266 份里比这一份小的占多少（一样大的算一半）。种子之间的差 = 每天 5 个种子里最高减最低，再在存续期内平均。持仓 − δ 的口径同第 ⟦method⟧ 页（按市值，占名义本金）。</p></td>
<td class="lay" style="padding-left: 10px"><p class="note" style="font-size: 7.9px"><b>怎么挑的</b>：主口径 711 只 1 月起息 4,266 份里，两族网络带的平均半宽都排在正中间（「模拟训」{pct(TI['r_c11'], 1)}、「真实训·去漂移」{pct(TI['r_c5'], 1)}）的一份。规则在看结果之前定好，不看盈亏。按每天半宽的中位数排，这一份「模拟训」排 {pct(TD.loc['c11_half_med'].pick_pct)}、「真实训」排 {pct(TD.loc['c5_half_med'].pick_pct)}。<br/>
<b>怎么看图</b>：上排是股价 / 行权价；下面每族一排（紫 =「模拟训」，红 =「真实训」），左边整段、右边放大中间 40 个交易日。纵轴是持股本身（按股数）。浅底 = 5 个种子的下沿、上沿各取平均，调完以后持仓一般落在这里面；5 个种子都不动的范围是它们的交集，更窄。细线 = 每个种子自己的下沿、上沿。最后一天到期平仓没画。</p>
<ul style="font-size: 8.3px">
<li><b>这一份</b>：{_tnm}（{TI['code']}）{TI['window']} 年起息。S/K 最高 {f0(TD.loc['sk_max'].pick, 2)} 倍（排位 {pct(TD.loc['sk_max'].pick_pct)}），到期 {f0(TD.loc['sk_end'].pick, 2)} 倍；vol 平均 {f0(TD.loc['vol_mean'].pick)}%（排位 {pct(TD.loc['vol_mean'].pick_pct)}）。每日对冲这一份总盈亏 {sg(TP.loc['c11'].pnl_base)}bp。「模拟训」{'没有一个决策点' if TI['ooc_close'] + TI['ooc_intra'] == 0 else f"有 {TI['ooc_close'] + TI['ooc_intra']} 个决策点"}落在它的训练集没见过的状态里（第 209 步的口径；主口径里碰到过的合约占 {pct(TI['ooc_contract_share'], 1)}）；「真实训」是在真实数据上训的，没有这个口径。</li>
{_fam_li("c11")}
{_fam_li("c5")}
<li>「真实训」这一份多赚，是因为 {_TD.date[_im]:%-m 月 %-d 日}股价跌到最低（{f0(_TD.S_K[_im], 2)} 倍）以后，它按股数平均多拿 {f1(_dv5[_im + 1:].mean())}% 的股票，而股价涨到到期时的 {f0(_TD.S_K.iloc[-1], 2)} 倍：按每天的盈亏差加总（含成本），这以后多赚 {f0(_dd5[_im + 1:].sum())}bp，之前 {sg(_dd5[: _im + 1].sum())}bp。这是方向上碰对了，不是对冲做得好。</li>
<li>对照第 ⟦nnpath⟧ 页那份极端合约：「模拟训」在那里带的半宽平均 {f1(NPT.loc['c11'].half_mean)}%、δ 在带里只有 {pct(NPT.loc['c11'].in_band)} 的天；在普通合约上，它是一条比 WW 带略宽的窄带，下沿贴着 δ、整条偏在 δ 上方（4,266 份的中位数：δ 在带下面的天 {pct(TD.loc['c11_below'].p50)}）。这一页只是描述，不算新检验；整体结果见第 ⟦resml⟧ 页。</li>
</ul></td></tr></table>
""")

    # ── 第 213 步（11-18 用户："在这个模拟的行情下，为什么它会多拿呢？""重训一个证实"）：src/final_callnn_why.py（拆开、反事实）、src/final_callnn_int.py（记上利息重训）──
    INT, WHY = P3 / "final_callnn_int", P3 / "final_callnn_why"
    _ES, _EG = pd.read_csv(INT / "eval_sim.csv"), pd.read_csv(INT / "eval_grid.csv")
    _WP, _WC = pd.read_csv(WHY / "why_parts.csv").set_index("part"), pd.read_csv(WHY / "why_credit.csv")
    _OLD, _NEW, _FIVE = "ntb_cao_s0_c11", "ntb_cao_s0_c11i", [f"ntb_cao_s{k}_c11" for k in range(5)]
    _i3_vals = {int(k): v["loss"] for k, v in json.load(open(INT / f"{_NEW}_hist.json"))["vals"].items()}

    def _i3_e(tg, ver, col, D_=None):
        D_ = _ES if D_ is None else D_
        return float(D_[(D_.tag == tg) & (D_.ver == ver)][col].iloc[0])

    def _i3_g(tg, tau, col="mid_med", D_=None):
        D_ = _EG if D_ is None else D_
        return float(D_[(D_.tag == tg) & np.isclose(D_.tau, tau)][col].iloc[0])
    _i3_bk = {"orig": _WC[(_WC.rule == "每日 delta｜收盘") & (_WC.book == "原口径")].iloc[0], "int": _WC[(_WC.rule == "每日 delta｜收盘") & (_WC.book == "补上利息")].iloc[0]}
    _i3_ep_new, _i3_ep_old = int(_i3_e(_NEW, "收盘", "ep")), int(_i3_e(_OLD, "收盘", "ep"))
    assert _i3_ep_new == min(_i3_vals, key=_i3_vals.get)                              # 按记了利息的验证损失挑的
    _i3_ck = {e_: (pd.read_csv(INT / f"eval_sim_e{e_}.csv"), pd.read_csv(INT / f"eval_grid_e{e_}.csv")) for e_ in sorted(_i3_vals)}      # 补看的其他检查点（没登记）
    _i3_rf = {200: (pd.read_csv(INT / "eval_sim_ref_e200.csv"), pd.read_csv(INT / "eval_grid_ref_e200.csv")), 1000: (pd.read_csv(INT / "eval_sim_ref_e1000.csv"), pd.read_csv(INT / "eval_grid_ref_e1000.csv"))}
    _i3_rf[500] = (_ES, _EG)
    assert _i3_ep_old == 500 and np.isclose(_i3_e(_NEW, "每 30 分钟", "dev", _i3_ck[_i3_ep_new][0]), _i3_e(_NEW, "每 30 分钟", "dev"))
    _i3_dn = [_i3_e(_NEW, "每 30 分钟", "dev", _i3_ck[e_][0]) for e_ in sorted(_i3_ck)]
    _i3_do = [_i3_e(_OLD, "每 30 分钟", "dev", _i3_rf[e_][0]) for e_ in sorted(_i3_ck)]
    _i3_gn = [_i3_g(_NEW, 1.0, D_=_i3_ck[e_][1]) for e_ in sorted(_i3_ck)]
    _i3_go = [_i3_g(_OLD, 1.0, D_=_i3_rf[e_][1]) for e_ in sorted(_i3_ck)]
    _i3_ab = [_i3_g(_NEW, t_, "above", _i3_ck[e_][1]) for e_ in sorted(_i3_ck) for t_ in (1.0, 0.5, 1 / 12)]
    _i3_dev_new = _i3_e(_NEW, "每 30 分钟", "dev")
    _i3_ok = (_i3_dev_new <= 0.4) and (_i3_dev_new < 0.5 * _i3_e(_OLD, "每 30 分钟", "dev")) and (_i3_g(_NEW, 1.0) <= 0.6)
    assert _i3_ok and max(_i3_dn) <= 0.4 and max(_i3_gn) <= 0.6 and max(_i3_ab) == 0          # 登记的读法：证实；补看的检查点也都过
    _i3_WPs = _WP.slope
    assert abs(_i3_WPs.iloc[1:].sum() - _i3_WPs.iloc[0]) < 0.05
    _i3_DS = pd.read_csv(INT / "dev_shares.csv")                              # 按股数的持仓 − δ（11-19 独立核对提的，src/final_callnn_int.dev_shares）
    _i3_dsn = _i3_DS[_i3_DS.tag == _NEW].dev_shares
    assert np.allclose(sorted(_i3_DS[_i3_DS.tag == _NEW].dev_engine), sorted(_i3_dn))
    _i3_NF = pd.read_csv(N196 / "nets_frontier.csv").set_index("rule")       # 真实数据上集成的持仓 − δ（同"机器学习"结果页）
    _i3_qi = _WP.loc["① 没记的期权费利息（−）", [f"q{k + 1}" for k in range(5)]].values.astype(float)
    assert (np.diff(_i3_qi) < 0).all()                                       # 利息这一块随 R 单调变差
    _i3_lo5 = {t_: [_i3_g(tg, t_, "lo_med") for tg in _FIVE] for t_ in (1.0, 0.5)}
    assert _i3_g(_NEW, 1.0, "lo_med") < min(_i3_lo5[1.0]) and _i3_g(_OLD, 1.0, "lo_med") > 0 > _i3_g(_NEW, 1.0, "lo_med")
    _i3_m1 = [_i3_g(tg, 1 / 12) for tg in _FIVE]
    assert min(_i3_m1) <= _i3_g(_NEW, 1 / 12) <= max(_i3_m1)

    def _i3_rng(f_, signed=False):
        v_ = [f_(t_) for t_ in _FIVE]
        return f"{sg(min(v_), 1)}～{sg(max(v_), 1)}" if signed else f"{f0(min(v_), 2)}～{f0(max(v_), 2)}"
    _i3_irows = [["持仓 − δ（%，按市值，同第 ⟦method⟧ 页）：每 30 分钟", f0(_i3_e(_OLD, "每 30 分钟", "dev"), 2), f0(_i3_dev_new, 2), _i3_rng(lambda t_: _i3_e(t_, "每 30 分钟", "dev"))],
              ["　只在收盘", f0(_i3_e(_OLD, "收盘", "dev"), 2), f0(_i3_e(_NEW, "收盘", "dev"), 2), _i3_rng(lambda t_: _i3_e(t_, "收盘", "dev"))]]
    _i3_irows += [[f"网格上带的中点比 δ 高（个百分点）：剩 {m_} 个月" if m_ == 12 else f"　剩 {m_} 个月", f0(_i3_g(_OLD, t_), 2), f0(_i3_g(_NEW, t_), 2), _i3_rng(lambda tg: _i3_g(tg, t_))]
               for m_, t_ in ((12, 1.0), (6, 0.5), (1, 1 / 12))]
    _i3_irows += [[f"网格上带的下沿比 δ 高（个百分点，没登记）：剩 {m_} 个月" if m_ == 12 else f"　剩 {m_} 个月", sg(_i3_g(_OLD, t_, "lo_med"), 2), sg(_i3_g(_NEW, t_, "lo_med"), 2),
                   f"{sg(min(_i3_lo5[t_]), 2)}～{sg(max(_i3_lo5[t_]), 2)}"] for m_, t_ in ((12, 1.0), (6, 0.5))]
    for ec, lab in (("orig", "原口径"), ("int", "补上利息")):
        for ver in ("每 30 分钟", "收盘"):
            _i3_irows.append([f"得分比每日 delta｜收盘（bp），{lab}：{ver}" if ver == "每 30 分钟" else f"　只在收盘", sg(_i3_e(_OLD, ver, f"score_{ec}") - _i3_bk[ec].score, 1),
                           sg(_i3_e(_NEW, ver, f"score_{ec}") - _i3_bk[ec].score, 1), _i3_rng(lambda tg: _i3_e(tg, ver, f"score_{ec}") - _i3_bk[ec].score, signed=True)])
    _i3_itab = table(["模拟验证集（5,483 份）、人造网格", f"原口径训<br/>种子 0<br/>第 {_i3_ep_old} 轮", f"记上利息训<br/>种子 0<br/>第 {_i3_ep_new} 轮", "原口径训<br/>5 个种子"], _i3_irows, cls="small", widths=[205, 62, 62, 70])
    _i3_prow = [[k_.replace("（−）", ""), sg(_WP.loc[k_, "mean"], 1), sg(_i3_WPs[k_], 1), f0(_WP.loc[k_, "x_star_pct"], 2)] for k_ in _WP.index]
    _i3_ptab = table(["每日 delta｜收盘的盈亏拆开", "平均", "对 R 斜率", "要多拿 %"], _i3_prow, cls="small", widths=[118, 38, 44, 44])

    def _i3_wp(k_):
        return f0(_WP.loc[k_, "x_star_pct"], 2)
    sections.append(f"""
⟪nnint⟫<h2>三（续七）：「模拟训」的带为什么偏在 δ 上方：主要是引擎没记期权费利息</h2>
<table class="wide"><tr>
<td class="lay" style="width: 445px">{img("nets_int.png", 440)}
{_i3_itab}
<p class="note" style="font-size: 7.2px">两个种子 0 的初始化、每一轮抽的合约都一样，只差训练时每份合约的盈亏有没有补上期权费利息；各自按自己口径的验证损失挑检查点。5 个种子 = 原来「模拟训」的 5 个，看种子之间本来差多少。网格同第 ⟦nngrid⟧ 页（vol 35%，S/K 0.6～1.6），中点、下沿都取 401 个点的中位数。得分 = 均值 − 1.5 × 标准差。</p></td>
<td class="lay" style="padding-left: 10px">{_i3_ptab}
<p class="note" style="font-size: 7.4px">每日 delta｜收盘在模拟验证集上，整份合约的盈亏对整段涨跌 R（到期价 / 起息价 − 1）回归。平均的单位是 bp；斜率是 R 每高 100 个百分点盈亏变多少 bp；"要多拿" = −斜率 ÷ 100，即固定多拿多少名义本金的股票能把这块斜率抵掉。四块斜率加起来等于总的。这种拆法、"要多拿"和补上利息的算法（按 BS 价，每天 r × Δt × 前一天的期权价值）都是本研究的诊断做法。<br/>
<b>怎么看图</b>：上排是网格上两个种子 0 的带（平值附近放大，持股本身、按股数；浅橙底 = WW 带 γ1000）；左下是每日 delta 按 R 分五组的平均盈亏；中下、右下是均值–标准差图，实线 = 得分跟每日 delta 一样，虚线 = 高 25、50bp。</p>
<ul style="font-size: 7.9px">
<li><b>为什么会多拿</b>：卖出 call 以后，账上的钱（收进的期权费加上对冲赚的钱；按 BS 复制，约等于期权价值）本该生利息，但引擎只给股票仓位记 r = 2% 的资金成本，这块没记，每天少记 r × 期权价值 × Δt。股价涨，期权价值涨，少记的越多：这一项随 R 单调变差（五组 {sg(_i3_qi[0], 0)} 到 {sg(_i3_qi[-1], 0)}bp）。每日 delta 的斜率是 {sg(_i3_WPs.iloc[0], 1)}（R 每高 10 个百分点约少 {f0(-_i3_WPs.iloc[0] / 10)}bp；五组不单调，主要是涨得最多那一组 {sg(_WP.loc['总盈亏', 'q5'], 0)}bp，左下灰柱）。多拿一点股票，股价涨时多赚，能把它抵掉。要多拿的 {_i3_wp('总盈亏')}% 里，单利息一项 {_i3_wp('① 没记的期权费利息（−）')}%；冲击 {_i3_wp('③ 冲击（−）')}%、手续费 {_i3_wp('② 手续费（−）')}%，其余一块反方向 {_i3_wp('④ 其余（记上利息、不算成本）')}%。补上利息以后（深色柱），能抵掉斜率的固定多拿只剩 {f0(_i3_bk['int'].x_star_pct, 2)}%。</li>
<li><b>记上利息重训一个种子</b>（事先定了读法）：持仓 − δ 从 {f0(_i3_e(_OLD, '每 30 分钟', 'dev'), 2)}% 降到 {f0(_i3_dev_new, 2)}%，剩 12 个月的中点从 {f0(_i3_g(_OLD, 1.0), 2)} 降到 {f0(_i3_g(_NEW, 1.0), 2)} 个百分点：事先定的三条（≤ 0.4%、不到原来一半、中点 ≤ 0.6）都过，算<b>证实</b>。剩 12 个月的下沿（没登记）从比 δ 高 {f0(_i3_g(_OLD, 1.0, 'lo_med'), 2)} 变成低 {f0(-_i3_g(_NEW, 1.0, 'lo_med'), 2)}，落到原来 5 个种子外面。补看其他检查点（没登记）：第 {"、".join(str(e_) for e_ in sorted(_i3_ck))} 轮新网络 {"、".join(f0(v_, 2) for v_ in _i3_dn)}%，原来同一轮 {"、".join(f0(v_, 2) for v_ in _i3_do)}%，结论不取决于挑哪一轮。</li>
<li><b>没解释掉的</b>：剩 1 个月时新网络 {f0(_i3_g(_NEW, 1 / 12), 2)} 反而比原来 {f0(_i3_g(_OLD, 1 / 12), 2)} 高，在原来 5 个种子的范围里，没有稳定的差别（利息在到期前本来就小）；还多拿 {f0(min(_i3_dn), 2)}～{f0(max(_i3_dn), 2)}%，比补上利息后能抵掉斜率的 {f0(_i3_bk['int'].x_star_pct, 2)}% 多；0.4% 那条余量小，按股数算（不按市值）三轮是 {f0(_i3_dsn.min(), 2)}～{f0(_i3_dsn.max(), 2)}%，过不了；只有一个新种子。</li>
<li><b>得分</b>：原口径下两个种子 0 比每日 delta 高得差不多；补上利息的口径下新网络高一点，但它本来就是按这个口径训的，不算证据。只在模拟行情里查过，没在真实数据上评价。</li>
<li><b>意思</b>：在人造网格和模拟验证集上，「模拟训」的带偏在 δ 上方（第 ⟦nngrid⟧ 页），主要是在抵引擎账上漏记的利息；模拟行情里股票平均只涨无风险利率，它不是在押方向。但按补上利息的账，原来的网络对 R 的斜率是 {sg(_i3_e(_OLD, '每 30 分钟', 'slope_int'), 1)}bp（每 30 分钟；每日 delta {sg(_i3_bk['int'].slope, 1)}bp），多拿就成了偏多的暴露；真实合约上它的集成也多拿（只在收盘 {f0(_i3_NF.loc['不交易带网络（模拟训）｜收盘', 'nd'], 2)}%、每 30 分钟 {f0(_i3_NF.loc['不交易带网络（模拟训）｜每 30 分钟', 'nd'], 2)}%，第 ⟦resml⟧ 页），这块平均赚多少要看那几年涨跌。「真实训」多拿 {f0(_i3_NF.loc['不交易带网络（真实训·去漂移）｜收盘', 'nd'], 2)}%，这个解释讲不通。引擎要不要统一记上期权费利息（会改所有报告里跟水平有关的数字），待定。只描述，不改推荐。</li>
</ul></td></tr></table>
""")

    # ── 第 210 步（11-18 用户："让它也能学习那些就是没见过行情的"）：src/final_callnn210.py（_c12 = 每批 20% 高波动模拟路径重训「模拟训」）──
    HVD = P3 / "final_callnn210"
    _h2_T = pd.read_csv(HVD / "eval_table.csv").set_index("rule")
    _h2_S = pd.read_csv(HVD / "seeds.csv")
    _h2_G = pd.read_csv(HVD / "grid_summary.csv")
    _h2_C = pd.read_csv(HVD / "coverage.csv")
    _h2_sh = pd.read_csv(HVD / "eval_share.csv").groupby("cover")[["n_days", "ooc_days", "n_intra", "ooc_intra", "n_contracts", "ooc_contracts_any"]].sum()
    _h2_ck = pd.concat([pd.read_csv(HVD / "eval_check.csv"), pd.read_csv(HVD / "eval_table_check.csv")])
    _h2_bc = float(_h2_ck[_h2_ck.check.str.startswith("约束二的额度")].value.iloc[0])
    assert (_h2_ck[~_h2_ck.check.str.startswith("约束二的额度")].value.abs() < 0.01).all() and abs(_h2_bc - 41.51) < 0.01
    _h2_V = {fam: {k: json.load(open((N196 if fam == "c11" else HVD) / f"ntb_cao_s{k}_{fam}_hist.json"))["vals"] for k in range(5)} for fam in ("c11", "c12")}
    _h2_V = {fam: [v_[min(v_, key=lambda e_: v_[e_]["loss"])] for v_ in d_.values()] for fam, d_ in _h2_V.items()}         # 每个种子挑出的检查点（按原验证集损失）
    _h2_vr = lambda fam, c_: f"{f0(min(v_[c_] for v_ in _h2_V[fam]), 1)}～{f0(max(v_[c_] for v_ in _h2_V[fam]), 1)}"
    _h2_mix = []                                                                     # 混合批次的标准差（80% 原 + 20% 高波动，按验证集的均值、标准差合成）
    _h2_ce = []
    for v_ in _h2_V["c12"]:
        _var = 0.8 * v_["sd_bp"] ** 2 + 0.2 * v_["sd_hv_bp"] ** 2 + 0.8 * 0.2 * (v_["mean_hv_bp"] - v_["mean_bp"]) ** 2
        _h2_mix.append(v_["sd_bp"] / np.sqrt(_var))
        _sd = np.sqrt(_var)                                                     # 再算上两类均值差那一项（11-19 独立核对补的）：普通合约均值每高 1bp，整批标准差也变小
        _h2_ce.append(1.5 * 0.8 * v_["sd_bp"] / _sd / (0.8 + 1.5 * 0.16 * (v_["mean_hv_bp"] - v_["mean_bp"]) / _sd))
    _h2_s = lambda st_, fam: float(_h2_S[(_h2_S.set == st_) & (_h2_S.fam == fam)].iloc[0]["mid_sd_med"])
    _h2_hw = lambda st_, fam: float(_h2_S[(_h2_S.set == st_) & (_h2_S.fam == fam)].iloc[0]["half_ens_med"])
    _h2_g = lambda tau, fam, c_="half_mean": float(_h2_G[np.isclose(_h2_G.tau, tau) & (_h2_G.fam == fam)][c_].iloc[0])
    _EXS, _OOS, _INS = "示例合约 002491：≥ 3（登记的）", "711 只 1 月起息：原训练集没见过的收盘状态（没登记）", "711 只 1 月起息：见过的收盘状态，抽 2 万个（没登记）"
    _h2_t = lambda k_, c_: float(_h2_T.loc[k_, c_])
    # 事先定的读法（研究日志"第 210 步评价前补定的读法"）
    _h2_r1 = _h2_s(_EXS, "_c12") <= 0.5 * _h2_s(_EXS, "_c11")
    _h2_r2 = max(max(abs(_h2_g(t_, "c12") - _h2_g(t_, "c11")), abs(_h2_g(t_, "c12", "mid_mean") - _h2_g(t_, "c11", "mid_mean"))) for t_ in (1.0, 0.5, 1 / 12)) <= 0.25
    _h2_r3 = all(_h2_t(f"_c12 集成｜{v_}", "score_d") >= _h2_t(f"_c11 集成｜{v_}", "score_d") - 10 and (_h2_t(f"_c12 集成｜{v_}", "crit1") >= _h2_t(f"_c11 集成｜{v_}", "crit1"))
                 and (_h2_t(f"_c12 集成｜{v_}", "crit2") >= _h2_t(f"_c11 集成｜{v_}", "crit2")) for v_ in ("收盘", "每 30 分钟"))
    assert _h2_r1 and not _h2_r2 and not _h2_r3                                      # 读法：分歧变小，常见状态上的带变了，真实合约上变差
    assert all(_h2_g(t_, "c12", "half_min") > _h2_g(t_, "c11", "half_max") for t_ in (1.0, 0.5)) and _h2_g(1 / 12, "c12", "half_min") < _h2_g(1 / 12, "c11", "half_max")      # 半宽：剩 12、6 个月两族 5 个种子的范围不重叠，剩 1 个月重叠
    assert all(bool(_h2_T.loc[k_, "crit1"]) and bool(_h2_T.loc[k_, "crit2"]) for k_ in _h2_T.index if "集成" in k_)
    assert not _h2_T.c1.any() and not _h2_T.new.any() and not bool(_h2_T.loc["_c12 集成｜收盘", "c2"])
    _h2_oo = {lab: (r_.ooc_days + r_.ooc_intra) / (r_.n_days + r_.n_intra) for lab, r_ in _h2_sh.iterrows()}
    _h2_oc = {lab: int(r_.ooc_contracts_any) for lab, r_ in _h2_sh.iterrows()}
    _O9, _O10 = "原训练集（第 209 步修正版）", "原 + 高波动（折算）"
    _h2_ndr = lambda k_: [_h2_t(k_, f"nd|{g_}") for g_ in ("711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份")]
    _h2_nda = [v_ for k_ in _h2_T.index for v_ in _h2_ndr(k_)]
    _h2_hv = (json.load(open(HVD / "c11_on_hv_val.json")), [v_["loss_hv"] for v_ in _h2_V["c12"]])          # 高波动验证集上的损失：_c11 五个种子（挑出的检查点）、_c12 五个种子
    _h2_hvr = lambda xs_: f"{min(xs_):.4f}～{max(xs_):.4f}"
    _h2_mem = {ver: (T_ := _h2_T[(_h2_T.kind == "成员") & (_h2_T.ver == ver)], T_[T_.fam == "_c11"].score_d.min(), T_[T_.fam == "_c12"].score_d.max())[1:] for ver in ("收盘", "每 30 分钟")}
    assert all(v_[1] < v_[0] for v_ in _h2_mem.values())                            # 重训的每个种子都比原来每个种子低
    assert not any(bool(_h2_T.loc[k_, "c2"]) for k_ in _h2_T.index if k_.endswith("｜收盘")) and bool(_h2_T.loc["_c11 集成｜每 30 分钟", "c2"]) and bool(_h2_T.loc["_c12 集成｜每 30 分钟", "c2"])
    _M12 = [f"ntb_cao_s{k}_c12" for k in range(5)]

    def _h2_rng(c_, ver):
        v_ = [_h2_t(f"{t_}｜{ver}", c_) for t_ in _M12]
        return f"{sg(min(v_), 1)}～{sg(max(v_), 1)}"
    _h2_rows = [["种子分歧（个百分点）：示例合约 S/K ≥ 3（登记的）", f0(_h2_s(_EXS, "_c11"), 2), f0(_h2_s(_EXS, "_c12"), 2)],
                ["　711 只 1 月起息、原训练集没见过的收盘状态（没登记）", f0(_h2_s(_OOS, "_c11"), 2), f0(_h2_s(_OOS, "_c12"), 2)],
                ["　711 只 1 月起息、原训练集见过的收盘状态（没登记）", f0(_h2_s(_INS, "_c11"), 2), f0(_h2_s(_INS, "_c12"), 2)],
                ["带的半宽（个百分点）：711 只 1 月起息、原训练集见过的收盘状态", f0(_h2_hw(_INS, "_c11"), 2), f0(_h2_hw(_INS, "_c12"), 2)]]
    _h2_rows += [[f"　人造网格（vol 35%）剩 {m_} 个月", f0(_h2_g(t_, "c11"), 2), f0(_h2_g(t_, "c12"), 2)] for m_, t_ in ((12, 1.0), (6, 0.5), (1, 1 / 12))]
    _h2_rows += [["碰到没见过状态的决策点（第 209 步的口径）", pct(_h2_oo[_O9], 2), pct(_h2_oo[_O10], 2)],
                 ["　碰到过的合约（2021 年以后四组合约共 43,899 份）", f"{_h2_oc[_O9]:,}", f"{_h2_oc[_O10]:,}"]]
    _h2_atab = table(["状态（种子分歧、半宽都取中位数）", "原来的<br/>_c11", "重训的<br/>_c12"], _h2_rows, cls="small", widths=[262, 50, 50])
    _h2_q = lambda k_, c_, f_: [f_(_h2_t(f"{fm}｜{v_}", c_) if not callable(k_) else k_(f"{fm}｜{v_}")) for v_ in ("收盘", "每 30 分钟") for fm in ("_c11 集成", "_c12 集成")]
    _h2_cost = lambda k_: _h2_t(k_, "fee") + _h2_t(k_, "imp")
    _h2_ins = lambda k_: _h2_t(k_.replace("集成", "集成 + 保险"), "score_d")
    _h2_brows = [["得分差（bp）"] + _h2_q(None, "score_d", lambda v_: sg(v_, 1)),
                 ["平均多赚（bp / 份）"] + _h2_q(None, "gain", lambda v_: sg(v_, 1)),
                 ["对冲误差（标准差，bp）"] + _h2_q(None, "err", f1),
                 ["手续费 + 冲击（bp）"] + _h2_q(_h2_cost, None, f1),
                 ["调仓天数"] + _h2_q(None, "trades", f1),
                 ["持仓 − δ（%）"] + _h2_q(None, "nd", lambda v_: f0(v_, 2)),
                 ["加第 209 步保险后的得分差"] + _h2_q(_h2_ins, None, lambda v_: sg(v_, 1)),
                 ["新判定：711 只三组平均多赚"] + _h2_q(None, "mean711", lambda v_: sg(v_, 1)),
                 ["　60 个起息月最差（额度 −" + f1(_h2_bc) + "）"] + _h2_q(None, "book_worst", lambda v_: sg(v_, 1))]
    _h2_FB = pd.read_csv(N196 / "nets_frontier.csv").set_index("rule").loc["每日 delta（基准）｜收盘"]
    _h2_ndm = [_h2_t(f"{fm}｜{v_}", "nd|711 1 月起息") for v_ in ("收盘", "每 30 分钟") for fm in ("_c11 集成", "_c12 集成")]
    _h2_dsc = {v_: _h2_t(f"_c12 集成｜{v_}", "score_d") - _h2_t(f"_c11 集成｜{v_}", "score_d") for v_ in ("收盘", "每 30 分钟")}
    _h2_btab = table(["711 只 1 月起息<br/>比每日 delta｜收盘", "收盘<br/>原来", "收盘<br/>重训", "30 分钟<br/>原来", "30 分钟<br/>重训"], _h2_brows, cls="small", widths=[118, 36, 36, 40, 40])
    sections.append(f"""
⟪nnhv⟫<h2>三（续八）：「模拟训」加高波动路径重训：极端状态上种子一致了，常见状态上的带变宽，比每日对冲多的得分变少</h2>
<table class="wide"><tr>
<td class="lay" style="width: 430px">{img("nets_hv.png", 410)}
{_h2_atab}
<p class="note" style="font-size: 7.2px">原来的 = 第 ⟦nn⟧ 页的「模拟训」（_c11）；重训的（_c12）只把每批 1 万份合约里的 20% 换成高波动模拟路径，别的都一样。带 = 昨天持仓取 −10 / +10 时网络给的持仓（同第 ⟦nngrid⟧ 页）；种子分歧 = 同一状态上 5 个种子带中点的标准差。"没见过" = 按 ln(S/S0) 每 0.1、剩余期限每 0.25 年、vol 每 10 个百分点分格，训练集这一格的收盘和盘中状态不到 100 个；重训的那列算上高波动那部分（每份被抽到的机会是原来的 0.75 倍，按 0.75 个算）。右表：保险（第 209 步）= 状态落在训练集没见过的格子里时不用网络，改用 WW 带 γ1000。新判定（第 217 步，按带教的目标）= 711 只三组（1 月、7 月、其余月份起息）合起来的平均多赚 > 0，且约束一：四组持仓 − δ 比每日对冲多 ≤ 0.5 个百分点；约束二：60 个起息月里最差的一个 ≥ −{f1(_h2_bc)}bp（每日对冲每份的平均成本）；约束三：四组均值 ≥ 0、6 年里 ≥ 4 年为正。</p></td>
<td class="lay" style="padding-left: 10px">{_h2_btab}
<p class="note" style="font-size: 6.8px">都是 5 个种子的集成；得分 = 均值 − 1.5 × 标准差，判定 1、2 四个集成都过。对冲误差、手续费 + 冲击、调仓天数、持仓 − δ 是方法自己的数（每日对冲 {f0(_h2_FB.err)}、{f1(_h2_FB.cost)}、{f0(_h2_FB.trades)}、{f0(_h2_FB.nd, 2)}%）；约束一用减去每日对冲以后的持仓 − δ（四列 {" / ".join(f0(v_, 2) for v_ in _h2_ndm)}）。保险、新判定见左下。</p>
<ul style="font-size: 7.3px">
<li><b>做了什么</b>（第 210 步，我设计的，不是文献做法）：原来 5 个种子在股价 ≥ 3 倍行权价的日子带差得很大（第 ⟦nnpath⟧ 页的示例合约），那些状态训练时几乎没见过。重训时每批 20% 换成高波动模拟路径（起息前的历史波动放大 1.5 / 2 / 2.5 倍，vol 中位数 {f0(_h2_C.set_index('set').loc['高波动训练集', 'vol_med'] * 100)}%）。S/K ≥ 3 的合约日：原训练集 {pct(_h2_C.set_index('set').loc['原训练集', 'sk_ge3'], 2)}，高波动那部分 {pct(_h2_C.set_index('set').loc['高波动训练集', 'sk_ge3'], 2)}；真实合约上碰到没见过状态的决策点：按原训练集 {pct(_h2_oo[_O9], 2)}，算上高波动那部分 {pct(_h2_oo[_O10], 2)}。</li>
<li><b>事先定的读法</b>：① 种子分歧降到一半以下算变小：{f0(_h2_s(_EXS, '_c11'), 2)} → {f0(_h2_s(_EXS, '_c12'), 2)}，<b>变小</b>（只是种子一致了；高波动验证集上的损失没变好：{_h2_hvr(_h2_hv[1])}，原来 {_h2_hvr([v_['loss_hv'] for v_ in _h2_hv[0].values()])}）。② 人造网格上半宽、中点都变不到 0.25 个百分点算不变：半宽 {f0(_h2_g(1.0, 'c11'), 2)} → {f0(_h2_g(1.0, 'c12'), 2)}（剩 12 个月；12、6 个月两族种子的范围不重叠），<b>变了</b>。③ 得分差低不到 10bp、判定不变差算不变差：{sg(_h2_t('_c11 集成｜收盘', 'score_d'), 1)} → {sg(_h2_t('_c12 集成｜收盘', 'score_d'), 1)}（只在收盘）、{sg(_h2_t('_c11 集成｜每 30 分钟', 'score_d'), 1)} → {sg(_h2_t('_c12 集成｜每 30 分钟', 'score_d'), 1)}（每 30 分钟），<b>变差</b>。按登记读成"高波动路径干扰了主目标"。得分差变少主要来自标准差（只在收盘：平均多赚 {sg(_h2_t('_c12 集成｜收盘', 'gain') - _h2_t('_c11 集成｜收盘', 'gain'), 1)}bp、对冲误差 {sg(_h2_t('_c12 集成｜收盘', 'err') - _h2_t('_c11 集成｜收盘', 'err'), 1)}bp，得分差 {sg(_h2_dsc['收盘'], 1)} ≈ {sg(_h2_t('_c12 集成｜收盘', 'gain') - _h2_t('_c11 集成｜收盘', 'gain'), 1)} − 1.5 × {f1(_h2_t('_c12 集成｜收盘', 'err') - _h2_t('_c11 集成｜收盘', 'err'))}）；重训的每个种子的得分差都低于原来的每个种子（只在收盘 {sg(_h2_mem['收盘'][1], 1)} 对 {sg(_h2_mem['收盘'][0], 1)}，每 30 分钟 {sg(_h2_mem['每 30 分钟'][1], 1)} 对 {sg(_h2_mem['每 30 分钟'][0], 1)}，都是重训的最高对原来的最低）；每 30 分钟版 711 只 1 月起息 6 批里最差的一批反而从 {sg(_h2_t('_c11 集成｜每 30 分钟', 'worst'), 1)} 变成 {sg(_h2_t('_c12 集成｜每 30 分钟', 'worst'), 1)}。</li>
<li><b>为什么带变宽</b>（我的解释，没单独检验）：损失是整批的"成本均值 + 1.5 × 成本标准差"（成本 = −盈亏），高波动合约的标准差（验证集约 {f0(np.mean([v_['sd_hv_bp'] for v_ in _h2_V['c12']]))}bp）比普通的（约 {f0(np.mean([v_['sd_bp'] for v_ in _h2_V['c12']]))}bp）大得多，整批的标准差主要由它们决定。把 80% 普通 + 20% 高波动合成一批算：对普通合约，损失里"怕波动"的系数实际不是 1.5，只算标准差约 {f0(1.5 * np.mean(_h2_mix), 1)}，再算上两类均值不同的影响约 {f0(np.mean(_h2_ce), 2)}，即网络在普通合约上没那么怕波动。这跟少调仓、多担波动一致：原模拟验证集上盈亏均值 +{_h2_vr('c12', 'mean_bp')}bp（高 = 好；原来 +{_h2_vr('c11', 'mean_bp')}），标准差 {_h2_vr('c12', 'sd_bp')}bp（原来 {_h2_vr('c11', 'sd_bp')}）；登记时写过这个担心。</li>
<li><b>保险、新判定</b>：没见过的状态少了，保险让得分差多 {sg(_h2_t('_c12 集成 + 保险｜收盘', 'score_d') - _h2_t('_c12 集成｜收盘', 'score_d'), 1)} / {sg(_h2_t('_c12 集成 + 保险｜每 30 分钟', 'score_d') - _h2_t('_c12 集成｜每 30 分钟', 'score_d'), 1)}bp（只在收盘 / 每 30 分钟；原来 {sg(_h2_t('_c11 集成 + 保险｜收盘', 'score_d') - _h2_t('_c11 集成｜收盘', 'score_d'), 1)} / {sg(_h2_t('_c11 集成 + 保险｜每 30 分钟', 'score_d') - _h2_t('_c11 集成｜每 30 分钟', 'score_d'), 1)}）。两族的集成和每个种子都过不了约束一：四组持仓 − δ 比每日对冲多 {f0(min(_h2_nda), 2)}～{f0(max(_h2_nda), 2)} 个百分点（门槛 0.5 个百分点，原因见第 ⟦nnint⟧ 页）；只在收盘版两族在 60 个起息月里最差的一个都低于额度（集成 {sg(_h2_t('_c11 集成｜收盘', 'book_worst'), 1)}、{sg(_h2_t('_c12 集成｜收盘', 'book_worst'), 1)}），约束二也不过；每 30 分钟的两个集成过约束二。</li>
<li><b>意思</b>：见过以后，极端状态上 5 个种子的带一致了（损失没变好）；但常见状态上的带变宽、调仓变少，真实合约上比每日对冲多的得分变少（少 {f1(-_h2_dsc['收盘'])} / {f1(-_h2_dsc['每 30 分钟'])}bp）；原因可能是上一条说的损失混合，没单独检验。网络只作对照，不进推荐、不计入多重检验，不再往下调。</li>
</ul></td></tr></table>
""")

# ───────────────────────── 第 7–8 页：各方法 ─────────────────────────
def _catname(rname, x):
    if rname.startswith("每 30 分钟调到"):
        return "对照"
    if rname.startswith("每 ") and "天" in rname:
        return "按时间调"
    if rname.startswith("股价容忍带"):
        return "按股价调"
    return {"基准": "基准", "公式带": "不交易带", "回归": "回归", "止损线": "止损线", "大事件": "大事件调回 δ"}[x["cat"]]


def frow(rname, x):
    if rname == DAILY:
        return [show(rname), "基准", "0", "—", "—", "0", "—", f0(x.err), f0(x.fee, 1), f0(x.impact, 1), f0(x.trades), f0(x.nd, 2) + "%", "0", "—"]
    return [show(rname), _catname(rname, x), sg(x.gain, 1), f"{int(x.pos)}/{NY}", sg(x.worst, 1),
            sg(x.dcvar5), sg(x.dcvar5_min), f0(x.err), f0(x.fee, 1), f0(x.impact, 1), f0(x.trades), (f0(x.nd, 2) + "%") if pd.notna(x.nd) else "—", sg(x.score_d, 1), jg(rname)]


FAMORD = ["每日", "每 30 分钟调到", "WW γ", "Zakamouline", "LMKW", "delta 容忍", "固定带宽", "每 ", "股价容忍", "带教的止损线 ", "带教的止损线·回撤版", "WW 带 + 大事件", "Delta-only", "Delta-Vega-Vanna", "Delta-Vega-Gamma", "Hull-White", "Relaxed"]


def _ord(r):
    k = FAMORD.index("WW 带 + 大事件") if (" + " in r and r.startswith("WW γ")) else next((i for i, f_ in enumerate(FAMORD) if r.startswith(f_)), len(FAMORD))      # 11-18：WW 带 + 大事件排在止损线后面
    m = re.search(r"[γηH h](\d+(?:\.\d+)?)", r.split("｜")[0])
    ev = next((i for i, e_ in enumerate(("宏观", "美股", "周末", "财报")) if e_ in r), 9) if k == FAMORD.index("WW 带 + 大事件") else 0      # 11-18 独立核对：跟第 3 页的顺序一致
    return (k, float(m.group(1)) if m else 0.0, 0 if r.endswith("｜收盘") else 1, ev, r)


order = FR.loc[sorted(FR.index, key=_ord)]
H5 = ["方法", "类别", "平均多赚", "为正批次", "最差一批", "最差 5% 合约", "尾部最差一批", "对冲误差", "手续费", "冲击", "调仓天数", "持仓 − δ", "得分差", "判定 1 / 2"]
t1 = [frow(r, x) for r, x in order.iterrows() if x["cat"] in ("基准", "公式带", "止损线", "大事件")]
_KND = H5.index("持仓 − δ")
H5n = [H5[0]] + H5[2:_KND] + H5[_KND + 1:]
_ud = lambda r_: (PX[r_].astype(np.float64) - PX[DAILY].astype(np.float64))
UD = {r_: (float(_ud(r_)[_up].mean()), float(_ud(r_)[_dn].mean())) for r_ in FR.index}
assert abs(UD[A][0] - (UPD["dev_lup"][0] + UPD["dev_oth"][0])) < 25 and abs(UD[A][1] - (UPD["dev_lup"][1] + UPD["dev_oth"][1])) < 25        # 差的是省下的成本、资金差
H5r = H5n[:-2] + ["股价涨的合约", "股价跌的合约"] + H5n[-2:]
_BRH = {"平均多赚": "平均<br/>多赚", "为正批次": "为正<br/>批次", "最差一批": "最差<br/>一批", "最差 5% 合约": "最差 5%<br/>合约", "尾部最差一批": "尾部<br/>最差一批",
        "对冲误差": "对冲<br/>误差", "手续费": "手续<br/>费", "调仓天数": "调仓<br/>天数", "股价涨的合约": "股价涨<br/>的合约", "股价跌的合约": "股价跌<br/>的合约", "判定 1 / 2": "判定<br/>1 / 2"}
H5r = [_BRH.get(c_, c_) for c_ in H5r]
t2 = [(lambda r_, rn: [r_[0]] + r_[2:_KND] + [sg(UD[rn][0], 1), sg(UD[rn][1], 1)] + r_[_KND + 1:])(frow(r, x), r) for r, x in order.iterrows() if x["cat"] == "回归"]
sections.append(f"""
⟪res⟫<h2>四、各方法：收益、尾部和标准差</h2>
<table class="wide"><tr><td class="lay" style="width: 405px">{img("frontier.png", 400)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">711 只 1 月起息、默认成本；空心 = 只在收盘，实心 = 每 30 分钟。纵轴 = 比每日对冲多赚多少；越往上越好，左图越往右尾部越好，右图越往左越稳。{"紫色三角、红色星 = 神经网络（5 个种子的集成），只作对照，见第 ⟦resml⟧ 页。" if NN_OK else ""}</p><p class="note">下表：711 只 1 月起息、默认成本；列的定义见第 ⟦method⟧ 页。按第 ⟦methods⟧ 页的方法顺序排，不按多赚多少排。</p>
</td></tr></table>
{table(H5, t1, cls="wide small", hl=hlrule, text_cols=2)}
""")
# 11-19 用户："放进报告"（第 214a 步 LASSO 带单独一页）：数、断言在 report/lasso214_section.py（只读第 214a 步的输出）；图 = report/lasso214_figs.py（lasso_call.png）。
import sys as _sys
_sys.path.insert(0, str(ROOT / "report"))
import lasso214_section as _L214
INTRA_D = "每 30 分钟调到 delta｜每 30 分钟"
_LD = _L214.data("call", FR, DAILY)
_LI, _LC = _LD["sel"]["盘中"], _LD["sel"]["收盘"]
_lg = {g_["alpha"]: g_ for g_ in _LD["grid"]}
_lpass = [a_ for a_ in _L214.ALPHAS if _lg[a_]["盘中"]["both"]]
assert _lpass == [0.001, 0.002, 0.005, 0.01, 0.02] and not any(_lg[a_]["收盘"]["both"] for a_ in _L214.ALPHAS)          # 下面的文字按这几条写的
assert _LI["alpha"] == 0.002 and _LC["alpha"] == 0.005 and _LI["c1"] and _LI["c2"] and not _LC["c1"] and not _LC["c2"]
assert all(_lg[a_]["收盘"]["early"] < 0 for a_ in _L214.ALPHAS if a_ >= 0.01) and _LI["up"] > 10 * abs(_LI["dn"]) and _LI["dn"] < 0 and _LI["s711"] < 0
_LRF = _LD["ref"]
assert sum(d_ < 0 for d_ in _LC["d4"]) == 3                                                       # "判定 1 没过（三组为负）"
_WW1000 = tuple(w_ / 10 ** (1 / 3) for w_ in _LI["ww100"])                                        # WW 半宽 ∝ γ^(−1/3)，逐点成立，中位数也按这个比例
_LGN = {"711 1 月起息": "711 只 1 月起息", "711 7 月起息": "711 只 7 月起息", "另外 249 只 1 月起息": "另外 249 只", "711 其余月份": "711 只其余月份"}
_lbad = [(_LGN[g_], abs(_LC["slope"][G4.index(g_)]), abs(_LC["slope_base"][G4.index(g_)])) for g_ in _LC["bad_slope"]]
assert [b_[0] for b_ in _lbad] == ["711 只 1 月起息", "711 只其余月份"]
_lj = lambda c1_, c2_: ("过" if c1_ else "没过") + " / " + ("过" if c2_ else "没过")
_l4 = lambda d_: " / ".join(sg(x_, 1) for x_ in d_)
_lb = lambda s_, on: f"<b>{s_}</b>" if on else s_
_LTB = ('<table class="small"><tr><th rowspan="2" style="width: 30px">α</th><th colspan="3">只在收盘</th><th colspan="3">每 30 分钟</th></tr><tr>'
        + '<th style="width: 54px">半宽中位数</th><th style="width: 44px">早期样本</th><th style="width: 48px">2021 年以后</th>' * 2 + "</tr>"
        + "".join("<tr>" + f'<td>{_lb(f"{a_:g}", a_ in (_LI["alpha"], _LC["alpha"]))}</td>'
                  + "".join(f'<td class="n">{_lb(c_, bool(np.isclose(a_, _LD["sel"][v_]["alpha"])))}</td>'
                            for v_ in _L214.VERS for c_ in (_L214.wfmt(_lg[a_][v_]["lo"], _lg[a_][v_]["hi"]) + "%", sg(_lg[a_][v_]["early"], 1), sg(_lg[a_][v_]["d4"][0], 1)))
                  + "</tr>" for a_ in _L214.ALPHAS) + "</table>")
_LS = [[f"LASSO 带 α{_LI['alpha']:g}，每 30 分钟（选出）", _l4(_LI["d4"]), sg(_LI["d711"], 1), sg(_LI["gain"], 1), f0(_LI["err"]), f0(_LI["cost"]), f0(_LI["trades"]), _lj(_LI["c1"], _LI["c2"])],
       [f"LASSO 带 α{_LC['alpha']:g}，只在收盘（选出）", _l4(_LC["d4"]), sg(_LC["d711"], 1), sg(_LC["gain"], 1), f0(_LC["err"]), f0(_LC["cost"]), f0(_LC["trades"]), _lj(_LC["c1"], _LC["c2"])]]
_LS += [[f"参照：{nm_}", _l4(_LRF[r_]["d4"]), sg(_LRF[r_]["d711"], 1), sg(_LRF[r_]["gain"], 1), f0(_LRF[r_]["err"]), f0(FR.loc[r_].cost), f0(FR.loc[r_].trades), _lj(_LRF[r_]["c1"], _LRF[r_]["c2"])]
        for r_, nm_ in ((A, "盘中规则（WW 带 γ1000，每 30 分钟）"), (B, "收盘规则（WW 带 γ1000，只在收盘）"), (INTRA_D, "每 30 分钟调到 δ"))]
assert abs(_LD["base_err"] - ERR_D) < 0.01 and abs(_LD["base_cost"] - r_d.cost) < 0.01 and abs(_LD["base_trades"] - r_d.trades) < 0.01
sections.append(f"""
⟪lasso⟫<h2>四（续）：LASSO 带（Cont–Vuletić 2025）：手续费当惩罚项，解出来是一条只随波动率变宽的带</h2>
<p><b>做法</b>：原文每一步做局部风险最小化，把手续费写成持仓变化的惩罚项（式 20），α 是惩罚的权重。只有股票一种工具时，解是一条不交易带：中心是最小方差的持仓，半宽 = α × 平均费率 ÷（2 × 一步收益的方差），出带调到带边。我们的模型里中心就是 δ、一步方差 = σ²Δt，所以<b>带宽只随当天的 σ 变</b>，不看 gamma 和剩余期限（WW 带看 gamma，第 ⟦band⟧ 页）；每 30 分钟版同一个 α 宽 9 倍。α 取 0.001～1 共 10 档（含原文的 0.01～0.2），在 2018-02 到 2020-12 起息的早期样本上按得分各选一个。</p>
<table class="wide"><tr><td class="lay" style="width: 375px">{img("lasso_call.png", 370)}<p class="note">711 只 1 月起息，2021 年以后，都跟每日对冲（★）比。点线 = 得分跟每日对冲相等；黑圈 = 选出的 α；菱形 = 参照（第 ⟦res⟧ 页的规则）。</p></td>
<td class="lay" style="padding-left: 8px">{_LTB}
<p class="note">得分差，比每日对冲（bp / 份）。早期样本 = 2018-02 到 2020-12 起息（选 α 用）；2021 年以后 = 711 只 1 月起息。半宽中位数 = 早期样本上的中位数（% 名义本金；两条重点规则的 WW γ1000 约 {_L214.wfmt(*_WW1000)}%）。粗体 = 选出的；只在收盘 α = 0.002、0.005 的早期样本是 {sg(_lg[0.002]["收盘"]["early"], 2)}、{sg(_lg[0.005]["收盘"]["early"], 2)}。</p></td></tr></table>
{table(["", "四组得分差", "711 只三组合起来", "平均多赚", "对冲误差", "交易成本", "调仓天数", "判定 1 / 2"], _LS, cls="wide small", text_cols=1, widths=[190, 160, 70, 56, 56, 56, 56, 60])}
<p class="note">四组依次 = 711 只 1 月 / 7 月起息、另外 249 只、711 其余月份，2021 年以后，比每日对冲的得分差；711 只三组合起来 = 711 只的 1 月、7 月起息和其余月份三组合在一起的得分差；平均多赚、对冲误差、交易成本、调仓天数 = 711 只 1 月起息（同第 ⟦res⟧ 页；每日对冲是 0、{f0(ERR_D)}、{f0(r_d.cost)}、{f0(r_d.trades)}）。参照行各自跟每日对冲比，不是跟 LASSO 带比。</p>
<ul>
<li><b>每 30 分钟：两条判定都过</b>。选出 α = {_LI["alpha"]:g}，四组得分差 {_l4(_LI["d4"])}，711 只三组合起来得分差 {sg(_LI["d711"], 1)}（均值 {sg(_LI["m711"], 1)}、标准差 {sg(_LI["s711"], 1)}）。α = {"、".join(f"{a_:g}" for a_ in _lpass)} 都过两条判定。参照行里不设带的"每 30 分钟调到 δ"也有 {_l4(_LRF[INTRA_D]["d4"])}（原因见第 ⟦gain⟧ 页）。多赚的都在股价涨的合约上：711 只三组合起来，涨的 {_LI["n_up"]:,} 份 {sg(_LI["up"], 1)}、跌的 {_LI["n_dn"]:,} 份 {sg(_LI["dn"], 1)}。</li>
<li><b>只在收盘：跟每日对冲几乎一样</b>。选出 α = {_LC["alpha"]:g}，四组 {_l4(_LC["d4"])}，判定 1 没过（三组为负），判定 2 也没过（{"、".join(n_ for n_, _, _ in _lbad)}的剩余 delta 暴露略大：|β| {"、".join(f"{a_:.1f} 对 {b_:.1f}" for _, a_, b_ in _lbad)}）。带很窄（半宽中位数 {_L214.wfmt(_LC["lo"], _LC["hi"])}%），调仓天数 {f0(_LC["trades"])}（每日对冲 {f0(r_d.trades)}）。早期样本上 α ≥ 0.01 都比每日对冲差。</li>
<li><b>没检验的部分</b>：原文用生成模型（VolGAN，要用期权的隐含波动率曲面）定中心；个股没有期权，这里中心用 δ，只检验了带宽的形状。原文用 AIC 选 α，只有一种工具时 AIC 总选最小的，改成按早期样本得分选。冲击不进带宽，评价照默认成本算冲击。</li>
<li><b>两条重点规则不变</b>：第 214 步事先定的，两条判定都过也要先跟带教商量再换。</li>
</ul>
""")
_hw = "Hull-White + WW 带｜每 30 分钟"
sections.append(f"""
⟪resreg⟫<h2>四（续二）：回归</h2>
{table(H5r, t2, cls="wide small", hl=hlrule, text_cols=1, widths=[262] + [None] * (len(H5r) - 2) + [40])}
<p class="note">列同第 ⟦res⟧ 页（没有"类别""持仓 − δ"），加了两列：股价涨 / 跌的合约（合约结束那天的收盘价高于 / 不高于期初价，{int(_up.sum())} / {int(_dn.sum())} 份）各自比每日对冲多赚多少。回归给出带的中心，外面都套 WW γ1000 的带。</p>
<ul>
<li>回归的目标比 BS delta 多拿一点股票（约 0.2 到 1.8 个百分点的 delta，研究日志第 180 步结果），卖出 call 时多拿股票就是偏多：股价涨的合约多赚、跌的合约少赚（例如 {show(_hw)} 涨 {sg(UD[_hw][0], 1)}、跌 {sg(UD[_hw][1], 1)}）。按第 ⟦method⟧ 页的说明，判定 2 在 call 上分不出这一点，所以回归只作对照。</li>
<li>对照：盘中规则涨 {sg(UD[A][0], 1)}、跌 {sg(UD[A][1], 1)}；收盘规则涨 {sg(UD[B][0], 1)}、跌 {sg(UD[B][1], 1)}。盘中规则涨跌两类的差别主要在收盘封涨停的日子上（这些日子的偏离盈亏：涨的合约 {sg(UPD["dev_lup"][0], 1)}、跌的 {sg(UPD["dev_lup"][1], 1)}；其余日子 {sg(UPD["dev_oth"][0], 1)} / {sg(UPD["dev_oth"][1], 1)}）：涨的合约封涨停的天多（平均 {f1(UPD["n_lup"][0])} 天对 {f1(UPD["n_lup"][1])} 天，连着封板的 {f1(UPD["n_lup2"][0])} 天对 {f1(UPD["n_lup2"][1])} 天），每个封涨停日也赚得多。它不是固定多拿股票（持仓 − δ 平均 {f0(r_a.nd, 2)}%）。</li>
</ul>
""")

# ───────────────────────── 网络（第 196 步）：结果 ─────────────────────────
if NN_OK:
    NFR = pd.read_csv(N196 / "nets_frontier.csv").set_index("rule")
    NSC = pd.read_csv(N196 / "nets_scores.csv")
    _ens = [r_ for r_ in ("不交易带网络（模拟训）｜收盘", "不交易带网络（模拟训）｜每 30 分钟", "不交易带网络（真实训·去漂移）｜收盘") if r_ in NFR.index]
    assert abs(NFR.loc["每日 delta（基准）｜收盘"].fee - FR.loc[DAILY].fee) < 0.01 and abs(NFR.loc["每日 delta（基准）｜收盘"].err - FR.loc[DAILY].err) < 0.01   # 同一个基准
    H6 = ["方法", "平均<br/>多赚", "为正<br/>批次", "最差<br/>一批", "最差 5%<br/>合约", "尾部<br/>最差一批", "对冲<br/>误差", "手续<br/>费", "冲击", "调仓<br/>天数", "持仓<br/>− δ", "股价涨<br/>的合约", "股价跌<br/>的合约", "得分差", "判定<br/>1 / 2"]
    t6 = [[show(r_), sg(x.gain, 1), f"{int(x.pos)}/{NY}", sg(x.worst, 1), sg(x.dcvar5), sg(x.dcvar5_min), f0(x.err), f0(x.fee, 1), f0(x.impact, 1), f0(x.trades),
           f0(x.nd, 2) + "%", sg(x.up, 1), sg(x.dn, 1), sg(x.score_d, 1), ("过" if x.crit1 else "否") + " / " + ("过" if x.crit2 else "否")] for r_, x in NFR.loc[_ens].iterrows()]
    rcr = []
    for f_, nm in (("c11", "不交易带网络（模拟训）"), ("c5", "不交易带网络（真实训·去漂移）")):
        h = NCR[NCR.fam == f_]
        if not len(h):
            continue
        rg = lambda c, k=100, nd=1, suf="%": f"{f0(h[c].min() * k, nd)}{suf} 到 {f0(h[c].max() * k, nd)}{suf}"
        rcr.append([nm, f"{len(h)}", rg("half_med"), f"{h.delta_in_band.min():.0%} 到 {h.delta_in_band.max():.0%}", rg("rank_corr_ww", 1, 2, ""), rg("offset_over_half_med", 1, 2, ""),
                    f"{int(h.reasonable.sum())} / {len(h)}"])
    _wwh = float(NCR.ww_half_med.iloc[0])
    _ok_n = int(sum((NFR.loc[r_].crit1 and NFR.loc[r_].crit2) for r_ in _ens))
    _mt = lambda f_, sfx: NFR[NFR.index.str.match(rf'ntb_cao_s\d_{f_}｜{sfx}$')].trades
    _trd = '；'.join(f"{nm_}：集成 {f0(NFR.loc[r_].trades)} 天，种子 {f0(_mt(f_, sfx).min())}–{f0(_mt(f_, sfx).max())} 天" for r_, f_, sfx, nm_ in (
        ('不交易带网络（模拟训）｜收盘', 'c11', '收盘', '「模拟训」只在收盘'), ('不交易带网络（模拟训）｜每 30 分钟', 'c11', '每 30 分钟', '每 30 分钟'), ('不交易带网络（真实训·去漂移）｜收盘', 'c5', '收盘', '「真实训·去漂移」')) if r_ in NFR.index)
    sections.append(f"""
⟪resml⟫<h2>四（续三）：机器学习</h2>
{table(H6, t6, cls="wide small", hl=hlrule, text_cols=1, widths=[222] + [None] * (len(H6) - 2) + [40])}
<p class="note">列同第 ⟦res⟧ 页（不含类别），加了"股价涨 / 跌的合约"两列（同第 ⟦resreg⟧ 页）。网络的名字写的是它在什么行情上训的（第 ⟦nn⟧ 页）；都是 5 个种子的集成：同一状态、同一个昨天持仓下 5 个种子给出的持仓取平均，只要有种子出带平均就会动，所以集成调仓的天数比单个种子多（{_trd}）。「真实训·去漂移」只有"只在收盘"版。三个集成也画在第 ⟦res⟧ 页的图上（紫色三角、红色星）。</p>
<h3>学出来的带合不合理（第 ⟦nn⟧ 页的三条判据）</h3>
{table(["网络（只在收盘的状态）", "种子数", "半宽中位数", "δ 在带里的天", "带宽跟 WW 半宽的秩相关", "带中点偏离 δ ÷ 半宽（中位数）", "合理的种子"], rcr, cls="wide small", text_cols=1, widths=[160, 36, 80, 76, 120, 140, 56])}
<p class="note">每个种子单独算，在 711 只 1 月起息合约存续期每天收盘的状态上，报范围；半宽按股数。同一批日子上 WW γ1000 的半宽中位数是 {f1(_wwh * 100)}%。</p>
<ul>
<li>{_ok_n} / {len(_ens)} 个集成两条判定都过，但它们都比 δ 多拿股票（持仓 − δ {"、".join(f0(NFR.loc[r_].nd, 2) + "%" for r_ in _ens)}，WW γ1000 盘中 / 收盘规则 {f0(r_a.nd, 2)}% / {f0(r_b.nd, 2)}%），多赚集中在股价涨的合约上；按第 ⟦method⟧ 页的说明，判定 2 在 call 上分不出这一点。学出来的带也都不合理（{int(NCR.reasonable.sum())} / {len(NCR)} 个种子）。所以网络只作对照。</li>
<li>「模拟训」每 30 分钟版涨跌两类的差别里，也可能有 WW 盘中规则那种“涨停前买到”的部分（盘中规则：涨的合约 {sg(UD[A][0], 1)}、跌的 {sg(UD[A][1], 1)}，第 ⟦resreg⟧ 页），跟多拿股票的部分没有拆开。</li>
</ul>
""")

# ───────────────────────── 第 9 页：多赚从哪来 ─────────────────────────
_fin = {rr: xp(rr, "按成交时点", "资金成本差") for rr in ("A", "B")}
_fixA, _fixB = xp("A", "固定偏向 × 全程涨跌", "每份合约平均持仓差 × (S_结束 − S_0)"), xp("B", "固定偏向 × 全程涨跌", "每份合约平均持仓差 × (S_结束 − S_0)")
_gu = lambda part: xp("A", "开盘那一笔｜跳空方向", part)
_flat_oth = oth("A", P2) - _gu("高开、没封涨停") - _gu("低开、没封涨停")                  # 平开、没封涨停（很小）
assert abs(_flat_oth) < 0.5, _flat_oth
_aft = lambda q: xp("A", f"涨跌停日｜{q}", "其余日子里：前一天收盘封涨停")
# 11-18 第 207 步（用户："如果要是预测到有一些这种大的什么隔夜的……然后你去把这个敞口抹掉……我主要可能关注一下这个标准差"）：隔夜大跳空的上限检查一页。
# 数字、assert 都在 report/gap207_section.py；图 = report/gap207_figs.py（gap207.png）。
# 11-18 第 208 步：用户"你也不要去开什么上帝视角"——第 207 步的两页撤掉（report/gap207_section.py 留着，结果在研究日志）
sections.append(f"""
⟪gain⟫<h2>五、两条重点规则比每日对冲多赚的钱从哪来</h2>
<div class="box">
<p><b>怎么算</b>：期权那一侧两边完全一样，差别只在股票怎么买卖，所以 <b>多赚 = 偏离盈亏 + 省下的手续费 + 省下的冲击</b>。</p>
<p><b>偏离盈亏</b> = Σ（规则的持仓 − 每日对冲的持仓）× 之后的股价变动。持仓差在股价变动之前就定了，股价变动要是跟之前的涨跌、跳空都无关（不可预测），平均是 0。按持仓差在什么时候产生拆成三块：① <b>前一天收盘留下的持仓差</b> × 当天全天的涨跌；② <b>开盘那一笔调仓</b> × 开盘到收盘的涨跌；③ <b>10:00–14:30 各笔调仓</b> × 调仓那一刻到收盘的涨跌。收盘规则只在收盘调，只有 ①。</p>
</div>
{img("gain_parts.png", 640)}
<p class="note">711 只 1 月起息，bp / 份。另有资金成本差（盘中规则 {sg(_fin["A"], 1)}、收盘规则 {sg(_fin["B"], 1)}）没画。右图把盘中规则的三块按日子拆：当天收盘封涨停的合约日、其余日子（含收盘封跌停 {sg(xp("A", "涨跌停日｜偏离盈亏", "收盘封跌停"), 1)}、只在盘中检查点碰到涨跌停 {sg(xp("A", "涨跌停日｜偏离盈亏", "只在盘中检查点碰到涨跌停"), 1)}）。</p>
<ul>
<li><b>盘中规则 {sg(r_a.gain, 1)}：来自收盘封涨停的日子（{sg(DEV_UP, 1)}，只占 {pct(LUP_SHARE, 1)} 的合约日）</b>。卖方涨了要买：当天开盘、盘中涨的时候盘中规则出带就买到带边（开盘那一笔 {sg(xp("A", f"涨跌停日｜{P2}", "收盘封涨停"), 1)}、盘中各笔 {sg(xp("A", f"涨跌停日｜{P3_}", "收盘封涨停"), 1)}）；收盘封住以后每日对冲买不进。连着封板时，前一天多买的那部分第二天接着涨（前一天收盘留下的持仓差 {sg(xp("A", f"涨跌停日｜{P1}", "收盘封涨停"), 1)}，几乎都在连着封板的日子）。</li>
<li><b>其余日子 {sg(DEV_OTH, 1)}</b>：主要是开盘那一笔（{sg(oth("A", P2), 1)}）和盘中各笔（{sg(oth("A", P3_), 1)}）。高开以后 δ 变大，盘中规则开盘就买到带边，当天回落就比收盘才买的每日对冲亏（高开、没封涨停的日子，开盘那一笔 {sg(_gu("高开、没封涨停"), 1)}）；低开先卖、当天回升也亏（低开、没封涨停 {sg(_gu("低开、没封涨停"), 1)}）。合起来，没封板的日子开盘、盘中早调平均是亏的。其中封涨停后的第二天（当天没再封板）{sg(DEV_AFTER, 1)}，多是开盘那一笔（{sg(_aft(P2), 1)}）；把这部分也算上，跟封涨停有关的净多赚约 {sg(DEV_UP + DEV_AFTER, 1)}。</li>
<li><b>收盘规则 {sg(r_b.gain, 1)}：主要是省下的成本（手续费 {sg(xp("B", "成本和合计", "省下的手续费"), 1)}、冲击 {sg(xp("B", "成本和合计", "省下的冲击"), 1)}）</b>。它只在收盘调、带里不动，持仓跟着 δ 慢半拍：涨了还没买够、跌了还没卖够，平均下来持仓 − δ 差不多是 0。收盘封涨停的日子它也少赚（{sg(xp("B", "涨跌停日｜偏离盈亏", "收盘封涨停"), 1)}），前一天收盘留下的持仓差合计 {sg(xp("B", "按成交时点", P1), 1)}。两条规则都不是固定多拿股票：每份平均多拿 / 少拿的股票 × 起息到结束的涨跌，盘中 {sg(_fixA, 1)}、收盘 {sg(_fixB, 1)}。</li>
<li><b>成交假设和风险</b>：盘中只在 9 个检查点上成交（开盘价、30 分钟线的收盘价），那一刻在涨停价就买不进；冲击按全天日均成交额算。快封板时实际不一定买得到那个价，所以偏乐观。假设涨跌停价也能成交（同时去掉冲击），多赚变成 {sg(FO_A, 1)}，判定 1 不过（四组得分差 {"、".join(sg(SFO.loc[g_], 1) for g_ in SFO.index)}）：好处靠"涨停价买不进"这条规则和跳空以后的短期走势，这两样变了结果就会不一样。</li>
</ul>
""")

# ───────────────────────── 第 10 页：按批次 ─────────────────────────
BP = pd.read_csv(TAB / "batch_parts.csv", dtype={"window": str})
bp = lambda rr, w_, c_: float(BP[(BP.rule == rr) & (BP.window == w_)][c_].iloc[0])
wt = [[NAME[r] + "：多赚"] + [sg(_wg(r, y), 1) for y in YEARS] + [sg(FR.loc[r].gain, 1)] for r in (A, B)]
_best, _worst = max(YEARS, key=lambda y: _wg(A, y)), min(YEARS, key=lambda y: _wg(A, y))
assert (_best, _worst) == ("2024", "2023")
_lu = BW.limup_share
_svB = [bp("B", y, "省下的手续费") + bp("B", y, "省下的冲击") for y in YEARS]
_ints = [bp("A", y, "10:00–14:30 各笔调仓") for y in YEARS if y != _best]
sections.append(f"""
⟪batch⟫<h2>六、按起息批次：每批的多赚拆成同样几块</h2>
{img("batch_parts.png", 540)}
{table(["规则（起息批次）", *[YL[y] for y in YEARS], "平均"], wt, cls="wide small", hl=lambda i, r: "hl" if i < 1 else "hb")}
<p class="note">711 只 1 月起息，bp / 份。上图每批两根柱：左 = 盘中规则，右 = 收盘规则；颜色同第 ⟦gain⟧ 页，黑色短横 = 多赚合计（没画的资金成本差每批不到 0.5）。下图：每批收盘封涨停的合约日占比。</p>
<ul>
<li><b>盘中规则每批都是深色（前一天收盘留下的持仓差）最大</b>（{sg(min(bp("A", y, "前一天收盘留下的持仓差") for y in YEARS), 1)} 到 {sg(max(bp("A", y, "前一天收盘留下的持仓差") for y in YEARS), 1)}），橙色（开盘那一笔）除 2025 年以外都是负的。</li>
<li><b>{_worst} 年那批最少（{sg(_wg(A, _worst), 1)}）</b>：收盘封涨停的合约日只有 {pct(_lu.loc[_worst], 1)}（其余批 {pct(_lu.drop(_worst).min(), 1)} 到 {pct(_lu.drop(_worst).max(), 1)}）；深色 {sg(bp("A", _worst, "前一天收盘留下的持仓差"), 1)} 被橙色 {sg(bp("A", _worst, "开盘那一笔调仓"), 1)} 抵掉。</li>
<li><b>{_best} 年那批最多（{sg(_wg(A, _best), 1)}）</b>：封涨停的合约日 {pct(_lu.loc[_best], 1)}，不算多；多出来的是紫色（盘中各笔）{sg(bp("A", _best, "10:00–14:30 各笔调仓"), 1)}，别的批都在 {sg(min(_ints), 1)} 到 {sg(max(_ints), 1)} 之间，主要是 9 月底那几天（下一页）。</li>
<li><b>收盘规则</b>：省下的成本每批 {sg(min(_svB), 1)} 到 {sg(max(_svB), 1)}；深色在 {_best} 年 {sg(bp("B", _best, "前一天收盘留下的持仓差"), 1)}，所以那一批 {sg(_wg(B, _best), 1)}，其余 5 批为正。后两页一页一批，用同样的几块看是哪些日子赚的亏的。</li>
</ul>
""")

# ───────────────────────── 按市值分组（用户 11-16："补一下那个大盘小盘的"；数据是第 186 步的） ─────────────────────────
D186 = P3 / "final_split186"
_S6 = pd.read_csv(D186 / "split_call_two_way_b12.csv")
_S6 = _S6[_S6.dim == "市值"]
_C6 = pd.read_csv(D186 / "covars_call_two_way_b12.csv").query("dim == '市值'").set_index("group")          # two_way 版的涨跌停天数按 call 自己的存续期算（11-14 更正）
_L6 = pd.read_csv(D186 / "limsplit_call.csv").query("dim == '市值'")
_TP = pd.read_csv(D186 / "test_perm_call.csv").query("dim == '市值'")
_TW = pd.read_csv(D186 / "test_call_two_way_b12.csv").query("dim == '市值'")
_GR = ["小", "中", "大"]
_sp = lambda r_, g_, c_: float(_S6[(_S6.method == r_) & (_S6.group == g_)][c_].iloc[0])
_lp = lambda r_, g_, lim_: float(_L6[(_L6.method == r_) & (_L6.group == g_) & (_L6.lim == lim_)].d_score.iloc[0])
_tq = lambda T_, r_, st_: float(T_[(T_.method == r_) & (T_.stat == st_)].q.iloc[0])
assert int(sum(_sp(A, g_, "n") for g_ in _GR)) == 43899
_ct = [[f"{g_}市值", f0(_C6.loc[g_].fcap_med_yi), f"{int(_sp(A, g_, 'n')):,}", f0(_C6.loc[g_].sigma0 * 100) + "%", f1(_C6.loc[g_].adv20_med_yi), f1(_C6.loc[g_].lim_share_pct) + "%",
        sg(_sp(A, g_, "d_mean"), 1), sg(_sp(A, g_, "d_sd")), sg(_sp(A, g_, "d_score")), pct(_sp(A, g_, "better")), sg(_sp(B, g_, "d_mean"), 1), sg(_sp(B, g_, "d_score"), 1)] for g_ in _GR]
_qB = [_tq(T_, B, st_) for T_ in (_TP, _TW) for st_ in ("d_mean", "d_score")]
sections.append(f"""
⟪cap⟫<h2>六（续）：按市值分组：小盘股、大盘股</h2>
{img("cap.png", 640)}
{table(["市值档", "流通市值中位数（亿元）", "份数", "起息 vol", "起息前成交额中位数（亿元 / 天）", "存续期收盘涨跌停的天数占比", "盘中规则：均值差", "标准差差", "得分差", "比每日对冲好的份数", "收盘规则：均值差", "得分差"], _ct, cls="wide small", text_cols=1)}
<p class="note">2021 年以后起息的全部 {int(sum(_sp(A, g_, "n") for g_ in _GR)):,} 份合约（第 ⟦method⟧ 页的四组合起来），都是相对每日对冲，bp / 份。市值 = 起息前 20 个交易日的平均流通市值（成交额 ÷ 换手率，起息时就知道），在每个起息月里按份数三等分。样本都是深市股票，"大"只是样本里相对大，不等于沪深 300 那种大盘股。只描述，不按市值另定规则。</p>
<ul>
<li><b>盘中规则在小盘股上好处大得多</b>：得分差 {"、".join(sg(_sp(A, g_, "d_score")) for g_ in _GR)}（小、中、大），均值差 {"、".join(sg(_sp(A, g_, "d_mean"), 1) for g_ in _GR)}；三档都比每日对冲好。</li>
<li><b>原因是小盘股碰到涨跌停多</b>：存续期收盘涨跌停的天数占比 {"、".join(f1(_C6.loc[g_].lim_share_pct) + "%" for g_ in _GR)}。右图：存续期碰到过涨跌停的合约 {"、".join(sg(_lp(A, g_, "存续期有涨跌停")) for g_ in _GR)}，没碰到的只有 {"、".join(sg(_lp(A, g_, "没有涨跌停")) for g_ in _GR)}。跟第 ⟦gain⟧ 页一致：好处来自涨停买不进的日子。</li>
<li><b>差别显不显著</b>：按股票整体置换（问"这几年里，分组跟好处有没有关系"），盘中规则各档之间的差别 q = {_tq(_TP, A, "d_score"):.3f}（得分差）、{_tq(_TP, A, "d_mean"):.3f}（均值差）；两向自助法（把"换一段行情会怎样"也算进去，偏保守）q = {_tq(_TW, A, "d_score"):.2f}、{_tq(_TW, A, "d_mean"):.2f}。所以这段样本里小盘好处大是确定的，换一个时期是不是还一样证据不够。</li>
<li><b>收盘规则</b>三档都只差几 bp（得分差 {"、".join(sg(_sp(B, g_, "d_score"), 1) for g_ in _GR)}），各档之间没有显著差别（q {min(_qB):.2f} 到 {max(_qB):.2f}）。</li>
</ul>
""")

# ───────────────────────── 第 11、12 页：最好、最差的一批 ─────────────────────────
EV = pd.read_csv(GC / "year_events.csv").drop_duplicates("date").set_index("date")
YR = {w_: pd.read_csv(GC / f"year_{w_}.csv", parse_dates=["date"]).set_index("date") for w_ in ("2024", "2023")}
YRA = {w_: r_[r_.alive >= 100] for w_, r_ in YR.items()}                 # 只用来说 S/S0：到期那几天只剩停过牌的几份（同图）
_ye = lambda d_, c_: float(EV.loc[d_][c_])


def _evs(d_):
    e = EV.loc[d_]
    t = [f"{'高开' if e.gap > 0 else '低开'} {abs(e.gap):.1f}%"] if abs(e.gap) >= 1 else []
    t += [f"开盘到收盘{'涨' if e.o2c > 0 else '跌'} {abs(e.o2c):.1f}%"]
    if e.limup >= 0.05:
        t += [f"{e.limup:.0%} 的合约收盘封涨停"]
    return "，".join(t)


def _yp(w_, c_, a_=None, b_=None):
    r = YR[w_]
    if a_:
        r = r[(r.index >= a_) & (r.index <= b_)]
    return float(r[c_].sum())


def _eq(rr, w_):
    if rr == "A":
        s = f"{sg(_wg(A, w_), 1)} = 前一天持仓差 {sg(bp('A', w_, '前一天收盘留下的持仓差'), 1)} + 开盘那一笔 {sg(bp('A', w_, '开盘那一笔调仓'), 1)} + 盘中各笔 {sg(bp('A', w_, '10:00–14:30 各笔调仓'), 1)}"
        rest = _wg(A, w_) - sum(bp("A", w_, k_) for k_ in ("前一天收盘留下的持仓差", "开盘那一笔调仓", "10:00–14:30 各笔调仓"))
    else:
        s = f"{sg(_wg(B, w_), 1)} = 前一天持仓差 {sg(bp('B', w_, '前一天收盘留下的持仓差'), 1)}"
        rest = _wg(B, w_) - bp("B", w_, "前一天收盘留下的持仓差")
    return (s + f" + 省下的成本等 {sg(rest, 1)}").replace("+ −", "− ")


for w_ in ("2024", "2023"):
    assert abs(YR[w_].gA.sum() - _wg(A, w_)) < 0.05 and abs(YR[w_].gB.sum() - _wg(B, w_)) < 0.05
    for k_, c_ in (("c", "前一天收盘留下的持仓差"), ("o", "开盘那一笔调仓"), ("i", "10:00–14:30 各笔调仓")):
        assert abs(YR[w_][k_].sum() - bp("A", w_, c_)) < 0.05, (w_, k_)
_d1, _d2, _d3 = "2024-09-30", "2024-10-08", "2024-01-22"
_rally = _yp("2024", "gA", "2024-09-24", "2024-10-08")
_mid24 = YRA["2024"][(YRA["2024"].index >= "2024-03-01") & (YRA["2024"].index <= "2024-09-20")].x50
_nolu = lambda d_, c_: _ye(d_, c_) - _ye(d_, c_ + "_lu")                  # 当天没封涨停的那些合约
_bJF, _bR, _bAfter = _yp("2024", "gB", "2024-01-01", "2024-02-29"), _yp("2024", "gB", "2024-09-24", "2024-10-08"), _yp("2024", "gB", "2024-10-09", "2026-12-31")
sections.append(f"""
⟪y2024⟫<h2>七、2024 年那批（2024-01-02 起息）：盘中规则多赚得最多，收盘规则亏得最多</h2>
{img("year_2024.png", 600)}
<p class="note">711 只，每只一份。上图：当天还活着的合约 S/S0 的中位数和四分位，当天收盘封涨停的份数占比（右轴）。下图：两条规则每份的累计多赚（粗线，最后一天就是上一页的数），细线是盘中规则按第 ⟦gain⟧ 页拆的三块。标注的涨跌是当天还活着的合约的平均。</p>
<ul>
<li><b>行情</b>：1–2 月连续大跌，2 月初 S/S0 中位数跌到 {YRA["2024"].x50.min():.2f}；3–9 月在 {_mid24.min():.2f} 到 {_mid24.max():.2f} 之间；9 月 24 日以后大涨，09-30、10-08 两天都有两成多的合约收盘封涨停。</li>
<li><b>盘中规则 {_eq("A", "2024")}</b>。09-24 到 10-08 这 6 个交易日合计 {sg(_rally, 1)}，其中 09-30 一天 {sg(_ye(_d1, "gA"), 1)}（{_evs(_d1)}）。这一天主要是<b>当天大涨、盘中早买比收盘买便宜</b>：盘中规则开盘、盘中出带就买到带边（开盘那一笔 {sg(_ye(_d1, "o"), 1)}、盘中各笔 {sg(_ye(_d1, "i"), 1)}）。当天收盘封涨停的那些合约只占 {sg(_ye(_d1, "gA_lu"), 1)}，没封的占 {sg(_nolu(_d1, "gA"), 1)}（没封的合约每日对冲收盘也能买进，只是买得贵）。去掉 09-30，全年只剩 {sg(_wg(A, "2024") - _ye(_d1, "gA"), 1)}。</li>
<li><b>10-08（国庆后第一天）{sg(_ye(_d2, "gA"), 1)}</b>：{_evs(_d2)}。前一天封涨停、盘中规则多买的那部分赶上高开（前一天持仓差 {sg(_ye(_d2, "c"), 1)}），但开盘又按高开以后的 δ 买到带边、当天回落（开盘那一笔 {sg(_ye(_d2, "o"), 1)}），两头抵掉；当天净亏主要是盘中各笔 {sg(_ye(_d2, "i"), 1)}。</li>
<li><b>1 月的连续下跌</b>：卖方跌了要卖，盘中跌的时候先卖、收盘前又跌，盘中各笔 1 月 {sg(_yp("2024", "i", "2024-01-01", "2024-01-31"), 1)}（01-22 一天 {sg(_ye(_d3, "i"), 1)}，{_evs(_d3)}）。</li>
<li><b>收盘规则 {_eq("B", "2024")}</b>：带里不动、持仓跟着 δ 慢半拍，大跌、大涨都吃亏：1–2 月连续下跌时跌了还没卖够，{sg(_bJF, 1)}；09-24 到 10-08 大涨时涨了还没买够，{sg(_bR, 1)}（09-30 {sg(_ye(_d1, "gB"), 1)}、10-08 {sg(_ye(_d2, "gB"), 1)}）；之后到期前赚回 {sg(_bAfter, 1)}。</li>
<li><b>结论</b>：盘中规则这一批靠 9 月底的大涨（09-30 一天占一半），收盘规则在大跌、大涨时都落后 δ；这样的行情不是每年都有。</li>
</ul>
""")
_d4 = "2023-08-28"
_x23 = YRA["2023"].x50
sections.append(f"""
⟪y2023⟫<h2>八、2023 年那批（2023-01-03 起息）：盘中规则唯一亏的一批</h2>
{img("year_2023.png", 530)}
<p class="note">图的画法同上一页。</p>
<ul>
<li><b>行情</b>：S/S0 中位数全年在 {_x23.min():.2f} 到 {_x23.max():.2f} 之间，横着走；收盘封涨停的合约日只有 {pct(_lu.loc["2023"], 1)}。</li>
<li><b>盘中规则 {_eq("A", "2023")}</b>。前一天持仓差是全年慢慢攒起来的；开盘那一笔 {sg(bp("A", "2023", "开盘那一笔调仓"), 1)} 里 {sg(_ye(_d4, "o"), 1)} 是 08-28 一天。</li>
<li><b>08-28 一天 {sg(_ye(_d4, "gA"), 1)}</b>（印花税减半后第一个交易日）：{_evs(_d4)}。开盘按高开以后的 δ 买到带边（开盘那一笔 {sg(_ye(_d4, "o"), 1)}），当天回落，比收盘才买的每日对冲贵。去掉这一天，这一批 {sg(_wg(A, "2023") - _ye(_d4, "gA"), 1)}。</li>
<li><b>收盘规则 {_eq("B", "2023")}</b>：不在开盘调，08-28 只有 {sg(_ye(_d4, "gB"), 1)}。</li>
</ul>
<div class="box"><p><b>小结：事后看，盘中规则在哪些情形赚、哪些情形亏</b>（这些情形都是事后才知道的，只用来解释，不能拿来事先切换规则）</p><ul>
<li><b>赚得多</b>：收盘封涨停多、尤其连着封板的合约（前一天多买的那部分第二天接着涨）；大涨当天盘中早买也赚（2024-09-30）。</li>
<li><b>亏</b>：跳空以后当天往回走的日子（2023-08-28、2024-10-08）：开盘按跳空以后的 δ 买进，回落就亏；封涨停少的批次，这部分亏损抵掉大部分好处（2023 年 {sg(_wg(A, "2023"), 1)}）。好处跟"涨停价买不进"绑在一起，假设涨跌停价也能成交就没有了（第 ⟦gain⟧ 页）。</li>
<li><b>收盘规则</b>的多赚主要是省下的手续费，{NY} 批里最差 {sg(min(_wg(B, y) for y in YEARS), 1)}（2024 年那批，大跌、大涨时持仓都落后 δ）。</li>
</ul><p class="note">AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成。</p></div>
""")


# ───────────────────────── 排版（同 build_sb30b.py） ─────────────────────────
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

_PG = {}
for _i, _s in enumerate(sections):
    for _k in re.findall(r"⟪(\w+)⟫", _s):
        _PG[_k] = _i + 1


def _fill(t):
    t = re.sub(r"⟪\w+⟫", "", t)
    for _k in set(re.findall(r"⟦(\w+)⟧", t)):
        assert _k in _PG, _k
        t = t.replace(f"⟦{_k}⟧", str(_PG[_k]))
    return t


_ANC = [re.findall(r"⟪(\w+)⟫", s_)[0] for s_ in sections]
sections = [_fill(s) for s in sections]
sections = [s.replace("−", "-") for s in sections]                       # 冬青黑体没有 U+2212
UPF = {1: 1.08, 2: 1.16, 3: 1.25, 4: 1.4, 5: 1.6}
UP = {"cover": 0, "setup": 2, "methods": 2, "method": 0, "band": 1, "bandpath": 3, "reg": 4, "res": 0, "resreg": 3, "nn": 4, "nngrid": 2, "nnpath": 4, "nntyp": 0, "nnint": 0, "nnhv": 0, "resml": 3, "gain": 0, "batch": 1, "cap": 2, "y2024": 0, "y2023": 0}      # 11-16 scratchpad c30/tune.py：排不下就降一档
if os.environ.get("C30_UP"):
    UP = json.loads(os.environ["C30_UP"])
for _lv, _f in UPF.items():
    CSS += (f"\n.up{_lv} {{font-size: {9.6 * _f:.2f}px;}}\n.up{_lv} td, .up{_lv} th {{font-size: {8.6 * _f:.2f}px;}}\n.up{_lv} .note {{font-size: {8.3 * _f:.2f}px;}}\n"
            f".up{_lv} table.small th, .up{_lv} table.small td {{font-size: {7.4 * _f:.2f}px;}}\n.up{_lv} table.mid th, .up{_lv} table.mid td {{font-size: {8 * _f:.2f}px;}}\n")


def _up(t, lv):
    if not lv:
        return t
    t = re.sub(r"font-size:\s*([\d.]+)px", lambda m_: f"font-size: {float(m_.group(1)) * UPF[lv]:.2f}px", t)
    return f'<div class="up{lv}">{t}</div>'


sections = [_up(s_, UP.get(a_, 0)) for s_, a_ in zip(sections, _ANC)]


def subset_ttf(src, dst, text):
    f = TTFont(str(src), fontNumber=0) if str(src).lower().endswith(".ttc") else TTFont(str(src))
    opt = ftsub.Options()
    opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.desubroutinize = True; opt.layout_features = []
    sub = ftsub.Subsetter(options=opt)
    sub.populate(text=text)
    sub.subset(f)
    if "CFF " in f:
        order_, gs = f.getGlyphOrder(), f.getGlyphSet()
        glyf = newTable("glyf"); glyf.glyphOrder = order_; glyf.glyphs = {}
        for name in order_:
            pen = TTGlyphPen(gs)
            gs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
            glyf.glyphs[name] = pen.glyph()
        f["loca"] = newTable("loca"); f["glyf"] = glyf
        maxp = newTable("maxp"); maxp.tableVersion = 0x00010000
        for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
            setattr(maxp, k, 0)
        maxp.maxZones = 1
        f["maxp"] = maxp
        f["head"].glyphDataFormat = 0
        post = f["post"]; post.formatType = 2.0; post.extraNames = []; post.mapping = {}; post.glyphOrder = order_
        for t_ in ("CFF ", "VORG"):
            if t_ in f:
                del f[t_]
        f.sfntVersion = "\000\001\000\000"
    f.save(str(dst))


SUBDIR = Path(tempfile.gettempdir()) / "call30c_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT = "卖出个股欧式 call 的对冲，每 30 分钟可以调一次 · 711 只深市个股 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 只跟每日对冲比"
chars = "".join(sorted(set("".join(sections) + FOOT + "0123456789+-.,%（）()/ ")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
arch = pymupdf.Archive(str(FIG))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "call30c_tmp.pdf"
writer = pymupdf.DocumentWriter(str(tmp))
overflow = []
for k, html in enumerate(sections):
    story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
    more, n = 1, 0
    while more:
        if n > 3:
            raise RuntimeError(f"第 {k + 1} 节排不下")
        dev = writer.begin_page(PAGE)
        more, _ = story.place(WHERE)
        story.draw(dev)
        writer.end_page()
        n += 1
    if n > 1:
        overflow.append((k + 1, _ANC[k], n))
writer.close()
doc = pymupdf.open(str(tmp))
font = pymupdf.Font(fontfile=str(SUBDIR / "zh-regular.ttf"))
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((34, PAGE.height - 14), FOOT, font=font, fontsize=7.5)
    tw.append((PAGE.width - 60, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "call30c_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
import shutil
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "overflow sections:", overflow, f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
