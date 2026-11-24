"""卖出个股雪球的对冲，每 30 分钟可以调一次：照 report/exports/卖出个股雪球对冲规则研究.pdf（11-05 版，report/build_snowball_report.py）的版式重排。
用户 11-13："只需要跟benchmark比"、要前沿、"用 11-05 那份"、"还有机器学习你怎么不放进去呢"、"不是让你按照这个来吗"。
数字读 outputs/report_sb30/tables（S122_MODEL=lv S122_CAP=1 python -m src.final_report30 main / costs / greeks / nolim / tables），
图读 outputs/report_sb30/figs（report/sb30b_figs.py）。跟 11-05 版不同的地方都在正文写明。
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_sb30b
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
RS = ROOT / "outputs" / "report_sb30"
TAB, FIG = RS / "tables", RS / "figs"
P30 = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_report30"
OUTFILE = ROOT / "report" / "exports" / "卖出个股雪球对冲_每30分钟.pdf"
DAILY = "每日 delta（基准）｜收盘"
A, B = "WW γ100｜每 30 分钟", "WW γ1000｜收盘"                          # 11-14 用户"换一下目前的规则a和规则b的说法吧，重新选两个规则重点推荐"：A = 盘中推荐（原来是 WW γ1000｜每 30 分钟），B = 收盘推荐
LMI, LMC = "LMKW η1000｜每 30 分钟", "LMKW η1000｜收盘"
INTRA_D = "每 30 分钟调到 delta｜每 30 分钟"
LMK30 = "LMKW η1000｜每 30 分钟"
NAME = {A: "盘中推荐：WW 带 γ100，每 30 分钟可以调", B: "收盘推荐：WW 带 γ1000，只在收盘调", DAILY: "每日对冲（基准）",
        LMI: "LMKW 带 η1000 + 有限速度，每 30 分钟可以调", LMC: "LMKW 带 η1000 + 有限速度，只在收盘调"}
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
GL = {"711 1 月起息": "711 只 · 1 月起息", "711 7 月起息": "711 只 · 7 月起息", "另外 249 只 1 月起息": "另外 249 只 · 1 月起息", "711 其余月份": "711 只 · 其余月份起息"}
MAIN = G4[0]
CATS = ["第 1 个月敲出", "第 2–3 个月敲出", "第 4–6 个月敲出", "第 7–12 个月敲出", "敲入后敲出", "到期：没敲入也没敲出", "到期：敲入后没敲出", "数据结束时还没了结"]
CS = ["第 1 月敲出", "第 2–3 月", "第 4–6 月", "第 7–12 月", "敲入后敲出", "到期未敲入", "到期已敲入", "未了结"]
YEARS = ["2021", "2022", "2023", "2024", "2025", "last1y"]
YL = {y: ("近 1 年" if y == "last1y" else y) for y in YEARS}
NY = len(YEARS)
ALL = "全部（2021–近1年）"                                                # 数据表里的键（gain_decomp.csv），不是显示用的
if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"


def rd(name, **k):
    return pd.read_csv(TAB / name, **k)


def daily_rebal(name):
    """每期都调到目标、没有不交易带的方法：前馈、LSTM、DDPG，不加 WW 带的回归和 HedgeNet。11-14 用户："把这里面那种就是每天调仓的去掉，比如前馈啊，
    比如什么回归的每天调仓版本"，并选了"全部不带带的都去"（两个基准保留）。同 report/sb30b_figs.py、report/report30_figs.py。"""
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


FR = rd("frontier_主口径.csv").set_index("rule")
DROPPED = [r for r in FR.index if daily_rebal(r)]
assert len(DROPPED) == 25, DROPPED                                      # 10 个回归、3 个 HedgeNet、7 个前馈、1 个 LSTM、4 个 DDPG（11-14 数过）
FR = FR[~FR.index.map(daily_rebal)]
DROPPED_VOL = [r for r in FR.index if dropped_net(r)]
assert sorted(DROPPED_VOL) == sorted(["不交易带 _v2 集成｜收盘", "不交易带 _v2 集成｜每 30 分钟", "不交易带 _v10 集成｜收盘", "不交易带 _v10 集成｜每 30 分钟",
                                      "不交易带 _ft 种子 0｜收盘", "不交易带 _ft 种子 1｜收盘",
                                      "不交易带 _v7 集成｜收盘", "不交易带 _v8r 集成｜收盘",
                                      "不交易带 _v6 集成｜收盘", "不交易带 _v6 集成｜每 30 分钟"]), DROPPED_VOL        # 11-15：加上期限结构 vol、多种曲面两族；11-16：分块重抽样（_v6）
FR = FR[~FR.index.map(dropped_net)]                                  # 11-14：训练时 vol 不按天更新的两族不放；11-15：期限结构 vol、多种曲面两族也不放

# 11-17 用户："你就把这个规则放在那表里头，跟其他的那些规则一起对比就行了"：带教的止损线（第 199、200 步，早期样本选出的 L + 带教的 −5%）进结果表和前沿图；
# 11-17 第 204 步（改登记 22:45）：用户"你去看看雪球有没有还不错的"，L 网格往下扩到 0⁺、0.1～1bp，跟 2～500bp 合起来按早期样本选（选出的不变）；整条线 2021 年以后的结论写在方法表那一行（_S204）
# 数字由 src/final_stop_tab.py 按本表的口径算（同一批合约、同样的列），逐份损益跟第 199、200 步存下的一致（脚本里断言）
STOPF = ROOT / "outputs" / "report_stop202"
_FS = pd.read_csv(STOPF / "frontier_stop_sb.csv").set_index("rule")
# 11-18 第 208 步（用户："你不要对比那个只损或者只赢的，没有任何意义。你就是挑几个好的那个只赢只损的组合进去就行了……根据一些那种什么大事件……把它那个什么敞口调掉……在那个 WW 条带之上……加这么一条规则，然后你去对比一下"）：
# 结果表和前沿图不再放只止损的 6 行（_FS 只留给第 ⟪stopL⟫ 页用），改放止盈 + 止损（第 206 步早期样本每个频率前 2 名）和 WW 带 + 大事件前调回 δ（第 189 步）；数字由 src/final_tab208.py 算（逐份跟原来那几步对过）
_FX = pd.read_csv(STOPF / "frontier_extra_sb.csv").set_index("rule")
FR = pd.concat([FR, _FX[[c_ for c_ in FR.columns if c_ in _FX.columns]]])
assert FR.index.is_unique and int((FR["cat"] == "止损线").sum()) == 0 and int((FR["cat"] == "止盈止损").sum()) == 4 and int((FR["cat"] == "大事件").sum()) == 8


def _s204():
    """第 204 步：止损线整条 L 线（0⁺～500bp，累计版、回撤版 × 两个频率）在 2021 年以后 711 只 1 月起息的得分差（比每日对冲）。"""
    p3_ = ROOT / "outputs" / "stocks" / "grid711" / "p3"
    t_ = pd.concat([pd.read_csv(p3_ / f"final_stop{s_}" / "table_sb.csv") for s_ in ("199", "200", "204")])
    t_ = t_[(t_.group == "711 1 月起息") & t_.rule.str.contains("止损")].drop_duplicates("rule")
    assert len(t_) == 52, len(t_)                                            # 13 个 L × 2 种 × 2 个频率
    npos = int((t_.d_score > 0).sum())
    if npos == 0:
        return f"。整条线 {len(t_)} 条在 711 只 1 月起息上都不如每日对冲（得分低 {-t_.d_score.max():.0f}～{-t_.d_score.min():.0f}）"
    return f"。整条线 {len(t_)} 条在 711 只 1 月起息上有 {npos} 条得分比每日对冲高（{t_.d_score.max():+.0f}）"


_S204 = _s204()                                                          # 现在只作检查（52 条都不如每日对冲）；整条线的页见 ⟪stopL⟫ 那一节
FF = rd("frontier_只算手续费.csv")
LAST = rd("last1y_主口径.csv").set_index("rule")
ST = rd("settings.csv")
ATT = rd("attribution.csv")
DEC = rd("gain_decomp.csv")
RVD = rd("rv_daily_decomp.csv")
RA = rd("rule_attrib.csv").set_index("rule")
LT = rd("legs_by_outcome.csv")
LBY = rd("legs_by_year.csv", dtype={"window": str}).set_index("window")
LIQ = rd("liquidity.csv")
LC = rd("limitcost.csv")
DS4 = rd("dscore_4.csv").set_index("mid")
WIN = rd("windows_主口径.csv", dtype={"window": str})
EX = rd("example.csv", dtype={"code": str, "window": str}).iloc[0]
CRN = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_nn179" / "criteria_ns.csv")
CT = pd.read_csv(P30 / "contracts.csv", dtype={"window": str})
PX = dict(np.load(P30 / "pnl.npz"))
PX.update(dict(np.load(STOPF / "stop_pnl_sb.npz")))
PX.update(dict(np.load(STOPF / "extra_pnl_sb.npz")))                 # 11-18 第 208 步：止盈 + 止损、大事件，合约顺序同上（src/final_tab208.py 断言过）                  # 11-17：带教的止损线，合约顺序同上（src/final_stop_tab.py 断言过）
_m = (CT.grp == MAIN).values
_up, _dn = _m & (CT.own.values > 0), _m & (CT.own.values <= 0)
SC = pd.read_csv(P30 / "scores.csv")
SL = SC[SC.group == MAIN].set_index("mid").slope


def sg(v, nd=0):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{float(v):+.{nd}f}".replace("-", "−")
    return "0" if float(v) == 0 else s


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


def st(setting, scen, rule, col):
    r = ST[(ST.setting == setting) & (ST.scenario == scen) & (ST.rule == rule)]
    return r.iloc[0][col]


def att(group, col):
    return ATT[ATT.group == group].iloc[0][col]


def dec(rule, group, col):
    return DEC[(DEC.rule == rule) & (DEC.group == group)].iloc[0][col]


def leg(cat, col, g=MAIN):
    r = LT[(LT.group == g) & (LT.cat == cat)]
    return r.iloc[0][col] if len(r) else np.nan


def lc(rule, g=MAIN):
    return LC[(LC.rule == rule) & (LC.group == g)].iloc[0].cost


def show(rule):
    if rule in (A, B):
        return NAME[rule].split("：")[0] + "：" + rule.replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）")
    if rule == DAILY:
        return "每日对冲（基准）"
    if rule.startswith("每 30 分钟调到"):
        return "每 30 分钟调到 δ"                                        # 11-16 十遍检查：原来写成"每 30 分钟调到 δ（每 30 分钟）"
    return (rule.replace("DDPG 6 输入", "DDPG 式 (6)").replace("Relaxed Hull-White", "放宽的 Hull-White")                       # 11-14 改：ddpg6 是 Cao 原文式 (6) 合成两个 Q，不是"6 个输入"（src/rl_snowball.py 第 9 行）
            .replace("调到 delta", "调到 δ").replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）"))      # 11-15 晚通读：统一写 δ


def jg(rule):
    if rule == DAILY:
        return "—"
    x = FR.loc[rule]
    return ("过" if x.crit1 else "否") + " / " + ("过" if x.crit2 else "否")


def updown(rule):
    d = PX[rule].astype(np.float64) - PX[DAILY].astype(np.float64)
    return d[_up].mean(), d[_dn].mean()


# 自检：分解各项相加 = 合计
for _, x in RVD.iterrows():
    assert abs(x.gamma + x.theta + x.vega + x.event + x.resid + x.delta_net - x.fee - x.impact - x.total) < 1e-4, x
for _, x in LT.iterrows():
    assert abs(x.gamma + x.theta + x.vega + x.event + x.resid + x.delta_net - x.fee - x.impact - x.total) < 1e-4
    assert abs(x.opt + x.stock - x.fee - x.impact - x.total) < 1e-3, (x.cat, x.opt + x.stock - x.fee - x.impact - x.total)
for r, x in RA.iterrows():
    if pd.notna(x.cost):
        assert abs(x.exposure + x.cost_saved - x.gain) < 1e-6
for r in (A, B):
    for g in (ALL, "RV > 起息日 vol", "RV ≤ 起息日 vol"):
        assert abs(dec(r, g, "exposure") + dec(r, g, "fee_saved") + dec(r, g, "impact_saved") - dec(r, g, "total")) < 1e-9
assert abs(dec(A, ALL, "total") - FR.loc[A].gain) < 1e-6 and abs(dec(B, ALL, "total") - FR.loc[B].gain) < 1e-6

CSS = open(ROOT / "report" / "build_call_report.py", encoding="utf-8").read().split('CSS = f"""')[1].split('"""')[0].replace("{{", "{").replace("}}", "}") \
    .replace("{F_REG}", F_REG).replace("{F_BOLD}", F_BOLD)
CSS += "\ntable.mid th, table.mid td {font-size: 8px; padding: 0.8px 4px; line-height: 1.24;}\n"      # 11-15 晚：第 4 页对比表精简后用，介于正文和 small 之间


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
    if s.startswith("盘中推荐"):
        return "hl"
    if s.startswith("收盘推荐"):
        return "hb"
    return ""


sections = []
r_a, r_b, r_d = FR.loc[A], FR.loc[B], FR.loc[DAILY]
ERR_D = r_d.err
qall = RVD[RVD.b == -1].iloc[0]
q0, q4 = RVD[RVD.b == 0].iloc[0], RVD[RVD.b == 4].iloc[0]
_hv = (CT.rv > CT.sigma0).values
_HIP, _LOP = (float(PX[DAILY].astype(np.float64)[_m & k_].mean()) for k_ in (_hv, ~_hv))      # 每日对冲每份盈亏：实现 vol 高于 / 不高于报价
assert abs(_HIP * (_m & _hv).sum() + _LOP * (_m & ~_hv).sum() - qall.total * _m.sum()) < 1.0 * _m.sum()
COMMON = qall.gamma + qall.theta + qall.vega + qall.event + qall.resid
LIFE = leg("全部", "life")
L1, LKI, LM0, LKK = CATS[0], CATS[6], CATS[5], CATS[4]

# ───────────────────────── 第 1 页：总结 ─────────────────────────
kt = [[NAME[DAILY], "0", "—", "—", "0", "—", "0", "0", f0(r_d.cost), f0(r_d.trades), f0(r_d.nd, 2) + "%"]]
_jd = lambda r_, g_, c_: float(SC[(SC.mid == r_) & (SC.group == g_)][c_].iloc[0])          # 四组的得分差、标准差、剩余 delta 暴露（scores.csv）
assert abs(_jd(A, G4[0], "sd") - FR.loc[A].err) < 0.05 and abs(_jd(DAILY, G4[0], "sd") - ERR_D) < 0.05      # 跟第 12 页的标准差一致
_jt = []
for r_ in (A, B):                                                      # 11-15 晚用户："把第一页的delta暴露删掉吧，然后加上对冲误差"：|剩余 delta 暴露| 那几行换成对冲误差（标准差）
    _jt.append([NAME[r_].split("：")[0] + "：得分差"] + [sg(_jd(r_, g_, "d_score"), 1) for g_ in G4] + [jg(r_)])
    _jt.append(["　平均多赚"] + [sg(_jd(r_, g_, "d_mean"), 1) for g_ in G4] + [""])              # 11-16 十遍检查：+25.5 只是 1 月那组
    _jt.append(["　对冲误差（标准差）"] + [f0(_jd(r_, g_, "sd")) for g_ in G4] + [""])
_jt.append(["每日对冲：对冲误差（标准差）"] + [f0(_jd(DAILY, g_, "sd")) for g_ in G4] + ["—"])
for r in (A, B):                                                       # 11-15：封面表去掉两行 LMKW（不是推荐，结果在第 8 页）
    x = FR.loc[r]
    kt.append([NAME[r], sg(x.gain, 1), f"{int(x.pos)}/{NY}", sg(x.worst, 1), sg(x.dcvar5), sg(x.dcvar5_min), sg(LAST.loc[r].gain, 1), sg(x.score_d, 1), f0(x.cost), f0(x.trades), f0(x.nd, 2) + "%"])
ds = lambda r: "、".join(f"{v:+.1f}".replace("-", "−") for v in DS4.loc[r, G4])
_rg, _mlr = FR[FR["cat"] == "回归"], FR[FR["cat"] == "机器学习"]
_b30, _bcl = FR[(FR["cat"] == "公式带") & (FR.ver == "每 30 分钟")], FR[FR["cat"].isin(["公式带", "止盈止损", "大事件"]) & (FR.ver == "收盘")]      # 11-17：第 11 页只在收盘的规则里加了 3 条止损线      # 11-16 审稿：两条判定都过是不是每 30 分钟的共同特点
_n2 = lambda d_: int((d_.crit1 & d_.crit2).sum())
assert A in _b30.index and B in _bcl.index
_b2fail = [g_ for g_ in G4 if abs(_jd(B, g_, "slope")) > abs(_jd(DAILY, g_, "slope"))]
_A0 = "WW γ1000｜每 30 分钟"                                              # 11-14 以前事先定的盘中规则
assert _A0 in FR.index
_mlpass = list(_mlr[_mlr.crit1 & _mlr.crit2].index)
assert len(_mlpass) == 1 and "_v5" in _mlpass[0] and _mlpass[0].endswith("｜收盘"), _mlpass          # 封面写的"真实训·去漂移，只在收盘调"
assert abs((r_d.cost - r_b.cost) / r_b.gain - 0.5) < 0.1                     # "约一半是省下的成本"
assert abs(float(WIN[(WIN.rule == A) & (WIN.window == "2024")].gain.iloc[0]) / (6 * r_a.gain) - 0.5) < 0.05     # "约一半来自 2024 年那批"


def _ci(v):
    """6 批的平均 ± t(0.975, 批数 − 1) × 标准误（11-15 第一次读者的检查：原来用 1.96，批数少时偏窄）。"""
    v = np.asarray(v.reindex(YEARS), float)
    assert len(v) == 6
    se = v.std(ddof=1) / np.sqrt(len(v))
    t = 2.570582                                                       # t 分布 0.975 分位，自由度 5（scipy.stats.t.ppf(0.975, 5)）
    return v.mean() - t * se, v.mean() + t * se


_wgs = lambda r_: WIN[WIN.rule == r_].set_index("window").gain                   # 一条规则 6 批的多赚
_X5e = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_gain195" / "extra.csv")
_devw = lambda rr: _X5e[(_X5e.rule == rr) & (_X5e.what == "按成交时点") & (_X5e.state == "全部")][YEARS].sum().astype(float)     # 一条规则 6 批的偏离盈亏（三块之和）
assert all(_ci(_devw(rr))[0] < 0 < _ci(_devw(rr))[1] for rr in ("A", "B"))
assert FR.loc["LMKW η1000｜每 30 分钟"].crit1 and FR.loc["LMKW η1000｜每 30 分钟"].crit2 and FR.loc["LMKW η1000｜每 30 分钟"].gain < 0
sections.append(f"""
⟪cover⟫<h1>卖出个股雪球：每 30 分钟可以调一次对冲</h1>
<p class="sub">卖方对冲一年期雪球（敲出线 100%、每 21 个交易日观察；敲入线 75%、每天观察）· 711 只深市个股，2021–2025 每年 1 月第一个交易日起息一批，另加 2025-10-30 起息一批（下文叫"近 1 年"），共 {NY} 批，每份跟到敲出或到期 · 所有方法都跟"每天收盘调到 δ"（每日对冲；δ = 模型给的目标持股，第 ⟦setup⟧ 页）比 · 成本 = 手续费 + 冲击</p>
<div class="box"><p><b>结论</b>：两条推荐都是 Whalley–Wilmott（WW）不交易带——带里不动、出带只调到带边，带宽由 γ 定（风险厌恶参数，越大带越窄；第 ⟦band⟧ 页）。推荐只在以 δ 为中心、带宽按公式算的带里选：回归、神经网络、Zakamouline 带的中心不在 δ，会系统性多拿或少拿股票，就算过了两条判定也只用来比较。</p>
<ul>
<li><b>盘中推荐：WW 带 γ100，每 30 分钟可以调</b>（一天 9 个时点）。γ100 是在 2016–2020 起息的样本上按得分选的；拿它当推荐是看过 2021 年以后的结果才定的（原来事先定的是 WW γ1000 每 30 分钟，多赚 {sg(FR.loc[_A0].gain, 1)}），评价期的结果对它略偏有利。711 只 1 月起息那组每份合约比每日对冲多赚 {sg(r_a.gain, 1)}bp，另外三组 {" / ".join(sg(_jd(A, g_, "d_mean"), 1) for g_ in G4[1:])}（下表），跟样本关系大。两条判定都过（第 ⟦method⟧ 页：四组的得分 = 均值 − 1.5 × 标准差都比每日对冲高，剩余 delta 暴露 |β| 都不比每日对冲大）；不过第 ⟦res⟧ 页每 30 分钟可以调的 {len(_b30)} 条规则（6 种不交易带和股价容忍带）里有 {_n2(_b30)} 条通过，这多半是"每 30 分钟可以调"的共同特点。多赚主要来自开盘那一笔：隔夜跳空以后股价当天常往回走一部分（高开回落、低开回升，下文叫"回吐"），盘中推荐开盘就按新的 δ 调到带边，每日对冲收盘才调（第 ⟦gain⟧ 页）；这一笔按开盘价成交、冲击按全天日均成交额算，都偏乐观。按批不稳：{int(r_a.pos)} / {NY} 批为正，6 批合计里约一半来自 2024 年那批（第 ⟦y2024⟧ 页）；尾部平均更好（{sg(r_a.dcvar5)}），但最差的一批尾部差 {f0(-r_a.dcvar5_min)}。</li>
<li><b>收盘推荐：WW 带 γ1000，只在收盘调</b>。γ1000 是事先定的默认值，没按得分挑（按 2016–2020 的得分挑是 γ300，第 ⟦band⟧ 页）。多赚 {sg(r_b.gain, 1)}bp，四组 {" / ".join(sg(_jd(B, g_, "d_mean"), 1) for g_ in G4)}，比盘中推荐稳；不依赖盘中成交，{int(r_b.pos)} / {NY} 批为正，最差一批 {sg(r_b.worst, 1)}（95% 区间也含 0）；约一半（{sg(r_d.cost - r_b.cost, 1)}）是少调仓省下的成本。但两条判定都没过——判定 1：另外 249 只那组得分比每日对冲低 {f0(-_jd(B, G4[2], "d_score"), 1)}（均值多 {f0(_jd(B, G4[2], "d_mean"), 1)}，但标准差大 {f0(_jd(B, G4[2], "sd") - _jd(DAILY, G4[2], "sd"))}）；判定 2：{"，".join(f"{GL[g_]} |β| {f0(abs(_jd(B, g_, 'slope')))} &gt; 每日对冲 {f0(abs(_jd(DAILY, g_, 'slope')))}" for g_ in _b2fail)}。第 ⟦res⟧ 页只在收盘调的 {len(_bcl)} 条规则{"没有一条" if _n2(_bcl) == 0 else f"只有 {_n2(_bcl)} 条"}两条判定都过；它只作为只能在收盘调时的选择。</li>
<li>其余只用来比较：回归（加 WW 带）{int((_rg.crit1 & _rg.crit2).sum())} / {len(_rg)} 条过了两条判定；机器学习 {len(_mlr)} 种（含同一组网络的两种调仓频率）里 {int((_mlr.crit1 & _mlr.crit2).sum())} 种（真实训·去漂移，只在收盘调）过了，但它学出来的带没过第 ⟦nn⟧ 页的三条合理性检查（第 ⟦resml⟧ 页）。</li>
</ul></div>
{table(["", "平均多赚", "为正批次", "最差一批", "最差 5% 合约", "尾部最差一批", "近 1 年", "得分差", "交易成本", "调仓天数", "持仓 − δ"], kt, cls="wide", hl=hlrule)}
<p class="note">711 只 1 月起息（6 批）、默认成本。单位：每份合约从起息到平仓一共多少 bp（占名义本金）。平均多赚到得分差都是相对每日对冲；交易成本、调仓天数、持仓 − δ 是方法自己的数（不减每日对冲）。最差一批 = 6 批"平均多赚"里最低的那批；最差 5% 合约 = 每批最差 5% 合约的平均跟每日对冲比，再对 6 批平均（正 = 尾部更好）；尾部最差一批 = 这个尾部差在 6 批里最差的那批。得分 = 均值 − 1.5 × 标准差；交易成本 = 手续费 + 冲击；其余定义见第 ⟦method⟧ 页。好处要靠很多份合约平均出来：单份合约 {pct(1 - FR.loc[A].better)}（盘中推荐）、{pct(1 - FR.loc[B].better)}（收盘推荐）比每日对冲差；按 {NY} 批的多赚算 95% 区间（批数少，用 t 分布；假设 6 批独立，实际股票相同、时间有少量重叠），盘中推荐 [{sg(_ci(_wgs(A))[0], 1)}, {sg(_ci(_wgs(A))[1], 1)}]，收盘推荐 [{sg(_ci(_wgs(B))[0], 1)}, {sg(_ci(_wgs(B))[1], 1)}]，都含 0。</p>
{table(["四组样本", *[GL[g_] for g_ in G4], "判定 1 / 2"], _jt, cls="wide small", hl=hlrule, text_cols=1, widths=[205, 95, 95, 105, 105, 60])}
<p class="note">对冲误差 = 每份合约从起息到平仓的总盈亏在合约之间的标准差（bp），越小越稳；比每日对冲小的组数：盘中推荐 {sum(_jd(A, g_, "sd") < _jd(DAILY, g_, "sd") for g_ in G4)} / 4，收盘推荐 {sum(_jd(B, g_, "sd") < _jd(DAILY, g_, "sd") for g_ in G4)} / 4。判定 1：四组得分差都 &gt; 0；判定 2：剩余 delta 暴露 |β| 不比每日对冲大，|β| = 每份合约总盈亏对 ln(S<sub>结束</sub>/S<sub>0</sub>) 回归的斜率，衡量盈亏跟着股价涨跌走了多少（第 ⟦method⟧ 页）。</p>
""")

# ───────────────────────── 第 2 页：设定 ─────────────────────────
n_open = int(leg(CATS[7], "n")) if pd.notna(leg(CATS[7], "n")) else 0
_open_o = {g_: int(leg(CATS[7], "n", g=g_)) for g_ in ("另外 249 只 1 月起息", "711 其余月份")}          # 11-16 十遍检查：其余两组没结束的份数
_WKp = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_gain195" / "why_ki.csv").set_index("group")
_lg_no = float(_WKp.loc["没敲入·long gamma"].days / _WKp.loc["没敲入"].days)
_lg_ki = float(_WKp.loc["已敲入·long gamma"].days / _WKp.loc["已敲入"].days)
_n7 = int(CT[CT.grp == "711 7 月起息"].window.nunique())
assert _n7 == 4, _n7                                                    # "7 月起息 2021–2024 共 4 批"
sections.append(f"""
⟪setup⟫<h2>一、假设</h2>
<table class="wide">
<tr><th style="width: 110px">项目</th><th>假设</th></tr>
<tr><td>标的和样本</td><td>711 只深市个股（2021 年以后 1 月、7 月起息的每个窗口数据都够：起点前至少 60 个交易日、窗口内至少 200 个交易日；其余月份只要求起息后至少 22 个交易日；只含没退市的股票。这些条件用到了起息以后的信息，会漏掉后来退市、长期停牌的股票，有幸存者偏差），日线（前复权）和 30 分钟线。比较只用 2021 年以后起息的合约；2016–2020 起息的用来选带的参数、训练不交易带网络；回归和 HedgeNet 按滚动窗口估，只用当时以前的数据（第 ⟦reg⟧ 页）。<b>检验样本</b>：另外 249 只深市股票（数据里其余的股票，有的起息窗口数据不够、不在 711 只里，不是随机留出的；从没用来选参数或训练）；711 只的 7 月起息（2021–2024 共 {_n7} 批）、其余月份起息（除 1、7 月以外，每月第一个交易日起息）。</td></tr>
<tr><td>合约</td><td>一年期（252 个交易日），名义本金 300 万元，我们是<b>卖方</b>（也就是对冲方）。交易日按这只股票自己有行情的日子数，停牌日不计。<b>敲出</b>：每 21 个交易日观察一次，收盘 ≥ 期初价就敲出，付票息 × 存续天数 ÷ 252。<b>敲入</b>：每天观察，收盘 ≤ 期初价的 75% 就敲入。到期没敲出：没敲入付满一年票息；敲入了，持有人承担 max(1 − S/S0, 0) 的亏损。对冲方的 gamma 有正有负：<b>long gamma</b> 时涨了要卖、跌了要买，<b>short gamma</b> 时反过来；数据上没敲入的合约日 {_lg_no:.0%} 是 long gamma，敲入以后约 {_lg_ki:.0%} long、{1 - _lg_ki:.0%} short。</td></tr>
<tr><td>票息和批次</td><td>起息日按公允值定票息（期权价值为 0；711 只 1 月起息那组的票息中位数 39%，10%–90% 分位 16%–61%）。每只股票每年 1 月第一个交易日起息一份，2021–2025 共 5 批，加上"近 1 年"那批（2025-10-30 起息，数据到 2026-10-29），共 {NY} 批；每份跟到敲出或到期，不续作；到数据末尾还没结束的按模型价值记、不计平仓成本（711 只 1 月起息那组 {n_open} 份，另外 249 只 {_open_o["另外 249 只 1 月起息"]} 份，其余月份 {_open_o["711 其余月份"]} 份）。"近 1 年"那批跟 2025 批在 2025-10-30 到 2026-01-16 重叠，下文"1 月起息"的组都含这一批。</td></tr>
<tr><td>定价</td><td><b>局部波动模型</b>（Dupire 1994）：定一张隐含波动率曲面，换成局部波动，用有限差分算雪球的价值和 greeks，按 σ 分 12 档（10%–100%）存成表（下文的"局部波动表"）。<br><b>用什么数据估</b>：711 只股票的日收益，所有股票合在一起（个股没有期权）。<br><b>估出来什么</b>（固定不变，所有股票、所有日子共用）：① 1–12 个月各期限微笑的<b>形状</b>（隐含波动率 ÷ 平值，A 股个股是上涨一侧高）：把 2016–2020 年按波动标准化的日收益当作股价分布，按 Stutzer 1996 重新加权成风险中性（平均只涨无风险利率），给各行权价定价、再反推隐含波动率；② 各期限平值之间的<b>比例</b>：1、2、3、6、9、12 个月依次 0.922、0.946、0.960、0.975、0.989、1，取自 HAR 型波动预测（Corsi 2009 的形式，用过去 1、3、12 个月的波动预测未来；系数用 2016–2020 估）在各起息日上的中位数。<br><b>什么是变的</b>：只有<b>水平</b>。每只股票每天收盘后重算 σ = 0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250（HVn = 最近 n 天日收益的年化标准差；权重是本研究的设定；历史不足 n 天的那项不用，其余几项的权重重新归一），当作 12 个月平值；回测时按当天的 σ、剩余天数、S/S0、是否敲入查表。曲面在起息日固定，以期初价为中心。</td></tr>
<tr><td>两种 vol</td><td><b>报价 vol</b> = 起息日的 σ，票息按它定；<b>估值 vol</b> = 每天重算的 σ，用来估值、算 δ（所有方法记账都用它）。</td></tr>
<tr><td>对冲目标</td><td>目标持股 δ = 模型 delta × 起息日名义本金能买的股数（模型 delta = 雪球价值对 S/S0 的导数），截在 ±2 倍这个股数以内（本研究的设定；不是 ±2 倍市值）。下文"模型 delta"指没截的那个；图里的持股都按这个股数算，100% = 起息日名义本金能买的股数。持仓允许为负（相当于融券卖出），没算融券的费用和能不能借到。</td></tr>
<tr><td>什么时候能调</td><td>每天 9 个时点：开盘、10:00–14:30 每根 30 分钟线的收盘、收盘。盘中用昨天收盘时的 vol、剩余天数、是否敲入，加上盘中价格查表算 δ。<b>涨停价买不进、跌停价卖不出</b>（这条规则让每日对冲每份少赚 {f0(-lc(DAILY), 1)}bp：假设涨跌停价也能成交再跑一遍，连成本一起比）。起息当天建仓，敲出或到期当天平仓。不考虑 T+1（当天买的当天就能卖）。30 分钟线只用"当时价格 ÷ 当天收盘价"的比例，乘到前复权的日线收盘价上，所以除权除息不会造成假的隔夜跳空。</td></tr>
<tr><td>手续费</td><td>买入万 2，卖出万 7（含印花税）。全期都按 2023-08-28 印花税减半以后的费率算，之前卖出实际约万 12，所以 2023 年 8 月以前的手续费算少了。</td></tr>
<tr><td>冲击成本</td><td>冲击率 = Y × 日波动 × √φ × min(1, √(φ / 0.1%))（日波动 = σ ÷ √252），φ = 成交金额 ÷ 前 20 日日均成交额；Y = 0.2，本研究取文献范围 0.2–0.6 的下端；φ 小于 0.1% 时按线性、大于时按平方根（Bucci 等 2019；Zarinelli 等 2015）。盘中各笔的日波动也用当天收盘后算的 σ（只影响成本）。盘中每笔单独算，φ 的分母也是日均成交额（所以一天拆成几笔，冲击算得少一点）。</td></tr>
</table>
""")
sections.append(f"""
⟪methods⟫<h2>一（续）：比较的方法</h2>
{table(["类别", "方法：怎么调", "出处", "页"], [
    ["基准", "每日对冲：每天收盘调到 δ", "—", "—"],
    ["对照", "每 30 分钟调到 δ", "—", "⟦res⟧"],
    ["不交易带", "<b>WW 带 γ</b>、<b>Zakamouline 带 γ</b>：带宽按 gamma 和成本算（γ 是风险厌恶参数，越大带越窄），带里不动、出带调到带边（详见第 ⟦band⟧ 页）", "Whalley–Wilmott 1997；Zakamouline 2005", "⟦band⟧、⟦res⟧"],
    ["不交易带", "<b>LMKW 带 η</b>：WW 带再算上冲击成本（η 跟 γ 一样是风险厌恶参数）；出带后不一步到带边，按有限速度往带边靠（速度由 η、波动和冲击成本定）", "Liu–Muhle-Karbe–Weber 2017（原文是组合再平衡，用到对冲上是推广，冲击只取线性段）", "⟦res⟧"],
    ["不交易带", "<b>delta 容忍带 H</b>：|持仓 − δ| 超过 H（按起息日名义本金能买的股数的比例）时调回 δ；<b>固定带宽 H</b>：超过 H 时只调到带边", "Whalley–Wilmott 1993；Martellini–Priaulet 2002（据 Luoma 2010 转述）", "⟦res⟧"],
    ["不交易带", "<b>LASSO 带 α</b>：把手续费写成持仓变化的惩罚项（α 是惩罚的权重），解出来是以 δ 为中心、半宽 = α × 费率 ÷（2σ²Δt）的带，只随波动率变；带里不动、出带调到带边。结果单独一页，不在第 ⟦res⟧ 页的结果表里", "Cont–Vuletić 2025（原文用生成模型定中心；个股没有期权，这里中心用 δ）", "⟦lasso⟧"],
    ["按时间调", "<b>每 N 天</b>：不看偏离，每 N 天调回 δ", "Martellini–Priaulet 2002（据 Luoma 2010 转述）", "⟦res⟧"],
    ["按股价调", "<b>股价容忍带 h</b>：股价比上次调仓时涨跌超过 h（比例）时调回 δ", "Henrotte 1993（据 Luoma 2010 转述）", "⟦res⟧"],
    ["止损线", "<b>带教的止损线 L</b>：平时不调仓；自上次调仓以来，因为没调到 δ、比一直调到 δ 多亏的钱（偏离盈亏，按名义本金，不含成本）累计到 L 就调回 δ，有成交就清零。<b>回撤版</b>：这笔偏离盈亏从上次调仓以来的最高点（起点算 0）回落 L 就调回 δ。连续 7 天没成交就调回 δ，这条所有规则都有。结果表里不放只止损的（11-18），整条 L 线（0.1～500bp 加“任何亏损就调”，含带教举的 −5%）见第 ⟦stopL⟧ 页；反过来只止盈的见第 ⟦tp⟧ 页", "带教（11-16）；回撤版是本研究对带教“不能持续扩大”的理解，看过累计版的结果后加的；文献里没找到", "⟦stopL⟧、⟦tp⟧"],
    ["止盈 + 止损", "<b>止盈 U + 止损 L</b>：同一笔偏离盈亏赚到 +U 或亏到 −L 就调回 δ，其余同止损线。U、L 各取 1～50bp；结果表放 2016–2020 样本上每个频率得分前 2 名（整张网格见第 ⟦tpsl⟧ 页）", "本研究的设计（研究日志第 205、206 步）；文献里没找到", "⟦res⟧、⟦tpsl⟧"],
    ["大事件调回 δ", "<b>WW 带 + 大事件前调回 δ</b>：两条推荐规则照旧，碰到大事件提前调回 δ：宏观数据公布前一晚（13 类）、前一晚标普 500 大动（|收益| 进 2016–2020 年前 10%；盘中推荐当天开盘、收盘推荐当天收盘调回 δ）、周末和长假前（按这只股票的下一个交易日算，停牌前也算）、定期报告预约披露日前一晚。前一晚美股大动这一条多赚的是开盘跳空在盘中回吐（择时），不是降风险", "宏观、美股、财报：带教 11-05 第 5 条（关键新闻）；周末和长假前是本研究的想法；研究日志第 189 步", "⟦res⟧"],
    ["回归", "用历史数据估对冲比例，当带的中心，外面套 WW 带（套带是本研究的组合）：Delta-only、Delta-Vega-Vanna、Delta-Vega-Gamma-Vanna、Hull–White、放宽的 Hull–White", "Hull–White 2017；Ruf–Wang 2022", "⟦reg⟧、⟦resreg⟧"],
    ["机器学习", "HedgeNet + WW 带（网络给中心；套带是本研究的组合）；不交易带网络（网络直接给带）", "Ruf–Wang 2022；Imaki 等 2021", "⟦reg⟧–⟦nnpath⟧、⟦resml⟧"],
], cls="wide", text_cols=4, widths=[58, 425, 150, 58])}
<p class="note">每种带和调仓规则都跑两个版本：只在收盘调、每 30 分钟可以调（一天 9 个时点，第 ⟦setup⟧ 页）；参数在 2016–2020 起息的样本上按得分各选一组，WW γ1000、LMKW η1000 是事先定的数；大事件每类取最宽的定义（宏观取全部 13 类、美股取前 10%、长假取 ≥ 3 天），这几条的结果第 189 步已经看过。HedgeNet 和真实训·去漂移的网络只有"只在收盘"版。</p>
""")

# ───────────────────────── 第 3 页：方法 ─────────────────────────
sections.append(f"""
⟪method⟫<h2>二、怎么记账、怎么比</h2>
<h3>每份合约的日盈亏（卖方，名义本金记为 1）</h3>
<div class="box">
<p>日盈亏 = 期权重估 + 股票盈亏 − 资金成本 − 手续费 − 冲击，其中 期权重估 = −(V<sub>t</sub> − V<sub>t−1</sub>)（V 是持有人一方的价值），资金成本按前一天收盘的持股市值、年利率 2% 计（本研究的设定；持仓为负时按 2% 收利息）。</p>
<p>期权重估按 greeks 拆开（delta 是模型 delta）：−[ delta·ΔS + ½Γ·ΔS² + θ·Δt + ν·Δσ ] + 跳变 + 残差（跳变、残差都按卖方一侧记）。<b>跳变</b> = 敲入、敲出、到期那一天价值跳动里展开式解释不了的部分；<b>残差</b> = 其余每一天展开式解释不了的部分（三阶以上的项、股价和 vol 一起动的交叉影响），存续越久累积越多。</p>
<p><b>delta 净额</b> = −delta·ΔS + 股票盈亏，即持仓偏离模型 delta 时赚或亏的钱。每日对冲也有一点，来自两处：<b>2 倍上限</b>（模型 delta 超过 2 倍时持仓被截在 2 倍）和<b>涨跌停</b>（收盘涨停买不进、跌停卖不出，持仓停在前一天）。方法在这一项上比每日对冲多出来的部分叫<b>偏离盈亏</b> = Σ（方法的持仓 − 每日对冲的持仓）× 之后的股价变动。持仓差在股价变动之前就定了，股价变动要是不可预测（跟之前的涨跌、跳空都无关），平均应该是 0；不为 0 可能是有规律可吃，也可能只是这几年碰上的（两条推荐偏离盈亏按 6 批的 95% 区间 [{sg(_ci(_devw("A"))[0], 1)}, {sg(_ci(_devw("A"))[1], 1)}]、[{sg(_ci(_devw("B"))[0], 1)}, {sg(_ci(_devw("B"))[1], 1)}] 都含 0；第 ⟦gain⟧ 页）。</p>
</div>
<p>所以 <b>方法 − 每日对冲 = 偏离盈亏 + 省下的手续费 + 省下的冲击</b>（另有一项资金成本差：持股多少不同，付的利息不同；两条推荐都不到 0.3bp）；gamma、theta、vega 这些各方法都一样，对冲方法改变不了。每份合约从起息算到平仓（第 1 个月敲出的只有 21 天，到期的 252 天，平均 {f0(LIFE)} 天），不折成每年。</p>
<h3>评价指标（平均多赚、最差 5% 合约、得分差是方法减每日对冲；其余是方法自己的数）</h3>
<table class="wide">
<tr><th style="width: 150px">指标</th><th>定义</th></tr>
<tr><td>平均多赚</td><td>每批合约"方法 − 每日对冲"的平均，再对 {NY} 批取平均（bp / 份）。另报为正的批次数、最差一批。</td></tr>
<tr><td>最差 5% 合约</td><td>每批里方法自己最差 5% 合约的平均，减每日对冲自己最差 5% 的平均，再对 {NY} 批取平均；正 = 尾部更好。另报最差的一批（"尾部最差一批"）。</td></tr>
<tr><td>对冲误差</td><td>方法自己每份合约总盈亏在合约之间的标准差（每日对冲 {f0(ERR_D)}bp），越小越稳。</td></tr>
<tr><td>手续费、冲击</td><td>方法自己每份合约付出去的（bp，正数）。</td></tr>
<tr><td>调仓天数</td><td>每份合约有成交的天数（平均）。</td></tr>
<tr><td>持仓 − δ</td><td>每天收盘的（持仓 − δ）× 股价，占名义本金，按有数据的日子平均（含结束后几天平仓期，略偏小）；正 = 多拿了股票。</td></tr>
<tr><td>得分差</td><td>得分 = 均值 − 1.5 × 标准差（Cao 等 2021），用一组里全部合约的总盈亏算（不分批），方法减每日对冲。</td></tr>
</table>
<h3>两条判定（两条都满足才算"过"）</h3>
<div class="box">
<p><b>四组样本</b>：711 只 1 月起息、711 只 7 月起息、另外 249 只 1 月起息、711 只其余月份起息（都是 2021 年以后起息；"1 月起息"那两组含"近 1 年"那批，2025-10-30 起息）。每组把组里全部合约放在一起算，不分批。X<sub>i</sub> = 第 i 份合约从起息到平仓的总盈亏（bp / 份）。</p>
<p><b>判定 1</b>：得分 = mean(X) − 1.5 · sd(X)。四组都要 得分(方法) &gt; 得分(每日对冲)。</p>
<p><b>判定 2（剩余 delta 暴露不更大）</b>：每组做回归 X<sub>i</sub> = α + β · ln(S<sub>结束,i</sub> / S<sub>0,i</sub>) + e<sub>i</sub>，S<sub>0</sub> = 起息日收盘价，S<sub>结束</sub> = 合约结束那天的收盘价；β 叫剩余 delta 暴露（bp / 单位对数涨跌；β = 250 的意思是股价从起息到结束涨 10%，ln ≈ 0.095，总盈亏平均多约 24bp）。每日对冲的 |β| 本身就不小（四组 {f0(min(abs(_jd(DAILY, g_, "slope")) for g_ in G4))}–{f0(max(abs(_jd(DAILY, g_, "slope")) for g_ in G4))}），来自 delta 对冲去不掉的 gamma、vega、敲入敲出；判定 2 只要求方法不再加。四组都要 |β(方法)| ≤ |β(每日对冲)|。</p>
</div>
<p class="note">判定 1 要四组都赢，不能只在一组碰巧好；但四组共用同一段行情，不是独立样本。两条判定按点估计判，没考虑抽样误差。"过"= 风险调整后不比每日对冲差，不等于多赚（LMKW η1000 每 30 分钟平均少赚 {f0(-FR.loc["LMKW η1000｜每 30 分钟"].gain, 1)} 也两条都过）。判定 2 防止靠多拿或少拿股票赌涨跌：持仓系统性偏离 δ 时 |β| 会变大。判定 2 只查线性的 β，涨跌不对称（比如只在下跌的合约上多赚）查不出来。</p>
""")


# ───────────────────────── 第 4–5 页：带和每 30 分钟检查 ─────────────────────────
# 11-15 用户："不交易带这页改一下，图就留和bs差就行了，然后就是zak和ww就行了，你现在太多了，太乱……然后条带介绍对比，你放在表格里，展示公式，假设，局限性什么的"：
# 图只画"带 − δ"，只有 WW 带（两条推荐）和 Zakamouline 带；公式、原文假设、局限放进对比表；其余 5 种带的规则和 LMKW 的公式挪到附录 D。
BSC = rd("band_static_curves.csv")
_vis = BSC[BSC.hidden == 0]
_mid = lambda day, ki, c: _vis[(_vis.day == day) & (_vis.ki == ki) & (_vis.x > 0.8) & (_vis.x < 1.0)][c].median()
f1 = lambda v: f0(v, 1)
_sh136 = _vis[(_vis.day == 136) & (_vis.ki == 0) & (_vis.x > 0.8) & (_vis.x < 1.0)].zak_shift
sections.append(f"""
⟪band⟫<h2>三、各方法怎么定持仓：WW 带和 Zakamouline 带</h2>
<table class="wide"><tr>
<td class="lay" style="width: 460px">{img("band_static.png", 455)}</td>
<td class="lay" style="font-size: 8.6px; padding-left: 8px">
<p><b>怎么调</b>：带里不动，出了带只调到最近的带边（Hodges–Neuberger 1989 的最优形状，据 Zakamouline 2005 第 3 节）。<b>两条推荐都是 WW 带</b>：盘中推荐 γ100，每 30 分钟查一次（一天 9 次）；收盘推荐 γ1000，只在收盘查。Zakamouline 带 γ30 只用来比较。</p>
<p class="note">左图：vol 35%、票息 {f1(float(pd.read_csv(TAB / "example.csv").coupon35.iloc[0]) * 100)}% 的雪球，三个时点，上排没敲入、下排已敲入；纵轴 = 带边 − δ（持股数，100% = 起息日名义本金能买的股数），截在 ±10%，超出的部分没画；竖线 = 敲入线 75%、敲出线 100%；灰色 = δ 顶在 2 倍上限（这段带被上限截掉，看起来会突然跳）。</p>
<ul>
<li><b>WW 带宽跟着 gamma 走</b>：S/S0 0.8–1.0、没敲入时，γ1000 的半宽中位数 {f1(_mid(0, 0, "half"))}% / {f1(_mid(136, 0, "half"))}% / {f1(_mid(241, 0, "half"))}%（三个时点；第 241 天不算 δ 顶在上限的点），γ100 宽 2.15 倍（= 10<sup>1/3</sup>）。快到期时敲出线以上 gamma ≈ 0，带也缩到 ≈ 0。</li>
<li><b>Zakamouline 带</b>宽度跟 WW γ100 差不多，但中心不在 δ：第 136 天没敲入、S/S0 0.8–1.0 时偏 {sg(_sh136.min(), 1)}% 到 {sg(_sh136.max(), 1)}%。</li>
</ul>
<p class="note">其余 5 种规则见第 ⟦methods⟧ 页，结果在第 ⟦res⟧ 页。</p>
</td></tr></table>
{table(["带", "公式（我们的用法）", "原文的假设", "用到雪球上的问题", "参数"], [
    ["<b>WW 带</b><br>Whalley–Wilmott 1997",
     "中心 = δ（局部波动表的 delta）。<br>半宽 h = (1.5λxΓ²/γ)<sup>1/3</sup>；λ = 买卖平均费率（万 4.5），x = S/S0（名义本金记为 1），Γ = 表里的 gamma。省略了原式的贴现因子 e<sup>−r(T−t)</sup>（影响 &lt; 1%）。",
     "股价几何布朗运动、vol 不变；只有比例手续费，且很小；指数效用（风险厌恶 γ）；连续交易。",
     "① 带宽只看 gamma：敲入线、敲出线附近带突然变宽，gamma ≈ 0 处缩到 0；② 不含冲击，买卖费率不同只能用平均；③ 不能连续调：一天 9 次或只在收盘，还有涨跌停。",
     "γ100（盘中推荐）：按 2016–2020 起息的样本选。<br>γ1000（收盘推荐）：事先定（按得分选是 γ300）。"],
    ["<b>Zakamouline 带</b><br>Zakamouline 2005",
     "中心 = 用调过的 vol σ<sub>m</sub> 查表的 delta：short gamma 时 σ<sub>m</sub> = σ√(1 + K)，long gamma 时 σ√max(1 − K, 0.25)；K = 6.85λ<sup>0.78</sup>σ<sup>−0.25</sup>(γx²|Γ|)<sup>0.15</sup>。<br>半宽 = 1.08λ<sup>0.31</sup>σ<sup>−0.25</sup>(|Γ|/γ)<sup>0.5</sup> + λ/(γxσ²τ)；τ = 剩余期限（年）。",
     "WW 的模型设定，但系数是在实际费率上对数值解回归拟合的（vol 10%–40%、费率 0.1%–2%），只拟合了卖出欧式 call；long gamma 用 1 − K 是按原文的式子类推，系数沿用卖出 call 的",
     "① 我们的费率（万 4.5）和 vol 超过 40% 的日子都在拟合范围外，是外推；② 原文只适用于 gamma 不变号，雪球的 gamma 会变号（long gamma 那支的下限 0.25 是我们加的）；③ 中心偏离 δ，会系统性多拿或少拿股票。",
     "γ30：只在收盘、每 30 分钟两个版本按得分都选到网格最小的一档（网格 30–10000），只用来比较。"],
], cls="wide mid", text_cols=5, widths=[96, 200, 130, 214, 85])}
""")
_EXD = rd("nets_path_days.csv", parse_dates=["date"])
_k1 = int(_EXD[(_EXD.ki == 1) & (_EXD.S_S0 >= 1.0)].index[0])                 # 敲入以后第一次回到 S0 以上
_seg = _EXD.dabs.iloc[_k1:-1]
sections.append(f"""
⟪bandpath⟫<h2>三（续）：一份真实合约上的两条推荐</h2>
<table class="wide"><tr>
<td class="lay" style="width: 560px">{img("band_path.png", 555)}</td>
<td class="lay" style="font-size: 8.6px; padding-left: 8px">
<p class="note">{EX["name"]}（{EX.code}）近 1 年那批的一份：{EX.start} 起息，第 {int(_EXD[_EXD.ki == 1].index[0])} 个交易日敲入（红虚线），第 {int(EX.end)} 个交易日敲出；灰色点线 = 敲出观察日。按规则挑（敲入后敲出、成交额最大的一份），不按这一份的结果挑；但"敲入后敲出"这一类本身是盘中推荐多赚最多的结局（平均 {sg(leg("敲入后敲出", "gain_A"), 1)}，全部 {sg(r_a.gain, 1)}），示例偏有利。</p>
<p class="note">顶图两条水平点线 = 敲出线 100%、敲入线 75%。第二排：深色 = 目标持股 δ，浅紫 = γ100 带，浅橙 = γ1000 带，紫虚线 = 盘中推荐收盘时的持仓，绿线 = 收盘推荐的持仓。下两排 = 持仓 − δ（第三排收盘推荐、第四排盘中推荐，纵轴刻度不同）。</p>
<ul>
<li>δ 从 {f0(_EXD.dabs.iloc[0])}% 涨到敲入前的 {f0(_EXD[_EXD.ki == 0].dabs.max())}%，持仓一直贴着 δ，只在出带时成交。</li>
<li>这一份各自的总盈亏（不是相对每日对冲）：每日对冲 {sg(EX.pnl_base)}bp，盘中推荐 {sg(EX.pnl_A)}，收盘推荐 {sg(EX.pnl_B)}；调仓天数依次 {f0(EX.td_base)}、{f0(EX.td_A)}、{f0(EX.td_B)}（含起息当天建仓）。只是一份示例。</li>
</ul>
</td></tr></table>
""")
sections.append(f"""
⟪reg⟫<h2>三（续二）：回归和 HedgeNet——换一个对冲目标</h2>
<h3>回归</h3>
<p>上两页是推荐用的 WW 带；这一页和后面三页是只用来比较的回归和网络，结果在第 ⟦res⟧–⟦resml⟧ 页。回归不直接用模型的 δ，而是用历史数据估一个对冲比例：让一天（今天到明天）的对冲残差方差最小（最小方差对冲）。δ、vega、vanna、gamma 都从同一张局部波动表查出，回归只决定怎么组合。</p>
{table(["方法", "目标持股", "出处"], [
    ["Delta-only", "a · δ", "Ruf–Wang 2022"],
    ["Delta-Vega-Vanna", "a · δ + b · vega + c · vanna", "Ruf–Wang 2022"],
    ["Delta-Vega-Gamma-Vanna", "a · δ + b · vega + c · vanna + d · gamma", "Ruf–Wang 2022"],
    ["Hull–White", "δ + vega ÷ (S√τ) · (a + b·δ + c·δ²)（股价动、vol 跟着动的修正）", "Hull–White 2017"],
    ["放宽的 Hull–White", "同上，δ 前面的系数也拟合", "Ruf–Wang 2022"],
], cls="wide", text_cols=3, widths=[135, 470, 120])}
<ul>
<li><b>拟合</b>：滚动窗口——用之前 900 个交易日拟合，用到之后 180 天，再往后滚；没敲入、已敲入分开。只用当时以前的数据。</li>
<li><b>跟带配合</b>：回归给出目标持股（带的中心），外面套 WW γ1000 的带。</li>
<li><b>假设</b>：系数按"一天调一次"估，每 30 分钟时照用；Hull–White 的修正形式来自标普 500 期权，不一定适合雪球。</li>
<li><b>效果</b>：一天的对冲残差平方和（论文用的样本外指标，跟第 ⟦method⟧ 页的"对冲误差"不是一回事）比只用 δ 只降 2%–6%。Ruf–Wang 2022 在标普 500 期权上约降 17%–19%（表 2）；Hull–White 2017 在个股期权上也只降 2.5%（看跌）到 10%（看涨）。差别可能在于个股"跌了 vol 涨"的关系本来就弱，加上我们用的是历史波动（没有单独检验）。</li>
</ul>
""")
sections.append(f"""
⟪nn⟫<h2>三（续三）：不交易带网络：用了什么数据、做了哪些假设</h2>
<p>不交易带网络（Imaki 等 2021）的调法跟 WW 带一样——带里不动、出带只调到带边——只是带的宽度和偏向由网络给，不用公式。每个检查点网络看 5 个数：ln(S/S0)、剩余期限、vol、是否已敲入、离下一个敲出观察日几天；输出带的下沿 δ − a 和上沿 δ + b（a、b 可以不一样，所以带可以偏到 δ 一边）。δ 照样查局部波动表，网络不改 δ。结构照官方代码：4 个隐藏层，每层 32 个节点；Imaki 原文用熵风险当训练目标，这里换成 Cao 等 2021 的式子，跟评价一致。</p>
{table(["", "两类不交易带网络共同的设定"], [
    ["训练目标", "在一组合约路径上把整个对冲过程跑一遍，最小化“成本均值 + 1.5 × 成本标准差”（成本 = −整份合约对冲后的盈亏；Cao 等 2021），跟评价用的得分是同一个式子。"],
    ["训练时的成本和规则", "跟回测完全一样（手续费、冲击、涨跌停、2 倍上限，见第 ⟦setup⟧ 页）。"],
    ["怎么训、怎么挑", "每轮抽 1 万份合约，共 1000 轮；第 200、500、1000 轮在验证集上各算一次损失，挑最低的那一轮。同一设定训 5 个随机种子，输出取平均（叫“集成”）。"],
    ["跟评价数据的关系", "真实训·去漂移：2016-05 到 2018-12 起息的合约训练，2019 年起息的验证（这些合约走到 2020 年）。模拟训：只取 2016–2020 起息日的真实状态，之后的价格是模拟的；2020 年起息的合约延伸到 2021 年的那段，冲击用了当时的真实成交额。评价在 2021 年以后起息的真实合约上（第 ⟦method⟧ 页的四组）。"],
], cls="wide small", text_cols=2, widths=[100, 610])}
{table(["名字", "训练用的行情", "份数（训练 / 验证）", "vol 和 δ", "训练时怎么调", "主要假设、已知跟真实的差别"], [
    ["模拟训",
     "风险中性局部波动模型模拟的价格（平均只涨无风险利率），从 711 只 2016–2020 的真实起息日、起息价、起息 vol 出发",
     "16,449 / 5,483",
     "vol 每天按模拟价格重算（跟回测同一个公式），δ 同回测",
     "每 30 分钟可以调：一天 9 个检查点，盘中价用布朗桥插（一天里各段的波动占比按 2016–2020 的 30 分钟线定）",
     "模拟价格没有跳跃（隔夜一段只是正态增量，大跳空少），碰涨跌停比真实少得多；vol 的上尾比真实长（99% 分位 83%–89%，真实 69%）。第 ⟦resml⟧ 页“只在收盘”“每 30 分钟”两行是同一组网络"],
    ["真实训·去漂移",
     "711 只真实收盘价，2016-05 到 2018-12 每月起息；每只股票的日收益整体平移，使平均涨幅等于无风险利率（本研究的做法），再给合约加权去掉剩下的趋势（Stutzer 1996 的最大熵倾斜，加上 Buehler 等 2022 的思路；原文在模拟路径上，这里用在真实路径上）",
     "20,955 / 8,532",
     "同回测（平移不改变波动）",
     "只在收盘",
     "每份合约只有一条真实路径；训练期 2016–2018 整体跌、验证期 2019–2020 整体涨；趋势没去干净；在没有漂移的模拟行情上得分比每日对冲低 15–23bp，好处集中在下跌的合约"],
], cls="wide small", text_cols=6, widths=[62, 160, 52, 90, 104, 236])}
""")
# 11-15 晚用户："把7和9合成一页吧。其他的你先别动"：HedgeNet 接在回归后面（第 reg 页）；原来这页的三条网络说明挪到第 nn 页末尾
_HEDGE = f"""
⟪nn2⟫<h3>HedgeNet（机器学习）</h3>
<p>HedgeNet（Ruf–Wang 2022）的思路跟上面的回归一样，只是把"对冲比例怎么由输入算出来"从线性组合换成小网络：网络给对冲比例，当带的中心，外面套 WW γ1000 的带。</p>
{table(["", "HedgeNet-1 / 2 / 3 + WW 带"], [
    ["输入", "HedgeNet-1：S/S0、σ√τ、是否敲入；HedgeNet-2：δ、vega、1/√τ、是否敲入；HedgeNet-3：再加 vanna。δ、vega、vanna 都从局部波动表查（vol 按回测的公式每天更新）。"],
    ["输出", "直接给对冲比例（不是 δ 加修正），截在 ±2 倍；没敲入、已敲入用同一个网络，“是否敲入”是输入。两层，每层 30 个节点。"],
    ["拟合目标", "让一天（今天到明天）的对冲残差平方最小（Ruf–Wang 2022 的式子，不含交易成本），加一点权重惩罚。"],
    ["数据和窗口", "711 只真实合约的逐日样本，滚动窗口同上面的回归（前 900 个交易日里 720 天训练、180 天挑轮次），只用当时以前的数据。；300 轮、批 64、Adam（学习率 10<sup>−4</sup>），每个窗口最多抽 60 万个样本"],
    ["怎么调", "只在收盘调；出带调到带边（带的调法见第 ⟦band⟧ 页，成交规则见第 ⟦setup⟧ 页）。"],
    ["已知局限", "拟合目标不含交易成本；vol 是历史波动，原因同上面回归的“效果”那条。"],
], cls="wide", text_cols=2, widths=[90, 620])}
"""
_NNNOTES = f"""
<ul>
<li><b>为什么多用模拟行情</b>：真实行情每份合约只有一条路径、还带着那几年的涨跌趋势，网络容易学成押方向；模拟行情可以生成很多条、平均只涨无风险利率。代价是模拟比真实规整（没有跳空、涨跌停少，见上表最后一列）。</li>
<li><b>怎么判断学得合不合理</b>：三条合理性检查（门槛是本研究的设定）——δ 在带里的天 ≥ 50%，带宽跟 WW 带宽的秩相关 ≥ 0.3，带中点偏离 δ 的中位数不超过半宽中位数的 25%。结果在第 ⟦resml⟧ 页，带的形状在第 ⟦nngrid⟧、⟦nnpath⟧ 页。</li>
</ul>
"""
_REGI = next(i_ for i_, x_ in enumerate(sections) if "⟪reg⟫" in x_)
sections[_REGI] += _HEDGE
sections[_REGI + 1] += _NNNOTES          # 回归页后面紧跟的是第 nn 页
assert "⟪nn⟫" in sections[_REGI + 1]


# ───────────────────────── 第 8–10 页：神经网络学出来的带（11-13 用户："你是不是没有可视化神经网络的学习结果？"） ─────────────────────────
NGC = rd("nets_grid_curves.csv")
NPT = rd("nets_path.csv").set_index("fam")
NPD = rd("nets_path_days.csv", parse_dates=["date"])
NTR = rd("nets_train.csv")


def gsum(fam, ki, d, lo_x=0.0, hi_x=9.0):
    """人造网格上一族 5 个种子、一个状态、一段 S/S0 的汇总（按股数 %；11-14 前是名义本金 %）。"""
    h = NGC[(NGC.fam == fam) & (NGC.ki == ki) & (NGC.d == d) & (NGC.x >= lo_x) & (NGC.x < hi_x)]
    if fam == "v6f":
        return dict(q_min=h.q.min(), q_max=h.q.max(), q_med=h.q.median(), ww=h.ww.median())
    return dict(lo_min=h.lo.min(), lo_max=h.lo.max(), up_min=h.up.min(), up_max=h.up.max(), half=((h.up - h.lo) / 2).median(), ww=h.ww.median(),
                inb=((h.lo <= 1e-9) & (h.up >= -1e-9)).mean(), above=(h.lo > 1e-9).mean(), below=(h.up < -1e-9).mean())


g11a9, g11a1, g11b = gsum("v11", 0, 73, hi_x=0.9), gsum("v11", 0, 73, lo_x=1.0), gsum("v11", 0, 220)
g11k = [gsum("v11", 1, d) for d in (73, 220)]
g5a, g5k = gsum("v5", 0, 73), [gsum("v5", 1, d) for d in (73, 220)]
_h5 = NGC[(NGC.fam == "v5") & (NGC.ki == 0) & (NGC.d == 73)]
_v5h = sorted(float(((g_.up - g_.lo) / 2).median()) for _, g_ in _h5.groupby("k"))[::-1]          # 11-16 十遍检查：按种子的半宽中位数
_h5k = NGC[(NGC.fam == "v5") & (NGC.ki == 1)]
assert float(((_h5k.up - _h5k.lo) / 2).median()) > float(_h5k.ww.median())                          # "已敲入时比 WW 宽"          # 11-16 用户：去漂移那类也加上
f1 = lambda v: f0(v, 1)                                                  # 11-14：前馈 _v6（v6f）不再画，它的网格汇总去掉
capx = NGC[(NGC.fam == "v11") & (NGC.ki == 0) & (NGC.d == 220) & (NGC.at_cap == 1)].x.max()          # 没敲入第 220 天 δ 在 2 倍上限上的那段
def _ga(fam, ki, d, lo_x, hi_x, col):
    h = NGC[(NGC.fam == fam) & (NGC.ki == ki) & (NGC.d == d) & (NGC.x >= lo_x) & (NGC.x < hi_x)]
    v = h.dabs + h[col]
    return dict(vmin=v.min(), vmax=v.max(), dmin=h.dabs.min(), dmax=h.dabs.max())


a11d = _ga("v11", 0, 73, 0, 9, "lo")                                    # 只用它的 δ（各族 δ 一样）
a11u, a11l = _ga("v11", 0, 73, 0, 0.9, "up"), _ga("v11", 0, 220, 1.0, 9, "lo")
sections.append(f"""
⟪nngrid⟫<h2>三（续四）：神经网络学出来的带（一）：人造网格</h2>
<table class="wide"><tr>
<td class="lay" style="width: 545px">{img("nets_grid_abs.png", 540)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">人造状态：只改 S/S0（vol 41.8%、票息 39.9%），第 73、220 天，没敲入 / 已敲入。深色 = δ，浅橙 = WW γ1000 带，彩色细线 = 每个种子学出来的带的上下沿，点划线 = 2 倍上限。上排「模拟训」、下排「真实训·去漂移」；每个种子两条线（上沿、下沿），回测用的是 5 个种子平均后的带（第 ⟦nnpath⟧ 页）。WW 带只有 1–3% 宽，这个尺度下几乎看不见（形状见第 ⟦band⟧ 页）。「模拟训」的带要宽得多，「真实训·去漂移」各种子差别大，偏在哪一边一眼看得出。</p>
<ul style="font-size: 8.2px">
<li><b>δ</b>：没敲入第 73 天随价格从 {f0(a11d["dmax"])}% 降到 {f0(a11d["dmin"])}%；第 220 天没敲入时，敲入线上方到 S/S0 ≈ {f0(capx, 2)} 顶在 2 倍上限上。</li>
<li><b>_v11</b>：没敲入第 73 天 S/S0 &lt; 0.9 时 δ 是 {f0(a11u["dmin"])}%–{f0(a11u["dmax"])}%，上沿开到 {f0(a11u["vmin"])}%–{f0(a11u["vmax"])}%；第 220 天 S/S0 ≥ 1 时 δ 只有 {f0(a11l["dmin"])}%–{f0(a11l["dmax"])}%，下沿最低到 {sg(a11l["vmin"])}%（网络允许持仓为负）。</li>
<li><b>_v5</b>：5 个种子差别大。没敲入第 73 天，半宽中位数按种子是 {"、".join(f1(v) + "%" for v in _v5h)}（WW 带 {f1(g5a['ww'])}%），{sum(v < 0.1 for v in _v5h)} 个种子的带几乎是 0 宽；已敲入时比 WW 宽。而且多半不包住 δ：5 个种子合起来，没敲入第 73 天 {g5a['below']:.0%} 的价格点上带在 δ 下方；已敲入时 δ 在带里的点只有 {max(g['inb'] for g in g5k):.0%}。这只是一个人造状态，真实合约日上见第 ⟦resml⟧ 页。</li>
</ul></td></tr></table>
""")
kd = NPD[NPD.ki == 1].date.iloc[0]
pre = NPD[NPD.ki == 0].iloc[1:]
V11ABOVE = float((pre["lo|v11"] > 1e-9).mean())
_all = NPD.iloc[1:]
assert g11a9["above"] > 0.95 and g11a1["below"] == 1                         # 11-16：_v6 不放了，它的两条断言去掉
_post = NPD[(NPD.ki == 1) & (NPD.S_S0 < 1.0)]
_j11 = (pre.dabs + pre["up|v11"]).idxmax()                                   # 11-14：前馈 _v6（v6f）不再画，f6min、lowx、_j6 去掉
sections.append(f"""
⟪nnpath⟫<h2>三（续五）：神经网络学出来的带（二）：一份真实合约</h2>
<table class="wide"><tr>
<td class="lay" style="width: 545px">{img("nets_path_abs.png", 540)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">同第 ⟦bandpath⟧ 页那份合约；_v11 每 30 分钟可以调，_v5 只训了只在收盘的版本，这里也只在收盘调。深色 = δ，浅橙 = WW 带 γ1000（只有几个百分点宽，大多看不见），彩色浅底 = 网络给的带（5 个种子平均后的上下沿，按收盘状态算），彩色虚线 = 网络收盘时的持仓；图画到敲出前一天；灰色点线 = 敲出观察日。纵轴是持股本身（按股数），不是持仓减 δ。</p>
<ul style="font-size: 8.2px">
<li><b>_v11</b>：敲入前范围往上开（{NPD.date[_j11]:%m-%d} 上沿到 {f0((pre.dabs + pre["up|v11"])[_j11])}%，δ {f0(NPD.dabs[_j11])}%）；敲入前 δ 在带里的天只有 {pct(NPT.loc["v11"].in_band_pre)}，持仓平均比 δ 多 {f1(NPT.loc["v11"].dev_pre)}%（按股数）。</li>
<li><b>_v5</b>：δ 在带里的天敲入前 {pct(NPT.loc["v5"].in_band_pre)}、敲入后 {pct(NPT.loc["v5"].in_band_post)}，持仓平均比 δ 少（按股数）{f1(-NPT.loc["v5"].dev_pre)}%（敲入前）/ {f1(-NPT.loc["v5"].dev_post)}%（敲入后）。</li>
<li>这一份的总盈亏：每日对冲 {sg(NPT.loc["v11"].pnl_base, 1)}，_v11 {sg(NPT.loc["v11"].pnl, 1)}，_v5 {sg(NPT.loc["v5"].pnl, 1)}（bp / 份）。只是一份示例，整体见第 ⟦resml⟧ 页。</li>
</ul></td></tr></table>
""")



# ───────────────────────── 第 5–6 页：各方法 ─────────────────────────
def _catlab(rname, cat):
    """11-16 审稿："每 N 天"不是带、"每 30 分钟调到 δ"是对照不是基准：类别按第 3 页的表写。"""
    if cat == "基准":
        return "对照"
    if cat == "公式带":
        return "按时间调" if rname.startswith("每 ") else ("按股价调" if rname.startswith("股价容忍") else "不交易带")
    return {"止盈止损": "止盈 + 止损", "大事件": "大事件调回 δ"}.get(cat, cat)


def frow(rname, x):
    if rname == DAILY:
        return [show(rname), "基准", "0", "—", "—", "0", "—", f0(x.err), f0(x.fee, 1), f0(x.impact, 1), f0(x.trades), f0(x.nd, 2) + "%", "0", "—"]
    return [show(rname), _catlab(rname, x["cat"]), sg(x.gain, 1), f"{int(x.pos)}/{NY}", sg(x.worst, 1),
            sg(x.dcvar5), sg(x.dcvar5_min), f0(x.err), f0(x.fee, 1), f0(x.impact, 1), f0(x.trades), (f0(x.nd, 2) + "%") if pd.notna(x.nd) else "—", sg(x.score_d, 1), jg(rname)]


FAMORD = ["每日", "每 30 分钟调到", "WW γ", "Zakamouline", "LMKW", "delta 容忍", "固定带宽", "每 ", "股价容忍", "带教的止损线 ", "带教的止损线·回撤版", "止盈 ", "WW 带 + 大事件", "Delta-only", "Delta-Vega-Vanna", "Delta-Vega-Gamma", "Hull-White", "Relaxed",
          "HedgeNet", "不交易带 _v11", "不交易带 _v5"]


def _ord(r):
    """11-15 第一次读者的检查："按平均多赚排，读起来像排行榜"：按第 2 页的方法顺序固定排，同一种方法先只在收盘、再每 30 分钟，参数从小到大。"""
    k = FAMORD.index("WW 带 + 大事件") if (" + " in r and r.startswith("WW γ")) else next((i for i, f_ in enumerate(FAMORD) if r.startswith(f_)), len(FAMORD))      # 11-18：WW 带 + 大事件排在止盈 + 止损后面
    m = re.search(r"[γηH h](\d+(?:\.\d+)?)", r.split("｜")[0])
    ev = next((i for i, e_ in enumerate(("宏观", "美股", "周末", "财报")) if e_ in r), 9) if k == FAMORD.index("WW 带 + 大事件") else 0      # 11-18 独立核对：跟第 3 页的顺序一致
    return (k, float(m.group(1)) if m else 0.0, 0 if r.endswith("｜收盘") else 1, ev, r)


order = FR.loc[sorted(FR.index, key=_ord)]
H5 = ["方法", "类别", "平均多赚", "为正批次", "最差一批", "最差 5% 合约", "尾部最差一批", "对冲误差", "手续费", "冲击", "调仓天数", "持仓 − δ", "得分差", "判定 1 / 2"]
t1 = [frow(r, x) for r, x in order.iterrows() if x["cat"] in ("基准", "公式带", "止盈止损", "大事件")]
_KND = H5.index("持仓 − δ")                                           # 11-15 晚通读：回归、网络这一列是空的（"—"），表里去掉
H5n = H5[:_KND] + H5[_KND + 1:]
H5n = [H5n[0]] + H5n[2:]                                               # 回归、网络页的"类别"整列一样（页标题就是），也去掉
t2 = [(lambda r_: [r_[0]] + r_[2:_KND] + r_[_KND + 1:])(frow(r, x)) for r, x in order.iterrows() if x["cat"] == "回归"]
t3 = [(lambda r_: [r_[0]] + r_[2:_KND] + r_[_KND + 1:])(frow(r, x)) for r, x in order.iterrows() if x["cat"] == "机器学习"]
bI = FR[(FR["cat"] == "公式带") & (FR.ver == "每 30 分钟")]
bC = FR[(FR["cat"] == "公式带") & (FR.ver == "收盘")]
reg = FR[FR["cat"] == "回归"]
ml = FR[FR["cat"] == "机器学习"]
mlI = ml[ml.ver == "每 30 分钟"]
n1 = lambda d: int((d.crit1 & d.crit2).sum())
sections.append(f"""
⟪res⟫<h2>四、各方法：收益、尾部和标准差</h2>
<table class="wide"><tr><td class="lay" style="width: 405px">{img("frontier.png", 400)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">711 只 1 月起息、默认成本；空心 = 只在收盘，实心 = 每 30 分钟。图里也画了第 ⟦resml⟧ 页的回归和机器学习。纵轴 = 比每日对冲多赚多少；越往上越好，左图越往右尾部越好，右图越往左越稳。右图虚线：得分跟每日对冲相等（斜率 1.5：对冲误差每多 1bp，平均多赚要多 1.5bp 得分才不变），线左上方的点得分更高。</p><p class="note">下表：711 只 1 月起息、默认成本；列的定义见第 ⟦method⟧ 页。按第 ⟦methods⟧ 页的方法顺序排，不按多赚多少排。</p>
</td></tr></table>
{table(H5, t1, cls="wide small", hl=hlrule, text_cols=2)}
""")
# 11-17 第 204 步（用户："你最新版研究的这个没有写进去吗？"）：带教的止损线整条 L 线单独一页。表 = 13 个 L × 4 个版本的得分差、调仓天数（711 只 1 月起息，同上一页）；
# 图 = report/stop204_figs.py（stopL_sweep.png）。数字读 p3/final_stop{199,200,204}/table_sb.csv（第 204 步独立核对过跟逐份损益一致）。
_TS = pd.concat([pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / f"final_stop{s_}" / "table_sb.csv") for s_ in ("199", "200", "204")],
                ignore_index=True).drop_duplicates(["rule", "group"])
_LS = ["0⁺", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "50", "100", "200", "500"]
_VS = [("止损线", "收盘"), ("止损线", "每 30 分钟"), ("回撤止损", "收盘"), ("回撤止损", "每 30 分钟")]
_tsg = lambda fam_, L_, v_: _TS[(_TS.rule == f"{fam_} {L_}bp｜{v_}") & (_TS.group == MAIN)].iloc[0]
_tb = _TS[(_TS.rule == "每日 delta｜收盘") & (_TS.group == MAIN)].iloc[0]
assert abs(_tb.sd - FR.loc[DAILY].err) < 0.01                                   # 表里的每日对冲 = 报告的基准
_SELL = {}
for r_, x_ in _FS.iterrows():                                                    # 报告里的止损线行 = 选出的 L（累计版另有 500bp）
    k_ = ("回撤止损" if "回撤版" in x_.show else "止损线", x_.ver)
    L_ = re.search(r" (\S+)bp", x_.show).group(1)
    if L_ != "500" or k_ not in _SELL:
        _SELL[k_] = L_
for k_, L_ in _SELL.items():
    assert abs(_tsg(k_[0], L_, k_[1]).d_score - _FS.loc[[r_ for r_ in _FS.index if r_.endswith(k_[1]) and ("回撤版" in r_) == (k_[0] == "回撤止损") and f" {L_}bp" in r_][0]].score_d) < 0.01
_st_all = _TS[_TS.rule.str.contains("止损")]
assert len(_st_all) == 52 * 5 and set(_st_all.group) == set(G4) | {"711 只三组合起来"}
_NPOS = int((_st_all.d_score > 0).sum())
_st_m = _st_all[_st_all.group == MAIN]
_best = _st_m.loc[_st_m.d_score.idxmax()]
_LSHOW = lambda L_: "任何亏损就调" if L_ == "0⁺" else (f"{L_}bp（带教 −5%）" if L_ == "500" else f"{L_}bp")
_RSHOW = lambda r_: ("累计版" if r_.startswith("止损线") else "回撤版") + "，" + ("只在收盘" if r_.endswith("收盘") else "每 30 分钟") + " " + _LSHOW(r_.split("｜")[0].split(" ")[1][:-2])
_bd = lambda s_, on: f"<b>{s_}</b>" if on else s_
TSW = [[_LSHOW(L_)] + [c_ for fam_, v_ in _VS for c_ in (_bd(sg(_tsg(fam_, L_, v_).d_score), _SELL[(fam_, v_)] == L_), _bd(f0(_tsg(fam_, L_, v_).trade_days), _SELL[(fam_, v_)] == L_))]
       for L_ in _LS]
_c0 = _tsg("止损线", "0⁺", "收盘")
_d0 = _tsg("回撤止损", "0⁺", "每 30 分钟")
_lo0 = min(_tsg(f_, "0⁺", v_).d_score for f_, v_ in _VS)
_hi0 = max(_tsg(f_, "0⁺", v_).d_score for f_, v_ in _VS)
_more = all(_tsg(f_, "0⁺", v_).trade_days > _tsg(f_, "2", v_).trade_days for f_, v_ in _VS)
assert _NPOS == 0 and _more and _hi0 < 0                                         # 下面的文字按这几条写的
sections.append(f"""
⟪stopL⟫<h2>四（续）：带教的止损线，L 从“任何亏损就调”到 500bp</h2>
<p>止损线 L 在 2016–2020 起息的样本上按得分选（结果表里不放只止损的规则，这一页单独看；累计版 {_SELL[("止损线", "收盘")]} / {_SELL[("止损线", "每 30 分钟")]}bp，回撤版 {_SELL[("回撤止损", "收盘")]} / {_SELL[("回撤止损", "每 30 分钟")]}bp，前一个只在收盘、后一个每 30 分钟）。第 204 步把网格从 2～500bp 往下扩到 0.1、0.2、0.5、1bp 和“任何一点亏损就调”；新加的在 2016–2020 的样本上都不如原来选出的，选出的不变。下面是 2021 年以后整条线。</p>
<table class="wide"><tr><td class="lay" style="width: 345px">{img("stopL_sweep.png", 340)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">711 只 1 月起息。横轴 = 对冲误差，纵轴 = 平均多赚，都跟每日对冲（★）比；点线 = 得分跟每日对冲相等，线左上方得分更高。实线 = 每 30 分钟，虚线 = 只在收盘；右上三条线挤在一起，只给回撤版每 30 分钟标了 L，其余看下表。橙点 = 两条推荐规则，作参照。</p></td></tr></table>
{table(["L", "累计版·收盘：得分差", "调仓天数", "累计版·每 30 分钟：得分差", "调仓天数", "回撤版·收盘：得分差", "调仓天数", "回撤版·每 30 分钟：得分差", "调仓天数"], TSW, cls="wide small", text_cols=1, widths=[100] + [None] * 8)}
<p class="note">711 只 1 月起息；得分差 = 均值 − 1.5 × 标准差，比每日对冲（bp / 份）；调仓天数 = 每份合约平均有成交的天数，每日对冲 {f0(_tb.trade_days)} 天。粗体 = 2016–2020 样本上选出的 L。</p>
<ul>
<li><b>没有一个 L 比每日对冲好</b>：52 条（13 个 L × 两种 × 两个频率）在第 ⟦method⟧ 页的四组和 711 只合起来共 {len(_st_all)} 个得分差，没有一个是正的；711 只 1 月起息上最好的是{_RSHOW(_best.rule)}，也低 {f0(-_best.d_score)}。</li>
<li><b>L 往小调没有用</b>：调到“任何亏损就调”，四个版本的调仓天数都变多，得分差还在 {sg(_hi0)} 到 {sg(_lo0)}。</li>
<li><b>为什么</b>：止损线只在亏钱时调。雪球卖方大部分日子做多 gamma，行情接着走时没调的部分是赚的，不触发，持仓离 δ 越来越远；累计版还要先把赚的亏回去，“任何亏损就调”只在收盘每份也只调 {f0(_c0.trade_days)} 天（每日对冲 {f0(_tb.trade_days)} 天）。回撤版每 30 分钟调 {f0(_d0.trade_days)} 天，对冲误差仍多 {f0(_d0.sd - _tb.sd)}，因为总是亏了以后才调（这是解释，没有单独检验）。</li>
<li><b>call 不一样</b>：卖出 call 是做空 gamma，行情接着走就亏，止损线会及时触发；call 那份报告里每 30 分钟、L = 2bp 的两种止损线两条判定都过。</li>
</ul>
""")
# 11-18 第 205 步（用户 11-17 问"雪球……设置一种相反的什么止盈吗？"，选"登记并测"）：止盈线一页。本研究的设计，不是文献方法。
# 数字读 p3/final_tp205/{table,early,judge,updown}_sb.csv；图 = report/stop204_figs.py 的 fig_tp（tpU_sweep.png）。
_P5 = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_tp205"
_T5 = pd.read_csv(_P5 / "table_sb.csv")
_E5 = pd.read_csv(_P5 / "early_sb.csv")
_J5 = pd.read_csv(_P5 / "judge_sb.csv").set_index("rule")
_U5D = pd.read_csv(_P5 / "updown_sb.csv")
_US = ["0.5", "1", "2", "5", "10", "20", "50", "100", "200", "500"]
_V5 = [("止盈", "收盘"), ("止盈", "每 30 分钟"), ("两边", "收盘"), ("两边", "每 30 分钟")]
_t5 = lambda f_, u_, v_, g_=MAIN: _T5[(_T5.rule == f"{f_} {u_}bp｜{v_}") & (_T5.group == g_)].iloc[0]
assert abs(_T5[(_T5.rule == "每日 delta｜收盘") & (_T5.group == MAIN)].iloc[0].sd - FR.loc[DAILY].err) < 0.01
_SEL5 = set(_E5[_E5.selected].rule)
assert len(_SEL5) == 4 and set(_J5.index) == _SEL5
TS5 = [[f"{u_}bp"] + [c_ for f_, v_ in _V5 for c_ in (_bd(sg(_t5(f_, u_, v_).d_score), f"{f_} {u_}bp｜{v_}" in _SEL5), _bd(f0(_t5(f_, u_, v_).trade_days), f"{f_} {u_}bp｜{v_}" in _SEL5))]
       for u_ in _US]
_N5 = lambda r_: ("只止盈" if r_.startswith("止盈") else "两边都设") + " " + r_.split("｜")[0].split(" ")[1] + "，" + ("只在收盘" if r_.endswith("收盘") else "每 30 分钟")
JT5 = [[_N5(r_), " / ".join(sg(float(v_), 1) for v_ in _J5.loc[r_].d_score.split()), "过" if _J5.loc[r_].crit1 else "没过", "过" if _J5.loc[r_].crit2 else "没过"]
       for r_ in sorted(_SEL5, key=lambda r_: ([f_ for f_, _ in _V5].index(r_.split(" ")[0]), r_.endswith("每 30 分钟")))]
_x5 = _T5[_T5.rule.str.match("止盈|两边")]
assert len(_x5) == 40 * 5
_pos5 = _x5[_x5.d_score > 0]
_m5 = _x5[_x5.group == MAIN]
_b5 = _m5.loc[_m5.d_score.idxmax()]
_bestc_tp = _m5[_m5.rule.str.endswith("收盘")].d_score.max()
_bests_sl = _st_m[_st_m.rule.str.startswith("止损线") & _st_m.rule.str.endswith("收盘")].d_score.max()      # 累计版止损线、只在收盘，整条线里最好的
_ud = _U5D[_U5D.rule == "两边 10bp｜每 30 分钟"].set_index("half")
_n_both = int(_J5.both.sum())
_d30_249 = float(_T5[(_T5.rule == "每 30 分钟调到 delta｜盘中") & (_T5.group == "另外 249 只 1 月起息")].iloc[0].d_score)        # 第 205 步独立核对：249 那组的正数要放在这个背景下读
assert _n_both == 0 and (_pos5.rule.str.startswith("两边") & _pos5.rule.str.endswith("每 30 分钟")).all()       # 下面的文字按这几条写的
sections.append(f"""
⟪tp⟫<h2>四（续）：止盈线（本研究的设计）：赚到 +U 也调回 δ</h2>
<p>止损线只在没调的部分亏钱时调。没调的部分盈亏 ≈ ½ × gamma ×（股价净走的距离² − 一路上每天波动的平方和）：雪球卖方大部分日子做多 gamma，一路走时这笔是赚的、不触发，持仓离 δ 越来越远（第 ⟦stopL⟧ 页）。所以反过来设：赚到 +U 也调回 δ。两个版本：<b>只止盈</b>；<b>止盈 + 止损两边都设</b>（亏到 −U 或赚到 +U，同一个 U）。其余同累计版止损线。U 在 2016–2020 起息的样本上按得分选。按盈亏触发调仓的做法文献里没找到，这是本研究的设计（研究日志第 205 步）；Taleb 1997 第 4 章的交易员口诀“做多 gamma 用限价单、做空 gamma 用止损单”是同一个意思，但没有数据验证。</p>
<table class="wide"><tr><td class="lay" style="width: 345px">{img("tpU_sweep.png", 340)}</td>
<td class="lay" style="padding-left: 8px"><p class="note">711 只 1 月起息。横轴 = 对冲误差，纵轴 = 平均多赚，都跟每日对冲（★）比；点线 = 得分跟每日对冲相等。实线 = 每 30 分钟，虚线 = 只在收盘；灰线 = 累计版止损线作对照；黑圈 = 选出的 U。</p>
{table(["选出的规则", "四组得分差", "判定 1", "判定 2"], JT5, cls="small", text_cols=2)}
<p class="note">四组依次 = 711 只 1 月 / 7 月起息、另外 249 只、711 其余月份（第 ⟦method⟧ 页）。</p></td></tr></table>
{table(["U", "只止盈·收盘：得分差", "调仓天数", "只止盈·每 30 分钟：得分差", "调仓天数", "两边·收盘：得分差", "调仓天数", "两边·每 30 分钟：得分差", "调仓天数"], TS5, cls="wide small", text_cols=1, widths=[60] + [None] * 8)}
<p class="note">711 只 1 月起息；得分差比每日对冲（bp / 份）；调仓天数 = 每份合约平均有成交的天数，每日对冲 {f0(_tb.trade_days)} 天。粗体 = 选出的 U。</p>
<ul>
<li><b>比止损线好很多</b>：只在收盘调，止盈两个版本整条线最好的得分差是 {sg(_bestc_tp)}，累计版止损线整条线最好的是 {sg(_bests_sl)}。</li>
<li><b>但还是没有过判定</b>：选出的 4 条判定 1 都没过。最接近的是两边都设、每 30 分钟、10bp，四组里两组比每日对冲好、两组差，判定 2 过了。整条线 40 条 × 五组共 {len(_x5)} 个得分差里，正的只有 {len(_pos5)} 个，都是两边都设、每 30 分钟，多数在另外 249 只那组（那组里每 30 分钟调到 δ 本身就比每日对冲高 {f0(_d30_249)}）；711 只 1 月起息上最好的是{_N5(_b5.rule)}，{sg(_b5.d_score, 1)}。</li>
<li><b>多赚的是均值；标准差没降，最差 5% 合约好了</b>：两边都设、每 30 分钟、10bp 在 711 只合起来平均多赚 {sg(_t5("两边", "10", "每 30 分钟", "711 只三组合起来").d_mean, 1)}、对冲误差也多 {sg(_t5("两边", "10", "每 30 分钟", "711 只三组合起来").d_sd, 1)}（四组里 {sum(_t5("两边", "10", "每 30 分钟", g_).d_sd > 0 for g_ in G4)} 组变大），最差 5% 合约的平均四组都更好（{sg(min(_t5("两边", "10", "每 30 分钟", g_).d_cvar5 for g_ in G4))}～{sg(max(_t5("两边", "10", "每 30 分钟", g_).d_cvar5 for g_ in G4))}）；多赚几乎都在股价跌的合约上（涨 {sg(_ud.loc["上涨"].d_mean, 1)}、跌 {sg(_ud.loc["下跌"].d_mean, 1)}），跌的那一半对冲误差也多 {sg(_ud.loc["下跌"].d_sd, 1)}。</li>
<li><b>为什么还不够</b>：盈亏里减掉了一路上的波动，赚到 +U 比“持仓离 δ 远”晚、而且掺了路径噪声；带直接看持仓离 δ 多远。这是解释，没有单独检验。</li>
</ul>
""")
# 11-18 第 206 步（用户："只赢多少 BP、只损多少 BP 的表现最好啊？"，"你待会儿做一下，但是你做之前先说一下原因吧"）：止盈 U、止损 L 分开设一页。本研究的设计。
# 数字读 p3/final_tpsl206/{table,early,judge}_sb.csv；图 = report/stop204_figs.py 的 fig_tpsl（tpsl_grid.png）。
_P6 = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_tpsl206"
_T6 = pd.read_csv(_P6 / "table_sb.csv")
_E6 = pd.read_csv(_P6 / "early_sb.csv")
_J6 = pd.read_csv(_P6 / "judge_sb.csv").set_index("rule")
assert abs(_T6[(_T6.rule == "每日 delta｜收盘") & (_T6.group == MAIN)].iloc[0].sd - FR.loc[DAILY].err) < 0.01
_GL = ["1bp", "2bp", "5bp", "10bp", "20bp", "50bp", "不设"]
_nm6 = lambda u_, l_, v_: f"止盈 {u_} 止损 {l_}｜{v_}"
_t6 = lambda u_, l_, v_, g_=MAIN: _T6[(_T6.rule == _nm6(u_, l_, v_)) & (_T6.group == g_)].iloc[0]
_SEL6 = {r_.split("｜")[1]: r_ for r_ in _E6[_E6.selected].rule}
assert set(_SEL6) == {"收盘", "每 30 分钟"} and set(_J6.index) == set(_SEL6.values())
_UL6 = {v_: (r_.split(" ")[1], r_.split(" ")[3].split("｜")[0]) for v_, r_ in _SEL6.items()}
_lb6 = lambda x_: x_.replace("bp", "")
TG6 = {v_: [[f"<b>{_lb6(u_)}</b>"] + ["—" if u_ == l_ == "不设" else _bd(sg(_t6(u_, l_, v_).d_score), _UL6[v_] == (u_, l_)) for l_ in _GL] for u_ in _GL]
       for v_ in ("收盘", "每 30 分钟")}
_e6 = _E6[_E6.rule.str.startswith("止盈 ")]
_top6 = {v_: g_.sort_values("score", ascending=False).head(3) for v_, g_ in _e6.groupby("version")}
_gap6 = {v_: float(t_.score.iloc[0] - t_.score.iloc[2]) for v_, t_ in _top6.items()}            # 早期样本上第 1 和第 3 名差多少
_shw6 = lambda r_: "止盈 " + r_.split(" ")[1] + "、止损 " + r_.split(" ")[3].split("｜")[0]
_x6 = _T6[_T6.rule.str.startswith("止盈 ")]
assert len(_x6) == 96 * 5
_pos6 = _x6[_x6.d_score > 0]
_np6 = {g_: int((_pos6.group == g_).sum()) for g_ in G4 + ["711 只三组合起来"]}
_all4 = [r_ for r_, g_ in _x6[_x6.group.isin(G4)].groupby("rule") if (g_.d_score > 0).all()]
_m30 = _x6[(_x6.group == MAIN) & _x6.rule.str.endswith("每 30 分钟")]
_tp_only = _m30[_m30.rule.str.contains("止损 不设")].d_score
_sl_only = _m30[_m30.rule.str.contains("止盈 不设")].d_score
_both20 = _m30[_m30.rule.apply(lambda r_: r_.split(" ")[1] in _GL[:5] and r_.split(" ")[3].split("｜")[0] in _GL[:5])].d_score
_a10, _b10 = _t6("10bp", "不设", "每 30 分钟"), _t6("10bp", "10bp", "每 30 分钟")
_s30, _sc = _SEL6["每 30 分钟"], _SEL6["收盘"]
_c711 = lambda r_: float(_J6.loc[r_].d_score_711)
assert _J6.loc[_s30].d_score == _J5.loc["两边 10bp｜每 30 分钟"].d_score and _UL6["每 30 分钟"] == ("10bp", "10bp")    # 选出的就是上一页的两边 10bp
assert _UL6["收盘"] == ("10bp", "1bp") and not _J6.both.any() and not _all4                                         # 下面的文字按这几条写的
assert _pos6.rule.str.endswith("每 30 分钟").all() and _np6["711 其余月份"] == 0 and _np6["711 只三组合起来"] == 0
assert _tp_only.max() < _both20.max() and _sl_only.max() < _tp_only.min() and _a10.sd > _b10.sd and _a10.trade_days < _b10.trade_days
_GN = _GL[:6]
_PR6 = [(a_, b_) for i_, a_ in enumerate(_GN) for b_ in _GN[i_ + 1:]]                 # 15 对：(U, L) 和对调的 (L, U)，前一个 U < L


def _mw(v_, g_):
    sc_ = _e6.set_index("rule").score if g_ is None else _x6[_x6.group == g_].set_index("rule").d_score
    return sum(sc_[_nm6(a_, b_, v_)] > sc_[_nm6(b_, a_, v_)] for a_, b_ in _PR6), len(_PR6)


_mwM, _mwA, _mwE = _mw("每 30 分钟", MAIN), _mw("每 30 分钟", "711 只三组合起来"), _mw("每 30 分钟", None)
_ec6 = _e6.set_index("rule").score
_r10 = {l_: float(_ec6[_sc] - _ec6[_nm6("10bp", l_, "收盘")]) for l_ in _GL}                 # 只在收盘、止盈 10bp 那一行，早期样本上比选出的差多少
_ul6 = lambda r_: (r_.split(" ")[1], r_.split(" ")[3].split("｜")[0])
_both10 = _m30[_m30.rule.apply(lambda r_: _ul6(r_)[0] in _GL[:4] and _ul6(r_)[1] in _GL[:5])].d_score
_u20 = _m30[_m30.rule.apply(lambda r_: _ul6(r_)[0] == "20bp" and _ul6(r_)[1] in _GL[:5])].d_score
for g_ in G4 + ["711 只三组合起来", None]:                                                      # 两边都设（1～20bp）的每一格都比只止盈的每一格好
    z_ = (_e6.assign(d_score=_e6.score) if g_ is None else _x6[_x6.group == g_])
    z_ = z_[z_.rule.str.endswith("每 30 分钟")]
    assert z_[z_.rule.apply(lambda r_: _ul6(r_)[0] in _GL[:5] and _ul6(r_)[1] in _GL[:5])].d_score.min() > z_[z_.rule.str.contains("止损 不设")].d_score.max(), g_
_sdd = [float(_t6("10bp", "10bp", "每 30 分钟", g_).sd - _t6("10bp", "不设", "每 30 分钟", g_).sd) for g_ in G4 + ["711 只三组合起来"]]
_ds6 = [float(_t6("10bp", "10bp", "每 30 分钟", g_).d_sd) for g_ in G4]
_dc6 = [float(_t6("10bp", "10bp", "每 30 分钟", g_).d_cvar5) for g_ in G4]
_dm6 = [float(_t6("10bp", "10bp", "每 30 分钟", g_).d_mean) for g_ in G4]
assert _mwM == (15, 15) and _mwA[0] >= 13 and _mwE[0] <= 4 and max(_sdd) < 0 and sum(d_ > 0 for d_ in _ds6) == 3 and _ds6[1] < 0 and min(_dc6) > 0
assert max(_r10["2bp"], _r10["20bp"]) < 0.05 and min(_r10["5bp"], _r10["50bp"], _r10["不设"]) > _r10["10bp"] > 1 and _both10.max() > _u20.max()
JT6 = [[("只在收盘：" if v_ == "收盘" else "每 30 分钟：") + _shw6(_SEL6[v_]), " / ".join(sg(float(s_), 1) for s_ in _J6.loc[_SEL6[v_]].d_score.split()),
        sg(_c711(_SEL6[v_]), 1), "过" if _J6.loc[_SEL6[v_]].crit1 else "没过", "过" if _J6.loc[_SEL6[v_]].crit2 else "没过"] for v_ in ("收盘", "每 30 分钟")]
_H6 = ["U＼L"] + [_lb6(l_) for l_ in _GL]
_TBL6 = ('<table class="wide small"><tr><th rowspan="2" style="width: 80px">止盈 U ＼ 止损 L</th><th colspan="7">只在收盘</th><th colspan="7">每 30 分钟</th></tr><tr>'
         + "".join(f'<th style="width: 36px">{_lb6(l_)}</th>' for l_ in _GL) * 2 + "</tr>"
         + "".join("<tr>" + f"<td>{TG6['收盘'][i_][0]}</td>" + "".join(f'<td class="n">{c_}</td>' for v_ in ("收盘", "每 30 分钟") for c_ in TG6[v_][i_][1:]) + "</tr>"
                   for i_ in range(len(_GL))) + "</table>")
sections.append(f"""
⟪tpsl⟫<h2>四（续）：止盈、止损分开设（本研究的设计）：U、L 各扫一遍</h2>
<p>第 ⟦res⟧ 页结果表放的是这张网格里 2016–2020 样本上每个频率得分前 2 名。上一页“两边都设”用同一个 U。这里止盈线 U、止损线 L 分开设：赚到 +U 或亏到 −L 就调回 δ，其余同上一页。U、L 各取 1、2、5、10、20、50bp 和不设，48 个组合 × 两个频率，每个频率在 2016–2020 起息的样本上按得分选一个。登记时预计止盈紧、止损松（U &lt; L）最好：雪球卖方大部分日子做多 gamma，该调的时候多半是行情一路走、没调的部分在赚钱，触发的是止盈（研究日志第 206 步）。</p>
{_TBL6}
<p class="note">711 只 1 月起息，2021 年以后。行 = 止盈 U，列 = 止损 L（bp）；格子里 = 得分差，比每日对冲（bp / 份）。粗体 = 2016–2020 样本上选出的组合。“不设”那一行 = 只设止损（第 ⟦stopL⟧ 页的累计版），“不设”那一列 = 只止盈，对角线 = 上一页的两边都设（这一行、这一列和对角线都跟原来逐份比过，差 &lt; 0.001bp）。</p>
<table class="wide"><tr><td class="lay" style="width: 335px">{img("tpsl_grid.png", 330)}<p class="note">711 只 1 月起息；横轴 = 对冲误差，纵轴 = 平均多赚，都跟每日对冲（★）比；点线 = 得分跟每日对冲相等。颜色 = U、L 谁紧；实心 = 每 30 分钟，空心 = 只在收盘；黑圈 = 选出的。只设止损的 12 个点对冲误差太大，不画。</p></td>
<td class="lay" style="padding-left: 8px">{table(["选出的组合", "四组得分差", "711 只合起来", "判定 1", "判定 2"], JT6, cls="small", text_cols=2)}
<p class="note">四组依次 = 711 只 1 月 / 7 月起息、另外 249 只、711 其余月份（第 ⟦method⟧ 页）。</p>
<ul>
<li><b>早期样本上没选出“止盈紧、止损松”</b>：每 30 分钟选出的是止盈、止损都 10bp，就是上一页的“两边都设 10bp”；2016–2020 样本上前三名（{"；".join(_shw6(r_) for r_ in _top6["每 30 分钟"].rule)}）得分只差 {_gap6["每 30 分钟"]:.1f}，U、L 对调的 {_mwE[1]} 对里 U &lt; L 那格更好的只有 {_mwE[0]} 对。2021 年以后反过来：711 只 1 月起息 {_mwM[0]} 对都是 U &lt; L 更好，711 只合起来 {_mwA[0]} 对；但这是事后看到的，早期样本上不是这样，不能拿来选。只在收盘选出{_shw6(_sc)}；那一行里止损 2、20bp 跟它只差 {max(_r10["2bp"], _r10["20bp"]):.2f}，10bp 差 {_r10["10bp"]:.1f}，5bp、50bp、不设差 {_r10["5bp"]:.1f}、{_r10["50bp"]:.1f}、{_r10["不设"]:.1f}。</li>
<li><b>还是没过判定</b>：两个都没过判定 1。整张网格 96 条 × 五组共 {len(_x6)} 个得分差，正的 {len(_pos6)} 个，都是每 30 分钟：另外 249 只 {_np6["另外 249 只 1 月起息"]} 个（那组里每 30 分钟调到 δ 本身就高 {f0(_d30_249)}），711 只 7 月起息 {_np6["711 7 月起息"]} 个，711 只 1 月起息 {_np6["711 1 月起息"]} 个，711 其余月份和 711 只合起来 0 个。没有一个组合四组都赢。</li>
<li><b>两边都要设；U 到 20bp 就差了</b>：每 30 分钟（711 只 1 月起息），只止盈 {sg(_tp_only.max())}～{sg(_tp_only.min())}，只止损 {sg(_sl_only.max())}～{sg(_sl_only.min())}；两边都设、U 在 1～10bp、L 在 1～20bp 是 {sg(_both10.min())}～{sg(_both10.max())}，U = 20bp 那一行 {sg(_u20.max())}～{sg(_u20.min())}。U、L 都在 1～20bp 的每一格，在四组、711 只合起来和早期样本上都比任何一个只止盈的格子好。止盈 10bp 加上止损 10bp，调仓天数 {f0(_a10.trade_days)} → {f0(_b10.trade_days)}，对冲误差在四组和 711 只合起来都少（{f0(-max(_sdd))}～{f0(-min(_sdd))}）。可能的原因：只止盈时，震荡把偏离盈亏压成负的，后面行情再走得先赚回来才到 +U；加上止损，亏到 −L 就调回 δ、清零，下一段能及时止盈（解释，没有单独检验）。</li>
<li><b>标准差多了，最差 5% 合约好了</b>：每 30 分钟选出的跟上一页两边 10bp 是同一条规则：对冲误差四组里 {sum(d_ > 0 for d_ in _ds6)} 组变大（711 只 7 月起息少 {-_ds6[1]:.1f}），最差 5% 合约的平均四组都更好（{sg(min(_dc6))}～{sg(max(_dc6))}），平均多赚四组 {sg(min(_dm6), 1)}～{sg(max(_dm6), 1)}。</li>
</ul></td></tr></table>
""")
# 11-19 用户："放进报告"（第 214a 步 LASSO 带单独一页）：数、断言在 report/lasso214_section.py（只读第 214a 步的输出）；图 = report/lasso214_figs.py（lasso_sb.png）。
import sys as _sys
_sys.path.insert(0, str(ROOT / "report"))
import lasso214_section as _L214
_LD = _L214.data("sb", FR, DAILY)
_LI, _LC = _LD["sel"]["盘中"], _LD["sel"]["收盘"]
_lg = {g_["alpha"]: g_ for g_ in _LD["grid"]}
_lpass = [a_ for a_ in _L214.ALPHAS if _lg[a_]["盘中"]["both"]]
assert _lpass == [0.002, 0.005, 0.01, 0.02] and not any(_lg[a_]["收盘"]["both"] for a_ in _L214.ALPHAS)          # 下面的文字按这几条写的
assert _LI["alpha"] == 0.02 and _LC["alpha"] == 0.1 and _LI["c1"] and _LI["c2"] and _LC["c1"] and not _LC["c2"]
_l05 = _lg[0.05]["盘中"]
assert sum(d_ < 0 for d_ in _l05["d4"]) == 3 and _l05["early"] < 0 < _lg[0.01]["盘中"]["early"] < _lg[0.02]["盘中"]["early"]
assert 1.5 < _LI["lo"] / _LI["ww100"][1] and _LI["hi"] / _LI["ww100"][0] < 3          # "约 2～3 倍"
assert _LI["dn"] > 5 * _LI["up"] > 0 and _LI["s711"] > 0 and _LI["m711"] > 1.5 * _LI["s711"]
_LGN = {"711 1 月起息": "711 只 1 月起息", "711 7 月起息": "711 只 7 月起息", "另外 249 只 1 月起息": "另外 249 只", "711 其余月份": "711 只其余月份"}
_lbad = [(_LGN[g_], abs(_LC["slope"][G4.index(g_)]), abs(_LC["slope_base"][G4.index(g_)])) for g_ in _LC["bad_slope"]]
assert [b_[0] for b_ in _lbad] == ["711 只 7 月起息", "711 只其余月份"]
_lj = lambda c1_, c2_: ("过" if c1_ else "没过") + " / " + ("过" if c2_ else "没过")
_l4 = lambda d_: " / ".join(sg(x_, 1) for x_ in d_)
_lb = lambda s_, on: f"<b>{s_}</b>" if on else s_
_LTB = ('<table class="small"><tr><th rowspan="2" style="width: 30px">α</th><th colspan="3">只在收盘</th><th colspan="3">每 30 分钟</th></tr><tr>'
        + '<th style="width: 62px">半宽中位数</th><th style="width: 42px">早期样本</th><th style="width: 46px">2021 年以后</th>' * 2 + "</tr>"
        + "".join("<tr>" + f'<td>{_lb(f"{a_:g}", a_ in (_LI["alpha"], _LC["alpha"]))}</td>'
                  + "".join(f'<td class="n">{_lb(c_, bool(np.isclose(a_, _LD["sel"][v_]["alpha"])))}</td>'
                            for v_ in _L214.VERS for c_ in (_L214.wfmt(_lg[a_][v_]["lo"], _lg[a_][v_]["hi"]) + "%", sg(_lg[a_][v_]["early"], 1), sg(_lg[a_][v_]["d4"][0], 1)))
                  + "</tr>" for a_ in _L214.ALPHAS) + "</table>")
_LRF = _LD["ref"]
_LS = [[f"LASSO 带 α{_LI['alpha']:g}，每 30 分钟（选出）", _l4(_LI["d4"]), sg(_LI["d711"], 1), sg(_LI["gain"], 1), f0(_LI["err"]), f0(_LI["cost"]), f0(_LI["trades"]), _lj(_LI["c1"], _LI["c2"])],
       [f"LASSO 带 α{_LC['alpha']:g}，只在收盘（选出）", _l4(_LC["d4"]), sg(_LC["d711"], 1), sg(_LC["gain"], 1), f0(_LC["err"]), f0(_LC["cost"]), f0(_LC["trades"]), _lj(_LC["c1"], _LC["c2"])]]
_LS += [[f"参照：{nm_}", _l4(_LRF[r_]["d4"]), sg(_LRF[r_]["d711"], 1), sg(_LRF[r_]["gain"], 1), f0(_LRF[r_]["err"]), f0(FR.loc[r_].cost), f0(FR.loc[r_].trades), _lj(_LRF[r_]["c1"], _LRF[r_]["c2"])]
        for r_, nm_ in ((A, "盘中推荐（WW 带 γ100，每 30 分钟）"), (B, "收盘推荐（WW 带 γ1000，只在收盘）"), (INTRA_D, "每 30 分钟调到 δ"))]
assert abs(_LD["base_err"] - ERR_D) < 0.01 and abs(_LD["base_cost"] - r_d.cost) < 0.01 and abs(_LD["base_trades"] - r_d.trades) < 0.01
sections.append(f"""
⟪lasso⟫<h2>四（续）：LASSO 带（Cont–Vuletić 2025）：手续费当惩罚项，解出来是一条只随波动率变宽的带</h2>
<p><b>做法</b>：原文每一步做局部风险最小化，把手续费写成持仓变化的惩罚项（式 20），α 是惩罚的权重。只有股票一种工具时，解是一条不交易带：中心是最小方差的持仓，半宽 = α × 平均费率 ÷（2 × 一步收益的方差），出带调到带边。我们的模型里中心就是 δ、一步方差 = σ²Δt，所以<b>带宽只随当天的 σ 变</b>，不看 gamma 和剩余期限（WW 带看 gamma，第 ⟦band⟧ 页）；每 30 分钟版同一个 α 宽 9 倍。α 取 0.001～1 共 10 档（含原文的 0.01～0.2），在 2016–2020 起息的样本上按得分每个频率选一个。</p>
<table class="wide"><tr><td class="lay" style="width: 375px">{img("lasso_sb.png", 370)}<p class="note">711 只 1 月起息，2021 年以后，都跟每日对冲（★）比。点线 = 得分跟每日对冲相等；黑圈 = 选出的 α；菱形 = 参照（第 ⟦res⟧ 页的规则）。</p></td>
<td class="lay" style="padding-left: 8px">{_LTB}
<p class="note">得分差，比每日对冲（bp / 份）。早期样本 = 2016–2020 起息（选 α 用）；2021 年以后 = 711 只 1 月起息。半宽中位数 = 早期样本两段数据各算一个中位数（% 名义本金；WW γ100 是 {_L214.wfmt(*_LI["ww100"])}%）。粗体 = 选出的。</p></td></tr></table>
{table(["", "四组得分差", "711 只三组合起来", "平均多赚", "对冲误差", "交易成本", "调仓天数", "判定 1 / 2"], _LS, cls="wide small", text_cols=1, widths=[190, 150, 70, 56, 56, 56, 56, 60])}
<p class="note">四组依次 = 711 只 1 月 / 7 月起息、另外 249 只、711 其余月份，2021 年以后，比每日对冲的得分差；711 只三组合起来 = 711 只的 1 月、7 月起息和其余月份三组合在一起的得分差；平均多赚、对冲误差、交易成本、调仓天数 = 711 只 1 月起息（同第 ⟦res⟧ 页；每日对冲是 0、{f0(ERR_D)}、{f0(r_d.cost)}、{f0(r_d.trades)}）。参照行各自跟每日对冲比，不是跟 LASSO 带比。</p>
<ul>
<li><b>每 30 分钟：两条判定都过</b>。选出 α = {_LI["alpha"]:g}，四组得分差 {_l4(_LI["d4"])}，711 只三组合起来得分差 {sg(_LI["d711"], 1)}（均值 {sg(_LI["m711"], 1)}、标准差 {sg(_LI["s711"], 1)}）。α = {"、".join(f"{a_:g}" for a_ in _lpass)} 都过两条判定。多赚的主要在股价跌的合约上：711 只三组合起来，涨的 {_LI["n_up"]:,} 份 {sg(_LI["up"], 1)}、跌的 {_LI["n_dn"]:,} 份 {sg(_LI["dn"], 1)}；最差 5% 合约 {sg(_LI["cv711"], 1)}。</li>
<li><b>α 再大一档就变差</b>：每 30 分钟 α = 0.05 时四组 {_l4(_l05["d4"])}。早期样本上也是 0.01、0.02 最好（{sg(_lg[0.01]["盘中"]["early"], 1)}、{sg(_lg[0.02]["盘中"]["early"], 1)}），到 0.05 就是 {sg(_l05["early"], 1)}：选出的 α 不是事后挑的，但离变差只有一档。α = 0.02 的半宽中位数 {_L214.wfmt(_LI["lo"], _LI["hi"])}%，是 WW γ100 的约 2～3 倍；0.05 是 {_L214.wfmt(_l05["lo"], _l05["hi"])}%。</li>
<li><b>只在收盘：判定 2 没过</b>。选出 α = {_LC["alpha"]:g}，四组 {_l4(_LC["d4"])}（判定 1 过），但 {"、".join(n_ for n_, _, _ in _lbad)}两组的剩余 delta 暴露比每日对冲大（|β| {"、".join(f"{a_:.0f} 对 {b_:.0f}" for _, a_, b_ in _lbad)}）。</li>
<li><b>没检验的部分</b>：原文用生成模型（VolGAN，要用期权的隐含波动率曲面）定中心；个股没有期权，这里中心用 δ，只检验了带宽的形状。原文用 AIC 选 α，只有一种工具时 AIC 总选最小的，改成按早期样本得分选。冲击不进带宽，评价照默认成本算冲击。</li>
<li><b>推荐不变</b>：第 214 步事先定的，两条判定都过也要先跟带教商量再换。</li>
</ul>
""")
# 11-18 第 207 步（用户："如果要是预测到有一些这种大的什么隔夜的……然后你去把这个敞口抹掉……我主要可能关注一下这个标准差"）：隔夜大跳空的上限检查一页。
# 数字、assert 都在 report/gap207_section.py；图 = report/gap207_figs.py（gap207.png）。
# 11-18 第 208 步：用户"你也不要去开什么上帝视角"——第 207 步的两页撤掉（report/gap207_section.py 留着，结果在研究日志）
# 11-15 晚用户："不同规则对比那里没必要分析了，展示一下结果就可以了，然后分析的话就重点分析推荐的规则吧，看看什么情况下用这个推荐的也许会有风险？什么情况下用推荐的改善的很多"：
# 对比页只留结果；这一页只分析两条推荐。711 只 1 月起息按情况分组，每组报 推荐 − 每日对冲 的平均、比每日对冲差的份数占比、单份差值的 5% 分位；
# 原因用每日对冲的成交天数、成本和 base_decomp 的拆分（多赚 = 偏离盈亏 + 省下的成本）。成交额 = 起息前 20 日日均成交额（base_decomp 的 adv0），每批里三等分
# （全样本三等分会把"哪一年"混进来：盘中推荐的差别在批内小得多，见研究日志 11-15 晚）。都是事后分组，只解释、不挑规则。
BDC = pd.read_csv(P30 / "base_decomp.csv")
assert len(BDC) == len(CT) and (BDC.set.values == CT.set.values).all()
_ki = CT.ki.astype(bool).values
_hiv = (CT.rv > CT.sigma0).values
_liq = np.full(len(CT), "", dtype=object)
for _w, _ix in CT[_m].groupby("window").groups.items():
    _liq[np.asarray(_ix)] = np.asarray(pd.qcut(BDC.adv0.values[np.asarray(_ix)], 3, labels=["低", "中", "高"]).astype(str))
CONDS = [("敲入过", _m & _ki), ("没敲入", _m & ~_ki), ("股价涨", _up), ("股价跌", _dn), ("实现 vol 高于报价", _m & _hiv), ("实现 vol 不高于报价", _m & ~_hiv),
         ("成交额低", _m & (_liq == "低")), ("成交额中", _m & (_liq == "中")), ("成交额高", _m & (_liq == "高"))]
_dd = lambda r_: PX[r_].astype(np.float64) - PX[DAILY].astype(np.float64)
_cd = lambda r_, s_: float(_dd(r_)[s_].mean())
for r_ in FR.index:
    if r_ != DAILY:
        assert abs(_cd(r_, _m) - FR.loc[r_].gain) < 0.05, (r_, _cd(r_, _m), FR.loc[r_].gain)          # 6 批各 711 份：合约平均 = 批平均


def _st(r_, s_):
    x_ = _dd(r_)[s_]
    return float(x_.mean()), float((x_ < 0).mean()), float(np.percentile(x_, 5))   # 多赚、比每日对冲差的占比、单份差值 5% 分位


ST = {(nm_, r_): _st(r_, s_) for nm_, s_ in [("全部", _m)] + CONDS for r_ in (A, B)}
CR = [[f"{nm_}（{s_.sum() / _m.sum():.0%}）"] + [v_ for r_ in (A, B) for v_ in (sg(ST[(nm_, r_)][0], 1), pct(ST[(nm_, r_)][1]), sg(ST[(nm_, r_)][2]))]
      for nm_, s_ in [("全部", _m)] + CONDS]


def _dec(p, f_, i_, s_):
    g_ = float((BDC[p] - BDC.total)[s_].mean())
    sv = float(((BDC.fee + BDC.impact) - (BDC[f_] + BDC[i_]))[s_].mean())
    return g_, sv, g_ - sv                                               # 多赚、省下的成本、偏离盈亏


DA = {nm_: _dec("p_A", "fee_A", "imp_A", s_) for nm_, s_ in CONDS}
DB = {nm_: _dec("p_B", "fee_B", "imp_B", s_) for nm_, s_ in CONDS}
assert all(abs(DA[nm_][0] - _cd(A, s_)) < 0.05 and abs(DB[nm_][0] - _cd(B, s_)) < 0.05 for nm_, s_ in CONDS)     # base_decomp 跟 pnl.npz 一致
TD = {nm_: (float(BDC.td_base[s_].mean()), float((BDC.fee + BDC.impact)[s_].mean())) for nm_, s_ in CONDS}
KI_DN = float(_ki[_dn].mean())
_oc = lambda r_, o_: _cd(r_, _m & (CT.outcome.values == o_))
_wg = lambda r_, w_: float(WIN[(WIN.rule == r_) & (WIN.window == w_)].gain.iloc[0])
_wm = lambda w_: _m & (CT.window.astype(str).values == w_)
KI24 = float(_ki[_wm("2024")].mean())
KO25 = float((CT.outcome.values[_wm("2025")] == L1).mean())
N_LIQ_B = sum(_cd(B, _wm(w_) & (_liq == "低")) > _cd(B, _wm(w_) & (_liq == "高")) for w_ in YEARS)
sections.append(f"""
⟪cond⟫<h2>四（续）：两条推荐规则：什么情况下改善多、什么情况下有风险</h2>
<p>711 只 1 月起息的 {int(_m.sum())} 份合约按几种情况分组（括号里是份数占比），每组看"推荐规则 − 每日对冲"：平均多赚、比每日对冲差的份数占比、单份差值从小到大第 5% 的那一份（单份合约可能差多少）。股价涨 / 跌 = 合约结束那天的收盘价高于 / 不高于期初价；成交额 = 起息前 20 日日均成交额，在每批里三等分。</p>
{table(["情况", "盘中推荐：多赚", "比每日对冲差", "单份 5% 分位", "收盘推荐：多赚", "比每日对冲差", "单份 5% 分位"], CR, cls="wide", hl=lambda i, r: "tot" if i == 0 else "", text_cols=1, widths=[170, 80, 80, 80, 80, 80, 80])}
<h3>什么情况下改善多</h3>
<ul>
<li><b>敲入过的合约</b>：盘中推荐 {sg(DA["敲入过"][0], 1)}、收盘推荐 {sg(DB["敲入过"][0], 1)}；股价跌的合约多赚也是这个原因（{KI_DN:.0%} 敲入过）。敲入以后 gamma 大，每日对冲几乎天天调：平均 {f0(TD["敲入过"][0])} 天有成交、成本 {f0(TD["敲入过"][1], 1)}bp（没敲入的 {f0(TD["没敲入"][0])} 天、{f0(TD["没敲入"][1], 1)}bp）。盘中推荐多出来的几乎都是偏离盈亏（{sg(DA["敲入过"][2], 1)}，省下的成本 {sg(DA["敲入过"][1], 1)}）：开盘按跳空调仓、当天跳空部分回吐（第 ⟦gain⟧ 页）；收盘推荐是偏离盈亏 {sg(DB["敲入过"][2], 1)} 加省下的成本 {sg(DB["敲入过"][1], 1)}。按结局：敲入后敲出 {sg(_oc(A, LKK), 1)} / {sg(_oc(B, LKK), 1)}，到期已敲入 {sg(_oc(A, LKI), 1)} / {sg(_oc(B, LKI), 1)}（第 ⟦out2⟧ 页）；按批次：2024 年那批 {KI24:.0%} 敲入过，{sg(_wg(A, "2024"), 1)} / {sg(_wg(B, "2024"), 1)}（第 ⟦batch⟧ 页）。</li>
<li><b>收盘推荐在实现 vol 高于报价时</b>多赚 {sg(DB["实现 vol 高于报价"][0], 1)}（不高于时 {sg(DB["实现 vol 不高于报价"][0], 1)}），差别在偏离盈亏（{sg(DB["实现 vol 高于报价"][2], 1)} 对 {sg(DB["实现 vol 不高于报价"][2], 1)}）；在成交额低的股票上也多（{sg(DB["成交额低"][0], 1)} / {sg(DB["成交额中"][0], 1)} / {sg(DB["成交额高"][0], 1)}，{N_LIQ_B} / {len(YEARS)} 批都是低的那组多）。盘中推荐在这两种分法下差别小，按批也不稳。</li>
</ul>
<h3>什么情况下有风险</h3>
<ul>
<li><b>盘中推荐单份合约的结果变化大</b>：{pct(ST[("全部", A)][1])} 的合约比每日对冲差，单份差值的 5% 分位是 {sg(ST[("全部", A)][2])}bp（收盘推荐 {sg(ST[("全部", B)][2])}bp）。好处要靠很多份合约平均出来，按批算的 95% 区间含 0（第 ⟦batch⟧ 页）。</li>
<li><b>什么都没发生的合约几乎没好处</b>：没敲入的合约里盘中推荐只多 {sg(DA["没敲入"][0], 1)}，{pct(ST[("没敲入", A)][1])} 比每日对冲差。第 1 个月就敲出居多的年份更明显：2025 年那批 {KO25:.0%} 第 1 个月敲出，盘中推荐 {sg(_wg(A, "2025"), 1)}、收盘推荐 {sg(_wg(B, "2025"), 1)}。股价横着走到期（没敲入也没敲出）的合约，盘中推荐 {sg(_oc(A, LM0), 1)}。</li>
<li><b>跳空不回吐的日子</b>：收盘封在涨跌停的日子，盘中推荐开盘已经调了仓、跳空没有回吐，这些日子合起来是亏的（第 ⟦gain⟧ 页）。</li>
<li><b>成交</b>：盘中推荐假设开盘那一笔按开盘价成交；盘中每笔多付约 5bp，就不再四组都比每日对冲好。</li>
<li><b>收盘推荐</b>：另外 249 只那组得分比每日对冲低 {f0(-_jd(B, G4[2], "d_score"), 1)}，有两组判定 2 没过（第 1 页）；成交额高的股票只多 {sg(DB["成交额高"][0], 1)}，{pct(ST[("成交额高", B)][1])} 比每日对冲差。</li>
</ul>
<p class="note">敲没敲入、涨没涨、实现 vol 高不高都是事后才知道的，只用来解释好处从哪来；成交额虽然起息时就知道，但这里是在评价样本上事后看的，不能直接拿来挑规则。</p>
""")
best_ml = ml.sort_values("score_d", ascending=False).head(3)
# 网络的合理性判据（第 170 步；2021 年以后真实合约每天收盘的状态，每个种子单独算）——原来在训练曲线那页，11-15 那页删了，表挪到机器学习结果页
SCR = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_nnreport" / "screen_all.csv")
BS6 = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_nnreport" / "bandstats_v6.csv")      # 只用它的 ww_half_med（WW γ1000 在同一批日子上的半宽，跟 _v6 无关）
rst, HS_ = [], []
for lab, h in (("不交易带 _v11", CRN[(CRN.family == "v11") & (CRN.conv == "收盘")]),
               ("不交易带 _v5", SCR[(SCR.family == "v5") & SCR.method.str.match(r"ntb_cao_s\d_v5$")])):          # 11-16：去漂移那类也加上
    rng = lambda c, k=100, nd=1, suf="%": f"{f0(h[c].min() * k, nd)}{suf}–{f0(h[c].max() * k, nd)}{suf}"
    HS_.append(h.half_med)
    rst.append([lab, f"{len(h)}", rng("half_med"), f"{h.delta_in_band.min():.0%}–{h.delta_in_band.max():.0%}", rng("rho_half_ww", 1, 2, ""), rng("offset_over_half", 1, 2, ""),
                f"{int(((h.delta_in_band >= 0.5) & (h.rho_half_ww >= 0.3) & (h.offset_over_half <= 0.25)).sum())} / {len(h)}"])          # 11-16：只按这三条数（reasonable 还含另两条）
HMIN, HMAX = float(min(x.min() for x in HS_)), float(max(x.max() for x in HS_))
sections.append(f"""
⟪resreg⟫<h2>四（续）：回归和机器学习</h2>
<h3>回归</h3>
{table(H5n, t2, cls="wide small", hl=hlrule, text_cols=1, widths=[260] + [None] * (len(H5n) - 1))}
<p class="note">列同第 ⟦res⟧ 页（没有"类别"、"持仓 − δ"两列）。回归给出带的中心，外面都套 WW γ1000 的带。</p>
""")
# 11-15 晚用户："1415两页合并"：机器学习接在回归后面，同一页
sections[-1] += f"""
⟪resml⟫<h3>机器学习</h3>
{table(H5n, t3, cls="wide small", hl=hlrule, text_cols=1, widths=[260] + [None] * (len(H5n) - 1))}
<p class="note">列同第 ⟦res⟧ 页（没有"类别"、"持仓 − δ"两列）。网络的名字写的是它在什么行情上训的（第 ⟦nn⟧ 页）；HedgeNet 和真实训·去漂移只有"只在收盘"版。</p>
<h3>学出来的带合不合理（第 ⟦nn⟧ 页的三条合理性检查）</h3>
{table(["网络（按收盘状态检查）", "种子数", "半宽中位数（按股数）", "δ 在带里的天（≥ 50%）", "半宽跟 WW 半宽的秩相关（≥ 0.3）", "带中点偏离 δ 的中位数 ÷ 半宽中位数（≤ 0.25）", "三条都过的种子"], rst, cls="wide small", text_cols=1, widths=[175, 40, 100, 80, 120, 110, 65])}
<p class="note">每个种子单独算，报范围。同一批日子（2021 年以后真实合约每天收盘的状态）上 WW γ1000 的半宽中位数是 {f1(BS6.ww_half_med.iloc[0] * 100)}%，网络是它的 {f1(HMIN / BS6.ww_half_med.iloc[0])}–{f1(HMAX / BS6.ww_half_med.iloc[0])} 倍。没有一个种子三条都过，所以网络只用来比较；「模拟训」的两种调仓频率是同一组网络，只查一次；带的形状见第 ⟦nngrid⟧、⟦nnpath⟧ 页。</p>
"""

# ───────────────────────── 第 11 页：按起息批次 ─────────────────────────
wt = []
for r in (A, B):                                                       # 11-16 用户"按这个改"：表只留两条推荐的多赚（其余三行后面没用到）
    w = WIN[WIN.rule == r].set_index("window")
    wt.append([NAME[r] + "：多赚"] + [sg(w.loc[y].gain, 1) for y in YEARS] + [sg(FR.loc[r].gain, 1)])
wd = WIN[WIN.rule == DAILY].set_index("window")
wa, wb = WIN[WIN.rule == A].set_index("window"), WIN[WIN.rule == B].set_index("window")
negA = [YL[y] for y in YEARS if wa.loc[y].gain <= 0]
negB = [YL[y] for y in YEARS if wb.loc[y].gain <= 0]
tnA = [YL[y] for y in YEARS if wa.loc[y].dcvar5 < 0]
tnB = [YL[y] for y in YEARS if wb.loc[y].dcvar5 < 0]


assert abs(_ci(wa.gain)[0] + _ci(wa.gain)[1] - 2 * FR.loc[A].gain) < 1e-6        # 区间中点就是第 1 页的平均多赚
# 11-15 晚用户："最后三页这个逻辑……梳理一下……2025年到底是怎么回事啊什么的，我觉得没有讲清楚吧"：
# 顺序改成 钱从哪来（gain）→ 按批次（batch）→ 按结局（out1）；按批次这页讲 2024 为什么赚得多、2025 为什么亏（数字都在这里算，跟 extra.csv / base_decomp 对得上）
_X5b = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_gain195" / "extra.csv")
_xp = lambda rr, part, w_: float(_X5b[(_X5b.rule == rr) & (_X5b.what == "按成交时点") & (_X5b.part == part) & (_X5b.state == "全部")][w_].iloc[0])
_w25 = _wm("2025")
_k1all = CT.outcome.values == L1                                     # 第 1 个月就敲出
_gA = (BDC.p_A - BDC.total).values
_gB = (BDC.p_B - BDC.total).values
_svA = ((BDC.fee + BDC.impact) - (BDC.fee_A + BDC.imp_A)).values
_svB = ((BDC.fee + BDC.impact) - (BDC.fee_B + BDC.imp_B)).values
_k1, _k46 = _w25 & (CT.outcome.values == L1), _w25 & (CT.outcome.values == CATS[2])
Y25 = dict(ko1=float((CT.outcome.values[_w25] == L1).mean()), ki=float(_ki[_w25].mean()), life=float(CT.end_day.values[_w25].mean()),
           rv=float(CT.rv.values[_w25].mean()) * 100, s0=float(CT.sigma0.values[_w25].mean()) * 100, up=float(np.expm1(CT.own.values[_w25]).mean()) * 100,
           d=float(BDC.total.values[_w25].mean()), gA=float(_gA[_w25].mean()), svA=float(_svA[_w25].mean()), gB=float(_gB[_w25].mean()), svB=float(_svB[_w25].mean()),
           n1=int(_k1.sum()), a1=float(_gA[_k1].mean()), sh1=float(_gA[_k1].sum() / _gA[_w25].sum()),
           n46=int(_k46.sum()), a46=float(_gA[_k46].mean()), sh46=float(_gA[_k46].sum() / _gA[_w25].sum()))
assert abs(Y25["gA"] - _wg(A, "2025")) < 0.05 and abs(Y25["gB"] - _wg(B, "2025")) < 0.05 and abs(Y25["d"] - float(wd.loc["2025"].pnl)) < 0.05
_PART = ("带过来的差（昨天收盘持仓的差）", "开盘那一笔", "10:00–14:30 各笔")
assert abs(sum(_xp("A", p_, "2025") for p_ in _PART) - (Y25["gA"] - Y25["svA"])) < 0.5      # 三部分 ≈ 偏离盈亏（差的是资金成本差）
sections.append(f"""
⟪batch⟫<h2>六、按起息批次：每批的多赚拆成同样几块</h2>
{img("batch_parts.png", 560)}
{table(["规则（起息批次）", *[YL[y] for y in YEARS], "平均"], wt, cls="wide small", hl=lambda i, r: "hl" if i < 1 else "hb")}
<p class="note">711 只 1 月起息，bp / 份。上图每批两根柱：左 = 盘中推荐，右 = 收盘推荐；颜色同第 ⟦gain⟧ 页，黑色短横 = 多赚合计（没画的资金成本差每批不到 0.4）。下图：每批敲入过、第 1 个月就敲出的合约占比。</p>
<ul>
<li><b>橙色（开盘那一笔）大体跟着敲入走</b>：敲入多的 2022（{_ki[_wm("2022")].mean():.0%}）、2024（{KI24:.0%}）两批 {sg(_xp("A", "开盘那一笔", "2022"), 1)}、{sg(_xp("A", "开盘那一笔", "2024"), 1)}；敲入少的 2023（{_ki[_wm("2023")].mean():.0%}）、2025（{_ki[_wm("2025")].mean():.0%}）只有 {sg(_xp("A", "开盘那一笔", "2023"), 1)}、{sg(_xp("A", "开盘那一笔", "2025"), 1)}。也有例外：2021 年敲入 {_ki[_wm("2021")].mean():.0%}，有 {sg(_xp("A", "开盘那一笔", "2021"), 1)}；近 1 年那批敲入 {_ki[_wm("last1y")].mean():.0%}，是 {sg(_xp("A", "开盘那一笔", "last1y"), 1)}。敲入过的合约平均存续 {f0(CT.end_day.values[_m & _ki].mean())} 个交易日、没敲入的 {f0(CT.end_day.values[_m & ~_ki].mean())} 个，敲入多的批次也是活得久的批次，两者分不开；6 批也太少，只能看出大致关系。</li>
<li><b>收盘推荐只有深色一块加省下的成本</b>：深色那块本身 {sum(_xp("B", "带过来的差（昨天收盘持仓的差）", y) > 0 for y in YEARS)} / {NY} 批为正（只有 2025 年 {sg(_xp("B", "带过来的差（昨天收盘持仓的差）", "2025"), 1)}），2024 年 {sg(_xp("B", "带过来的差（昨天收盘持仓的差）", "2024"), 1)} 最大；省下的成本每批再加 {sg(min(_svB[_wm(y)].mean() for y in YEARS), 1)} 到 {sg(max(_svB[_wm(y)].mean() for y in YEARS), 1)}。</li>
<li><b>两头最极端的是 2024 年那批（{sg(_wg(A, "2024"), 1)} / {sg(_wg(B, "2024"), 1)}）和 2025 年那批（{sg(_wg(A, "2025"), 1)} / {sg(_wg(B, "2025"), 1)}）</b>：2024 年那批占两条推荐 6 批合计多赚的一半左右（{f0(_wg(A, "2024"), 1)} / {f0(sum(_wg(A, y) for y in YEARS), 1)}、{f0(_wg(B, "2024"), 1)} / {f0(sum(_wg(B, y) for y in YEARS), 1)}）。后两页一页一批，用同样的几块看是哪些日子、什么行情赚的亏的。</li>
</ul>
""")
sections.append(f"""
⟪y2025old⟫<h2>六（续）：2025 年那批（2025-01-02 起息）为什么两条推荐都亏</h2>
{img("gain195.png", 600)}
<p class="note">偏离盈亏按起息批次拆开，颜色同第 ⟦gain⟧ 页的图：左 = 盘中推荐，右 = 收盘推荐（只有前一天留下的持仓差）。</p>
<div class="box"><ul>
<li><b>行情</b>：起息后股价整体往上走（结束时平均 {Y25["up"]:+.1f}%），{Y25["ko1"]:.0%} 的合约第 1 个月就敲出，平均只活 {f0(Y25["life"])} 天，敲入过的只有 {Y25["ki"]:.1%}（上一页下图）。实现 vol {f0(Y25["rv"], 1)}% 低于报价 {f0(Y25["s0"], 1)}%，每日对冲本身每份 {sg(Y25["d"])}。</li>
<li><b>盘中推荐 {sg(Y25["gA"], 1)}</b>（左图 2025 那一列）：橙色的开盘那一笔只有 {sg(_xp("A", "开盘那一笔", "2025"), 1)}（2024 年 {sg(_xp("A", "开盘那一笔", "2024"), 1)}），这一笔赚得最多的是已敲入、股价又回到期初价附近的日子（第 ⟦gain⟧ 页），而这批几乎没有合约敲入；紫色的盘中各笔 {sg(_xp("A", "10:00–14:30 各笔", "2025"), 1)}：盘中调完仓，价格继续往同一个方向走到收盘，提前调反而吃亏；深色的前一天留下的持仓差 {sg(_xp("A", "带过来的差（昨天收盘持仓的差）", "2025"), 1)}：第二天价格往回走。偏离盈亏合计 {sg(Y25["gA"] - Y25["svA"], 1)}，省下的成本 {sg(Y25["svA"], 1)} 抵不过。亏损里 {Y25["sh1"]:.0%} 来自第 1 个月就敲出的 {Y25["n1"]} 份（每份 {sg(Y25["a1"], 1)}；这类合约只活 21 天、不会敲入，全部批次平均也只有 {sg(_cd(A, _m & _k1all), 1)}，2025 年又碰上盘中单边走），{Y25["sh46"]:.0%} 来自第 4–6 个月敲出的 {Y25["n46"]} 份（每份 {sg(Y25["a46"], 1)}）。</li>
<li><b>收盘推荐 {sg(Y25["gB"], 1)}</b>（右图 2025 那一列）：只在收盘调，没有盘中各笔那部分亏损；前一天留下的持仓差 {sg(Y25["gB"] - Y25["svB"], 1)}，被省下的成本 {sg(Y25["svB"], 1)} 抵掉大半。</li>
<li>近 1 年那批（2025-10-30 起息）情况类似但轻：盘中推荐 {sg(_wg(A, "last1y"), 1)}、收盘推荐 {sg(_wg(B, "last1y"), 1)}。</li>
</ul></div>
""")

# ───────────────────────── 归因（11-15 用户："归因什么的，报价vol和realized vol也没写吧"：拆成两页，第一页讲报价 vol、实现 vol 和每日对冲的盈亏） ─────────────────────────
_CT = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_report30" / "contracts.csv", dtype={"window": str, "code": str})
_cm = (_CT.grp == MAIN).values
_rat = (_CT.rv / _CT.sigma0).values[_cm]
_VB = pd.DataFrame(dict(b=pd.qcut(_rat, 5, labels=False), s0=_CT.sigma0.values[_cm] * 100, rv=_CT.rv.values[_cm] * 100))          # 同 final_report30 的五档（pd.qcut）
_VB = pd.concat([_VB.groupby("b").agg(n=("s0", "size"), s0=("s0", "mean"), rv=("rv", "mean")),
                 pd.DataFrame(dict(n=[len(_VB)], s0=[_VB.s0.mean()], rv=[_VB.rv.mean()]), index=[-1])])
assert all(int(_VB.loc[int(x.b)].n) == int(x.n) for _, x in RVD.iterrows())              # 档跟归因表一致
# 11-15 晚用户："delta净额我之前说了拆成2倍cap和涨跌停"：五档表里每日对冲的 delta 净额也拆成两项（report/sb30b_figs.py tab_delta_cap，逐份核对过）
_DCq = rd("delta_cap.csv", dtype={"code": str, "window": str})
_ckey = lambda a_: a_.code.astype(str).str.zfill(6) + "|" + a_.window.astype(str)
_cq = _CT[_cm].assign(b=pd.qcut(_rat, 5, labels=False), key=lambda d_: _ckey(d_)).merge(_DCq.assign(key=_ckey(_DCq))[["key", "cap_part", "lim_part"]], on="key", how="left")
assert len(_cq) == int(_cm.sum()) and _cq.cap_part.notna().all()
_QC = pd.concat([_cq.groupby("b")[["cap_part", "lim_part"]].mean(), _cq[["cap_part", "lim_part"]].mean().to_frame(-1).T]).rename(columns=dict(cap_part="cap", lim_part="lim"))
assert all(abs(_QC.loc[int(x.b)].cap + _QC.loc[int(x.b)].lim - x.delta_net) < 0.05 for _, x in RVD.iterrows())     # 两项加起来 = 五档表的 delta 净额
_above = float(np.mean(_CT.rv.values[_cm] > _CT.sigma0.values[_cm]))
rvt = []
for _, x in RVD.sort_values("b", key=lambda s_: s_.replace(-1, 99)).iterrows():
    k = int(x.b)
    lab = "全部" if k < 0 else f"{x.lo:.2f}–{x.hi:.2f}"
    rvt.append([lab, f0(x.n), f0(_VB.loc[k].s0, 1) + "%", f0(_VB.loc[k].rv, 1) + "%", sg(x.gamma), sg(x.theta), sg(x.vega), sg(x.event), sg(x.resid), sg(_QC.loc[k].cap), sg(_QC.loc[k].lim),
                sg(-(x.fee + x.impact)), sg(x.total), pct(x.ko), pct(x.ki), f0(x.life)])
rt = []                                                                  # 11-15 晚用户："从14页开始就不要讲其他规则了，重点讲一下这两个规则"：归因表只留每日对冲和两条推荐
for rname in (DAILY, A, B):
    x = RA.loc[rname]
    rt.append([{DAILY: "每日对冲", A: "盘中推荐", B: "收盘推荐"}[rname], sg(x.delta_net, 1), sg(-x.fee, 1), sg(-x.impact, 1), sg(x.total, 1)] +
              (["0", "0", "0", "0"] if rname == DAILY else [sg(x.gain, 1), sg(x.exposure, 1), sg(x.fee_saved, 1), sg(x.impact_saved, 1)]))
    if rname != DAILY:
        assert abs(x.exposure + x.fee_saved + x.impact_saved - x.gain) < 1e-4          # float32 存的
ra_, rb_ = RA.loc[A], RA.loc[B]
expI = RA[(RA["cat"] == "公式带") & (RA.ver == "每 30 分钟")]
expC = RA[(RA["cat"] == "公式带") & (RA.ver == "收盘")]
# 11-15 晚用户："报价vol/定价vol分桶的表去掉"：按"实现 vol ÷ 报价 vol"分五档的表删了，共同部分改成一句；2 倍上限 / 涨跌停的拆分留在要点里和第 out1 页
sections.append(f"""
⟪attr⟫<h2>六、两条推荐规则的盈亏归因（greeks 分解）</h2>
<p><b>跟每日对冲一样的部分</b>：每日对冲每份 {sg(qall.total)}bp = gamma {sg(qall.gamma)} + theta（含资金）{sg(qall.theta)} + vega {sg(qall.vega)} + 跳变 {sg(qall.event)} + 残差 {sg(qall.resid)} + delta 净额 {sg(qall.delta_net)} − 手续费和冲击 {f0(qall.fee + qall.impact)}（711 只 1 月起息 {int(_VB.loc[-1].n)} 份的平均）。gamma、theta、vega、跳变、残差这几项（合计 {sg(COMMON, 1)}），两条推荐跟每日对冲完全一样；推荐规则只改变 delta 净额、手续费、冲击三项（拆法见第 ⟦method⟧ 页）。</p>
<ul>
<li><b>卖方大部分时候 long gamma、long vega，实际波动比模型的局部波动大就赚</b>：实现 vol 高于报价的合约每日对冲平均每份 {sg(_HIP)}，不高于的 {sg(_LOP)}（按结局见第 ⟦out1⟧ 页）。</li>
<li>每日对冲的 delta 净额 {sg(qall.delta_net, 1)}，其中 2 倍上限 {sg(_QC.loc[-1].cap, 1)}、涨跌停 {sg(_QC.loc[-1].lim, 1)}（持仓停住那部分）；连同成本一起算，涨跌停价不能成交这条规则让每日对冲每份少赚 {f0(-lc(DAILY), 1)}bp。</li>
</ul>
<h3>两条推荐改变的三项</h3>
{table(["", "delta 净额", "手续费", "冲击", "合计", "多赚", "偏离盈亏", "省手续费", "省冲击"], rt, cls="wide small", hl=hlrule, text_cols=1, widths=[90] + [70] * 8)}
<p class="note">bp / 份。前四列是自己的绝对值（成本记为负数）；后四列相对每日对冲，多赚 = 偏离盈亏 + 省手续费 + 省冲击。</p>
<table class="wide"><tr>
<td class="lay" style="width: 430px">{img("rule_decomp_ab.png", 425)}</td>
<td class="lay" style="padding-left: 10px">
<ul>
<li><b>盘中推荐</b>：{sg(ra_.gain, 1)} 里 {ra_.exposure / ra_.gain:.0%} 是偏离盈亏，几乎都来自开盘那一笔调仓（第 ⟦gain⟧ 页）；手续费几乎没省（它在盘中照样成交）。</li>
<li><b>收盘推荐</b>：{sg(rb_.gain, 1)} 里偏离盈亏 {sg(rb_.exposure, 1)}、省下的成本 {sg(rb_.fee_saved + rb_.impact_saved, 1)}，各占一半左右：少调仓省了钱，带里落后 δ 的持仓也赚了一点。</li>
</ul>
</td></tr></table>
""")

# ───────────────────────── 第 195 步：两条推荐的偏离盈亏从哪来（11-15 用户："加一页"） ─────────────────────────
G195 = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_gain195"
_X5 = pd.read_csv(G195 / "extra.csv")
_E5 = pd.read_csv(G195 / "contracts.csv", dtype={"window": str})
_S5 = pd.read_csv(G195 / "summary.csv")
WK = pd.read_csv(G195 / "why_ki.csv").set_index("group")              # 11-16 用户"查一下"：开盘那一笔按昨天收盘的状态分组（final_gain195 why_ki）
LGALL = float((WK.loc["没敲入·long gamma"].days + WK.loc["已敲入·long gamma"].days) / WK.loc["全部"].days)      # 对冲方 long gamma 的合约日占比
_X5w = lambda rr, part, st: _X5[(_X5.rule == rr) & (_X5.what == "按成交时点") & (_X5.part == part) & (_X5.state == st)][YEARS].iloc[0].astype(float)      # 6 批
_sgneg = int((_X5w("A", "开盘那一笔", "对冲方 short gamma") < 0).sum())
assert _X5w("A", "开盘那一笔", "对冲方 short gamma").idxmax() == "2024"          # "合计为正来自 2024 年那批"
_Bc = _X5w("B", "带过来的差（昨天收盘持仓的差）", "全部")
_B24sh = float(_Bc["2024"] / _Bc.sum())
assert _Bc["2025"] < 0
_devA = sum(float(_X5[(_X5.rule == "A") & (_X5.what == "按成交时点") & (_X5.part == pn_) & (_X5.state == "全部")].per_contract.iloc[0]) for pn_ in ("带过来的差（昨天收盘持仓的差）", "开盘那一笔", "10:00–14:30 各笔"))
LGNOKI = float(WK.loc["没敲入·long gamma"].days / WK.loc["没敲入"].days)                                      # 没敲入的合约日里 long gamma 的占比
assert abs(WK.loc["没敲入"].days + WK.loc["已敲入"].days - WK.loc["全部"].days) < 1 and abs(WK.loc["已敲入·long gamma"].days + WK.loc["已敲入·short gamma"].days - WK.loc["已敲入"].days) < 1
assert abs(WK.loc["全部"].pnl_per_contract - float(pd.read_csv(G195 / "extra.csv").query("rule == 'A' and what == '按成交时点' and part == '开盘那一笔' and state == '全部'").per_contract.iloc[0])) < 0.01
_x5 = lambda rr, what, part, st="全部", col="per_contract": float(_X5[(_X5.rule == rr) & (_X5.what == what) & (_X5.part == part) & (_X5.state == st)].iloc[0][col])
_s5 = lambda rr, dim, key: float(_S5[(_S5.rule == rr) & (_S5.dim == dim) & (_S5.key == key)].per_contract.iloc[0])
_PARTS = ["带过来的差（昨天收盘持仓的差）", "开盘那一笔", "10:00–14:30 各笔"]
_PL = {"带过来的差（昨天收盘持仓的差）": "昨天收盘就有的持仓差", "开盘那一笔": "开盘那一笔调仓", "10:00–14:30 各笔": "10:00–14:30 各笔调仓"}
_ST = ["全部", "对冲方 long gamma", "对冲方 short gamma"]
_fin = {rr: _s5(rr, "资金成本差", "—") for rr in ("A", "B")}
assert max(abs(v) for v in _fin.values()) < 0.3                             # 第 4 页写的"两条推荐都不到 0.3bp"
_t5 = []
for pn in _PARTS:
    _t5.append([_PL[pn]] + [sg(_x5(rr, "按成交时点", pn, st_), 1) for rr in ("A", "B") for st_ in _ST])
# 11-15 晚用户："资金成本差……并进去吧"：资金成本差不单列，并进"偏离盈亏合计"，表下注明
_tot5 = {(rr, st_): sum(_x5(rr, "按成交时点", pn, st_) for pn in _PARTS) + (_fin[rr] if st_ == "全部" else 0.0) for rr in ("A", "B") for st_ in _ST}
_t5.append(["偏离盈亏合计"] + [sg(_tot5[(rr, st_)], 1) for rr in ("A", "B") for st_ in _ST])
for rr, r_ in (("A", A), ("B", B)):
    assert abs(_tot5[(rr, "全部")] - RA.loc[r_].exposure) < 0.05, (rr, _tot5[(rr, "全部")], RA.loc[r_].exposure)      # 跟归因页的偏离盈亏一致
_L5 = [["收盘封在涨跌停", "只在盘中检查点碰到涨跌停", "其余日子"]]
_LDL = pd.read_csv(ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_gain195" / "limit_days_live.csv").set_index("part").contract_days      # 11-15 晚：只数合约活着的日子（final_gain195 days；原来按 mask 数，敲出后也算进去了）
assert int(_LDL.sum()) == int(CT[_m].end_day.sum())
_t5b = [[pn, f0(_LDL[pn]), sg(_x5("A", "涨跌停日", pn), 1), sg(_x5("B", "涨跌停日", pn), 1)] for pn in _L5[0]]
_byA = _E5[_E5.rule == "A"].groupby("window").expo.mean().reindex(YEARS)
_byB = _E5[_E5.rule == "B"].groupby("window").expo.mean().reindex(YEARS)
_shA = float(_byA.loc["2024"] / _byA.sum()); _shB = float(_byB.loc["2024"] / _byB.sum())
_ex24A = float(_byA.drop("2024").mean())
_negA = [YL[y] for y in YEARS if _byA.loc[y] < 0]
_fixA, _fixB = _x5("A", "固定偏向 × 全程涨跌", "每份合约平均持仓差 × (S_结束 − S_0)"), _x5("B", "固定偏向 × 全程涨跌", "每份合约平均持仓差 × (S_结束 − S_0)")
sections.append(f"""
⟪gain⟫<h2>五、两条推荐比每日对冲多赚的钱从哪来</h2>
<div class="box">
<p><b>怎么算</b>：期权那一侧两边完全一样，差别只在股票怎么买卖，所以 <b>多赚 = 偏离盈亏 + 省下的手续费 + 省下的冲击</b>。</p>
<p><b>偏离盈亏</b> = Σ（推荐规则的持仓 − 每日对冲的持仓）× 之后的股价变动。持仓差在股价变动之前就定了，股价变动要是跟之前的涨跌、跳空都无关（不可预测），平均是 0。按持仓差在什么时候产生拆成三块：① <b>前一天收盘留下的持仓差</b> × 当天全天的涨跌；② <b>开盘那一笔调仓</b> × 开盘到收盘的涨跌；③ <b>10:00–14:30 各笔调仓</b> × 调仓那一刻到收盘的涨跌（下文简称前一天持仓差、开盘那一笔、盘中各笔）。收盘推荐只在收盘调，只有 ①。</p>
</div>
{img("gain_parts.png", 400)}
<p class="note">711 只 1 月起息，bp / 份；颜色表示拆的几块（跟第 ⟦band⟧–⟦bandpath⟧ 页的颜色意思不同）；各块四舍五入，加起来可能差 0.1。另有资金成本差（盘中推荐 {sg(_fin["A"], 1)}、收盘推荐 {sg(_fin["B"], 1)}）没画。</p>
<ul>
<li><b>盘中推荐 {sg(ra_.gain, 1)}：大部分（{sg(_x5("A", "按成交时点", "开盘那一笔"), 1)}）来自橙色那段"开盘那一笔"</b>（约一半来自 2024 年那批）。对冲方 long gamma 时，隔夜高开以后按新的 δ 该少拿股票：每日对冲收盘才卖，盘中推荐开盘就卖到带边，当天冲高回落就多赚（低开回升同理）；short gamma 时方向反过来。这一笔 long gamma 时 {sg(_x5("A", "按成交时点", "开盘那一笔", "对冲方 long gamma"), 1)}、short gamma 时 {sg(_x5("A", "按成交时点", "开盘那一笔", "对冲方 short gamma"), 1)}（short gamma 那部分 6 批里 {_sgneg} 批为负，跟回吐的说法一致；合计为正来自 2024 年那批）。紫色的盘中各笔 {sg(_x5("A", "按成交时点", "10:00–14:30 各笔"), 1)}。<b>成交假设偏乐观</b>：用开盘价算 δ 又按开盘价成交（实际要么在集合竞价里先报单，要么开盘后价格已变）；冲击按全天日均成交额算，开盘那一刻会算少。</li>
<li><b>开盘那一笔最赚钱的是"已敲入、股价又回到期初价 90% 以上"的日子</b>（按前一天收盘时的状态分，开盘前就知道）：这类日子只占 {WK.loc['已敲入·S/S0 ≥ 0.9'].day_share:.0%}，却贡献了这一笔里的 {sg(WK.loc['已敲入·S/S0 ≥ 0.9'].pnl_per_contract, 1)}；没敲入的日子（{WK.loc['没敲入'].day_share:.0%}）合计 {sg(WK.loc['没敲入'].pnl_per_contract, 1)}，已敲入、S/S0 &lt; 0.9 的日子（{WK.loc['已敲入·S/S0 < 0.9'].day_share:.0%}）合计 {sg(WK.loc['已敲入·S/S0 < 0.9'].pnl_per_contract, 1)}。这些股票跌过 25% 又涨回来，隔夜跳空大（|跳空| 平均 {f0(WK.loc['已敲入·S/S0 ≥ 0.9'].gap_abs_pct, 2)}%，没敲入时 {f0(WK.loc['没敲入'].gap_abs_pct, 2)}%），当天回落的幅度也大（开盘到收盘对跳空的斜率 {f0(WK.loc['已敲入·S/S0 ≥ 0.9'].reversal_slope, 2)}，没敲入时 {f0(WK.loc['没敲入'].reversal_slope, 2)}），每笔调仓也大。敲入多的批次这一笔大多也赚得多（下一页），但那只是 6 批的对照。</li>
<li><b>收盘推荐 {sg(rb_.gain, 1)}：深色那段"前一天持仓差"（{sg(_x5("B", "按成交时点", "带过来的差（昨天收盘持仓的差）"), 1)}），加上省下的成本（{sg(rb_.fee_saved + rb_.impact_saved, 1)}）</b>。它只在收盘调、带里不动，持仓总是落后 δ 一步：long gamma 时（{LGALL:.0%} 的合约日）涨了还没卖完、多拿股票，跌了少拿，第二天接着同向走就赚。这一块 long gamma 时 {sg(_x5("B", "按成交时点", "带过来的差（昨天收盘持仓的差）", "对冲方 long gamma"), 1)}、short gamma 时 {sg(_x5("B", "按成交时点", "带过来的差（昨天收盘持仓的差）", "对冲方 short gamma"), 1)}，方向跟"涨跌延续"相符；但 6 批合计里约 {_B24sh:.0%} 来自 2024 年那批（主要是 1 月连续下跌），2025 年为负，不足以说明有稳定的规律（盘中推荐吃的是跳空当天的回走，这里是隔天的延续，两者不矛盾）。</li>
<li><b>盘中推荐在收盘封涨跌停的日子会亏</b>（跳空以后没回吐的一类）：这些日子（{f0(_LDL["收盘封在涨跌停"])} 个合约日）加起来每份 {sg(_x5("A", "涨跌停日", "收盘封在涨跌停"), 1)}bp；收盘推荐在这些日子 {sg(_x5("B", "涨跌停日", "收盘封在涨跌停"), 1)}。这是按收盘是否封板事后分的组，只说明亏损集中在哪。</li>
<li><b>固定多拿或少拿股票赚的钱很少</b>：每份合约存续期内的平均持仓差 × 起息到结束的涨跌，按份平均盘中推荐 {sg(_fixA, 1)}bp、收盘推荐 {sg(_fixB, 1)}bp（711 只 1 月起息）。</li>
<li><b>风险</b>：两条推荐的偏离盈亏（{sg(_devA, 1)}、{sg(_x5("B", "按成交时点", "带过来的差（昨天收盘持仓的差）"), 1)}）都来自股价的短期规律（跳空当天回吐、隔天涨跌延续），不一定一直在。</li>
</ul>
""")

# ───────────────────────── 第 9 页：按结局（一） ─────────────────────────
# 11-15 用户："报价vol和rv是在结局拆开那里加"：每类结局的平均报价 vol（起息日的 σ，票息按它定）和实现 vol（存续期内日收益的年化标准差）
_om = _CT[_CT.grp == MAIN]
_OV = pd.concat([_om.groupby("outcome").agg(n=("sigma0", "size"), s0=("sigma0", "mean"), rv=("rv", "mean"), above=("rv", "size")),
                 pd.DataFrame(dict(n=[len(_om)], s0=[_om.sigma0.mean()], rv=[_om.rv.mean()], above=[0]), index=["全部"])])
_OV["above"] = pd.concat([(_om.rv > _om.sigma0).groupby(_om.outcome).mean(), pd.Series({"全部": float((_om.rv > _om.sigma0).mean())})])
_OV[["s0", "rv"]] *= 100
# 11-15 用户："基准为什么还有净delta？"→"拆成这两项吧"：每日对冲的 delta 净额 = 2 倍上限那部分（report/sb30b_figs.py tab_delta_cap）+ 其余（涨跌停、停牌等）
_DC = rd("delta_cap.csv", dtype={"code": str, "window": str})
_kk = lambda a_: a_.code.astype(str).str.zfill(6) + "|" + a_.window.astype(str)
_om2 = _om.assign(key=_kk(_om)).merge(_DC.assign(key=_kk(_DC))[["key", "cap_part", "cap_days", "lim_part"]], on="key", how="left")   # 11-15 晚：涨跌停那部分也直接算（tab_delta_cap 里逐份核对过 上限 + 涨跌停 = delta 净额）
assert _om2.cap_part.notna().all() and len(_om2) == len(_om)
_OV["cap"] = pd.concat([_om2.groupby("outcome").cap_part.mean(), pd.Series({"全部": _om2.cap_part.mean()})])
_OV["cap_days"] = pd.concat([_om2.groupby("outcome").cap_days.mean(), pd.Series({"全部": _om2.cap_days.mean()})])
_OV["lim"] = pd.concat([_om2.groupby("outcome").lim_part.mean(), pd.Series({"全部": _om2.lim_part.mean()})])
assert all(int(_OV.loc[c_].n) == int(leg(c_, "n")) for c_ in CATS + ["全部"] if pd.notna(leg(c_, "n")))      # 份数跟结局表一致
assert all(abs(_OV.loc[c_].cap + _OV.loc[c_].lim - leg(c_, "delta_net")) < 0.05 for c_ in CATS + ["全部"] if pd.notna(leg(c_, "n")))   # 两项加起来 = 结局表的 delta 净额
ot = []
for c in CATS + ["全部"]:
    if pd.isna(leg(c, "n")):
        continue
    ot.append([c, f"{f0(leg(c, 'n'))}（{pct(leg(c, 'share'))}）", f0(leg(c, "life")), f0(leg(c, "x_end"), 2), f0(_OV.loc[c].s0, 1) + "%", f0(_OV.loc[c].rv, 1) + "%",
               sg(leg(c, "gamma")), sg(leg(c, "theta")), sg(leg(c, "vega")), sg(leg(c, "event")), sg(leg(c, "resid")), sg(_OV.loc[c].cap), sg(_OV.loc[c].lim),
               sg(-(leg(c, "fee") + leg(c, "impact"))), sg(leg(c, "total")), sg(leg(c, "cvar5")) if pd.notna(leg(c, "cvar5")) else "—"])
pn = {c: leg(c, "total") for c in CATS if pd.notna(leg(c, "n"))}
neg_cats = [c for c in pn if pn[c] < 0]
sections.append(f"""
⟪out1⟫<h2>七、按结局：哪类合约赚、哪类合约亏</h2>
{img("outcome.png", 690)}
{table(["结局", "份数（占比）", "存续", "结束 S/S0", "报价 vol", "实现 vol", "gamma", "theta", "vega", "跳变", "残差", "delta 净额：2 倍上限", "delta 净额：涨跌停", "成本", "合计", "最差 5%"], ot,
       cls="wide small", hl=lambda i, r: "tot" if r[0] == "全部" else "", widths=[76, 54, 28, 34, 34, 34, 38, 40, 34, 32, 34, 46, 46, 30, 34, 34])}
<p class="note">711 只 1 月起息，{NY} 批共 {f0(leg('全部', 'n'))} 份；每份合约从起息到平仓一共多少 bp。gamma 到 delta 净额加上成本（负数）= 合计；delta 净额的两项逐份相加等于 delta 净额；各列的定义见第 ⟦method⟧、⟦setup⟧ 页。"最差 5%"= 这一类最差 5% 份的平均（少于 20 份不报）。报价 vol、实现 vol 是这一类的平均。</p>
<ul>
<li><b>左图</b>：{pct(leg(L1, 'share'))} 的合约第 1 个月就敲出；敲入后敲出、到期已敲入各占 {pct(leg(LKK, 'share'))}、{pct(leg(LKI, 'share'))}。</li>
<li><b>中图（每日对冲本身）</b>：亏得最多的是股价横着走到期的合约（没敲入也没敲出，每份 {sg(pn.get(LM0, np.nan))}），实现 vol 只有 {f0(_OV.loc[LM0].rv, 1)}%；赚得多的是敲入后敲出（每份 {sg(pn.get(LKK, np.nan))}），实现 vol {f0(_OV.loc[LKK].rv, 1)}%。卖方大部分时候 long gamma、long vega，实际波动大就多赚。</li>
<li><b>右图（两条推荐多赚）</b>：敲入后敲出、到期已敲入的合约上多赚最多（{sg(_oc(A, LKK), 1)} / {sg(_oc(B, LKK), 1)}、{sg(_oc(A, LKI), 1)} / {sg(_oc(B, LKI), 1)}）；盘中推荐在横着走到期的合约上少赚 {f0(-_oc(A, LM0), 1)}，在第 7–12 个月才敲出的合约上少赚 {f0(-_oc(A, CATS[3]), 1)}。</li>
</ul>
<p class="note">AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成。</p>
""")

# ───────────────────────── 第 10 页：按结局（二） ─────────────────────────
gt = []
for c in CATS + ["全部"]:
    if pd.isna(leg(c, "n")):
        continue
    gt.append([c, sg(leg(c, "gain_A"), 1), pct(leg(c, "better_A")), sg(leg(c, "exposure_A"), 1), sg(leg(c, "fee_saved_A") + leg(c, "impact_saved_A"), 1), pct(leg(c, "share_gain_A")),
               sg(leg(c, "gain_B"), 1), pct(leg(c, "better_B")), sg(leg(c, "exposure_B"), 1), sg(leg(c, "fee_saved_B") + leg(c, "impact_saved_B"), 1), pct(leg(c, "share_gain_B")),
               (f0(leg(c, "q_end")) + "%") if pd.notna(leg(c, "q_end")) else "—", (f0(leg(c, "unwind")) + "%") if pd.notna(leg(c, "unwind")) else "—"])
xs = []
for g in G4:
    for tag in ("A", "B"):
        h = LT[LT.group == g].set_index("cat")
        xs.append([GL[g], {"A": "盘中推荐", "B": "收盘推荐"}[tag]] + [sg(h.loc[c][f"gain_{tag}"]) if c in h.index else "—" for c in CATS + ["全部"]])
negs = [(r_[0], r_[1], CS[j]) for r_ in xs for j, v in enumerate(r_[2:-1]) if v.startswith("−")]
ncell = {t_: sum(1 for r_ in xs if r_[1] == t_ for v in r_[2:-1] if v != "—") for t_ in ("盘中推荐", "收盘推荐")}
nneg = {t_: sum(1 for n_ in negs if n_[1] == t_) for t_ in ("盘中推荐", "收盘推荐")}
shr = LBY.reindex(YEARS)
ki_hi = [YL[y] for y in YEARS if shr.loc[y, LKI] >= 0.3]
ko1_hi = [YL[y] for y in YEARS if shr.loc[y, L1] >= 0.5]
yt = [[YL[y]] + [pct(shr.loc[y, c]) for c in CATS] for y in YEARS]
sections.append(f"""
⟪out2⟫<h2>七、按结局拆开（二）：两条推荐规则相对每日对冲</h2>
{table(["结局", "盘中多赚", "盘中更好", "盘中偏离盈亏", "盘中省成本", "占盘中多赚", "收盘多赚", "收盘更好", "收盘偏离盈亏", "收盘省成本", "占收盘多赚", "前一天持股", "平仓成交"], gt,
       cls="wide small", hl=lambda i, r: "tot" if r[0] == "全部" else "", widths=[88] + [46] * 12)}
<p class="note">711 只 1 月起息；bp / 份。盘中 = 盘中推荐，收盘 = 收盘推荐。"更好"= 比每日对冲多赚的份数占比；"占多赚"= 这一类多赚之和 ÷ 全部多赚之和。最后两列是每日对冲结束前一天的持股、平仓那笔的成交额（占名义本金），看平仓那一笔有多大。</p>
<h3>两条推荐规则 − 每日对冲，按结局：四组样本（默认成本口径，bp / 份）</h3>
{table(["样本", "规则", *CS, "全部"], xs, cls="wide small", text_cols=2, widths=[100, 44] + [56] * 9)}
<p class="note">盘中推荐的 {ncell["盘中推荐"]} 格里 {nneg["盘中推荐"]} 格为负，收盘推荐的 {ncell["收盘推荐"]} 格里 {nneg["收盘推荐"]} 格为负{("（" + "、".join(sorted(set(f"{a_}的“{c_}”" for a_, b_, c_ in negs if b_ == "收盘推荐"))) + "）") if nneg["收盘推荐"] else ""}。份数少的格数字跳得大（"到期未敲入"四组依次 {"、".join(str(int(LT[(LT.cat == LM0) & (LT.group == g)].n.iloc[0])) for g in G4)} 份）。这张表是每组全部合约合在一起的平均，第 1、⟦batch⟧ 页是 711 只 1 月起息逐批的平均。</p>
<h3>各批合约的结局占比（711 只 1 月起息）</h3>
{table(["起息", *CS], yt, cls="wide small", widths=[50] + [76] * 8)}
<p class="note">同一批合约同一天起息，结局跟着那一年的行情走{("：" + "、".join(f"{y_} 年那批敲入后到期的占 {pct(shr.loc[[k_ for k_ in YEARS if YL[k_] == y_][0], LKI])}" for y_ in ki_hi)) if ki_hi else ""}{("；" + "、".join(f"{y_} 年那批第 1 个月就敲出的占 {pct(shr.loc[[k_ for k_ in YEARS if YL[k_] == y_][0], L1])}" for y_ in ko1_hi)) if ko1_hi else ""}。</p>
<p class="note">AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成。</p>
""")


# ───────────────────────── 11-16：2024、2025 两批各一页 ─────────────────────────
# 用户："最后那几页……本质上应该就跟个侦探一样……2024 年……你得具体拨开看原因到底是什么……你最好有一些那种图表啊什么的支撑吧。
# 然后 2025 年可能你说基本都是短期敲出……是不是一页讲 2024，一页讲 2025"。只描述，不改任何结果。
# 数据：src/final_year_story.py（run → year_story_{2024,2025}.csv；events → year_story_events.csv）；图：sb30b_figs.py year。
YS = {w_: pd.read_csv(G195 / f"year_story_{w_}.csv", parse_dates=["date"]).set_index("date") for w_ in ("2024", "2025")}
YE = pd.read_csv(G195 / "year_story_events.csv", dtype={"win": str}, parse_dates=["date"]).set_index("date")
for w_ in ("2024", "2025"):
    assert abs(YS[w_].cumA.iloc[-1] - _wg(A, w_)) < 0.05 and abs(YS[w_].cumB.iloc[-1] - _wg(B, w_)) < 0.05      # 逐日加总 = 按批次那页的数
    assert abs(YS[w_].ki_cum.iloc[-1] - _ki[_wm(w_)].mean()) < 0.005                                              # 累计敲入 = contracts.csv
    assert int(YS[w_].alive.iloc[0]) <= int(_wm(w_).sum())
for d_ in YE.index:
    assert abs(YE.loc[d_].gA - YS[YE.loc[d_].win].loc[d_].gA) < 1e-6
_yg = lambda w_, col, a_, b_: float(YS[w_][col][(YS[w_].index >= a_) & (YS[w_].index <= b_)].sum())        # 一段日子的每份多赚
_ye = lambda d_, col: float(YE.loc[pd.Timestamp(d_)][col])
_ys = lambda w_, col, d_: float(YS[w_][col][YS[w_].index <= d_].iloc[-1])                                    # 到某天收盘为止的值
_evs = lambda d_: (f"{'高开' if _ye(d_, 'gap') > 0 else '低开'} {abs(_ye(d_, 'gap')):.1f}%，" if abs(_ye(d_, 'gap')) >= 1 else "") + \
    f"开盘到收盘{'涨' if _ye(d_, 'o2c') > 0 else '跌'} {abs(_ye(d_, 'o2c')):.1f}%"
_mid24 = YS["2024"].x50[(YS["2024"].index >= "2024-03-01") & (YS["2024"].index <= "2024-09-23")]
_n25 = int(_wm("2025").sum())
_k1 = lambda r_: _cd(r_, _m & _k1all)                                                                         # 第 1 个月就敲出的合约，6 批平均
assert abs(_yg("2024", "gA", "2024-01-01", "2024-02-29") - (_yg("2024", "gA", "2024-01-01", "2024-01-31") + _yg("2024", "gA", "2024-02-01", "2024-02-29"))) < 1e-9
# 三块（前一天收盘留下的持仓差、开盘那一笔、10:00–14:30 各笔）按日期：final_gain195 byday → year_parts.csv（不含省下的成本）
YP = pd.read_csv(G195 / "year_parts.csv", dtype={"win": str}, parse_dates=["date"])
_PK = {"carried": "带过来的差（昨天收盘持仓的差）", "open": "开盘那一笔", "intra": "10:00–14:30 各笔"}
for rr in ("A", "B"):
    for w_ in ("2024", "2025"):
        for k_, pn in _PK.items():
            assert abs(YP[(YP.rule == rr) & (YP.win == w_)][k_].sum() - float(_X5[(_X5.rule == rr) & (_X5.what == "按成交时点") & (_X5.part == pn) & (_X5.state == "全部")][w_].iloc[0])) < 0.01
_yp = lambda rr, w_, k_, a_="2000-01-01", b_="2100-01-01": float(YP[(YP.rule == rr) & (YP.win == w_) & (YP.date >= a_) & (YP.date <= b_)][k_].sum())
_yd = lambda rr, w_, k_, d_: _yp(rr, w_, k_, d_, d_)
for d_ in ("2024-10-08", "2025-04-07"):
    w_ = d_[:4]
    assert abs(_yd("A", w_, "total", d_) - _ye(d_, "gA")) < 2.0                  # 当天三块之和 ≈ 当天多赚（差的是省下的成本）
_sv = lambda rr, w_: float({"A": _svA, "B": _svB}[rr][_wm(w_)].mean())                # 一批的省下的手续费 + 冲击
_rest = lambda rr, r_, w_: _wg(r_, w_) - sum(_yp(rr, w_, k_) for k_ in ("carried", "open", "intra"))          # 省下的成本、资金成本差
_eq = lambda rr, r_, w_: (f"{sg(_wg(r_, w_), 1)} = 前一天持仓差 {sg(_yp(rr, w_, 'carried'), 1)}" +
                          (f" + 开盘那一笔 {sg(_yp(rr, w_, 'open'), 1)} + 盘中各笔 {sg(_yp(rr, w_, 'intra'), 1)}" if rr == "A" else "") +
                          f" + 省下的成本等 {sg(_rest(rr, r_, w_), 1)}").replace("+ -", "− ").replace("+ −", "− ")
for w_ in ("2024", "2025"):
    assert abs(_rest("B", B, w_) - _sv("B", w_)) < 0.5 and abs(_rest("A", A, w_) - _sv("A", w_)) < 0.5      # 其余 ≈ 省下的手续费 + 冲击（差的是资金成本差）
_d24 = "2024-10-08"
_r1 = lambda v: round(float(v), 1)                                            # 11-16：几个数相加时按显示的一位小数加，读者自己加得对
sections.append(f"""
⟪y2024⟫<h2>七、2024 年那批（2024-01-02 起息）为什么多赚得最多</h2>
{img("year_2024.png", 600)}
<p class="note">711 只，每只一份。上图：当天还活着的合约 S/S0 的中位数和四分位，累计敲入过、已敲出的份数占比（右轴）。下图：两条推荐每份的累计多赚（粗线；图截在还活着的合约不到 10 份那天，最后约等于上一页的数），细线是盘中推荐按第 ⟦gain⟧ 页拆的三块。标注的涨跌是当天还活着的合约的平均。本页和下页的 bp / 份都按这一批全部 711 份平均（已结束的合约当天记 0）。</p>
<ul>
<li><b>行情</b>：1–2 月连续大跌，2 月底 {_ys("2024", "ki_cum", "2024-02-29"):.0%} 的合约已经敲入（最终 {_ki[_wm("2024")].mean():.0%}）；3–9 月 S/S0 中位数在 {_mid24.min():.2f}–{_mid24.max():.2f} 之间；9 月底大涨，之后陆续敲出。</li>
<li><b>盘中推荐 {_eq("A", A, "2024")}</b>。</li>
<li><b>开盘那一笔：一半来自 10-08 一天</b>。国庆后第一天，{_evs(_d24)}。还活着的 {_ye(_d24, "alive"):.0f} 份里 {_ye(_d24, "ki"):.0%} 已敲入；前一天（09-30）收盘 S/S0 中位数 {_ys("2024", "x50", "2024-09-30"):.2f}，高开以后到了期初价附近，接近第 ⟦gain⟧ 页说的最赚钱的状态。盘中推荐开盘就按新的 δ 卖到带边，每日对冲收盘才卖，回落那部分就是多赚。当天多赚 {sg(_ye(_d24, "gA"), 1)} = 开盘那一笔 {sg(_yd("A", "2024", "open", _d24), 1)} + 盘中各笔 {sg(_yd("A", "2024", "intra", _d24), 1)}（这两笔吃回落）+ 前一天持仓差 {sg(_yd("A", "2024", "carried", _d24), 1)}（09-30 收盘多留的股票赶上高开）+ 成本等 {sg(_ye(_d24, "gA") - _yd("A", "2024", "total", _d24), 1)}。前后两天跳空以后接着走就亏：09-30（{_evs("2024-09-30")}）当天 {sg(_ye("2024-09-30", "gA"), 1)}，10-09（{_evs("2024-10-09")}）当天 {sg(_ye("2024-10-09", "gA"), 1)}；三天合起来 {sg(_r1(_ye(_d24, "gA")) + _r1(_ye("2024-09-30", "gA")) + _r1(_ye("2024-10-09", "gA")), 1)}（这一批每份）。去掉 10-08 一天，全年只剩 {sg(_wg(A, "2024") - _ye(_d24, "gA"), 1)}。</li>
<li><b>盘中各笔、前一天持仓差：都来自 1 月的连续下跌</b>。盘中各笔 1 月 {sg(_yp("A", "2024", "intra", "2024-01-01", "2024-01-31"), 1)}，几乎全是 01-22 一天（盘中各笔 {sg(_yd("A", "2024", "intra", "2024-01-22"), 1)}、当天合计 {sg(_ye("2024-01-22", "gA"), 1)}，{_evs("2024-01-22")}；1 月其余日子合计 {sg(_r1(_yp("A", "2024", "intra", "2024-01-01", "2024-01-31")) - _r1(_yd("A", "2024", "intra", "2024-01-22")), 1)}）：盘中跌了就买、收盘前又跌。前一天跌了少买的那部分，第二天接着跌就省了钱：前一天持仓差 1 月 {sg(_yp("A", "2024", "carried", "2024-01-01", "2024-01-31"), 1)}。</li>
<li><b>收盘推荐 {_eq("B", B, "2024")}</b>：多赚主要在 1 月（{sg(_yg("2024", "gB", "2024-01-01", "2024-01-31"), 1)}），道理同上（没敲入的合约日 {LGNOKI:.0%} 是 long gamma，跌了要买；它带里不动，持股比 δ 少）。它不在开盘调，10-08 只有 {sg(_ye(_d24, "gB"), 1)}。</li>
<li><b>结论</b>：盘中推荐 10-08 一天 {sg(_ye(_d24, "gA"), 1)}、前后两天又亏回 {f0(-(_r1(_ye("2024-09-30", "gA")) + _r1(_ye("2024-10-09", "gA"))), 1)}；收盘推荐主要来自 1 月的连续下跌。6 批里只有这一批碰上这样的行情。</li>
</ul>
""")
_d25 = "2025-04-07"
_ko1d = YS["2025"].index[YS["2025"].ko_cum > 0.5][0]                            # 第一个敲出观察日（ko_cum 一下跳到七成多）
assert YS["2025"].x50[(YS["2025"].index <= "2025-01-14")].min() < 0.97 and YS["2025"].x50[(YS["2025"].index >= "2025-01-17") & (YS["2025"].index < _ko1d)].min() >= 0.99      # "头两周先小跌，1 月中旬回到期初价附近"
sections.append(f"""
⟪y2025⟫<h2>八、2025 年那批（2025-01-02 起息）为什么两条推荐都亏</h2>
{img("year_2025.png", 450)}
<p class="note">图的画法同上一页（截到 2025-12-31）。</p>
<ul>
<li><b>行情</b>：起息后头两周先小跌，1 月中旬回到期初价附近；{Y25["ko1"]:.0%} 的合约在第一个敲出观察日（{_ko1d:%m-%d}，春节休市推后）就敲出，到年底 {_ys("2025", "ko_cum", "2025-12-31"):.0%}；敲入过的只有 {_ki[_wm("2025")].mean():.0%}。</li>
<li><b>盘中推荐 {_eq("A", A, "2025")}</b>。</li>
<li><b>开盘那一笔只有 {sg(_yp("A", "2025", "open"), 1)}</b>（2024 年 {sg(_yp("A", "2024", "open"), 1)}）：几乎没有"已敲入、股价回到期初价附近"的合约。<b>盘中各笔：盘中一直往一个方向走到收盘的日子亏</b>：01-14（{_evs("2025-01-14")}）盘中各笔 {sg(_yd("A", "2025", "intra", "2025-01-14"), 1)}、当天合计 {sg(_ye("2025-01-14", "gA"), 1)}；01-03（{_evs("2025-01-03")}）盘中各笔 {sg(_yd("A", "2025", "intra", "2025-01-03"), 1)}。1 月盘中各笔合计 {sg(_yp("A", "2025", "intra", "2025-01-01", "2025-01-31"), 1)}（这两天 {sg(_r1(_yd("A", "2025", "intra", "2025-01-14")) + _r1(_yd("A", "2025", "intra", "2025-01-03")), 1)}，其余日子往回走的多，合计 {sg(_r1(_yp("A", "2025", "intra", "2025-01-01", "2025-01-31")) - _r1(_yd("A", "2025", "intra", "2025-01-14")) - _r1(_yd("A", "2025", "intra", "2025-01-03")), 1)}）。</li>
<li><b>前一天持仓差：1 月 {sg(_yp("A", "2025", "carried", "2025-01-01", "2025-01-31"), 1)}</b>。700 多份都还活着、股价在期初价附近来回走，前一天涨了没卖完、第二天又跌（反过来也一样）。</li>
<li><b>04-07 一天 {sg(_ye(_d25, "gA"), 1)}</b>（清明假期后第一个交易日，中美关税相互加码之后）：只剩 {_ye(_d25, "alive"):.0f} 份活着，{_evs(_d25)}，{_ye(_d25, "limit_close"):.0%} 收盘封跌停。开盘就买进（开盘那一笔 {sg(_yd("A", "2025", "open", _d25), 1)}）、盘中跌了又买（{sg(_yd("A", "2025", "intra", _d25), 1)}），都比收盘才买贵，前一天持仓差 {sg(_yd("A", "2025", "carried", _d25), 1)}；摊到活着的每份约 {sg(_ye(_d25, "gA") * _n25 / _ye(_d25, "alive"))}。</li>
<li><b>收盘推荐 {_eq("B", B, "2025")}</b>：1 月同样的原因；开盘、盘中那些日子不影响它（04-07 {sg(_ye(_d25, "gB"), 1)}）。</li>
</ul>
<div class="box"><p><b>小结：事后看，两条推荐在哪些情形赚、哪些情形亏</b>（这些情形都是事后才知道的，只用来解释，不能拿来事先切换规则）</p><ul>
<li><b>盘中推荐赚得多</b>：已敲入、股价又回到期初价附近，碰上跳空当天往回走（2024 年 10-08）。</li>
<li><b>盘中推荐亏</b>：跳空或盘中价格接着往同一个方向走，尤其封涨跌停（2025 年 04-07、01-14）；股价隔天来回走时前一天持仓差也亏（2025 年 1 月 {sg(_yp("A", "2025", "carried", "2025-01-01", "2025-01-31"), 1)}）。敲入少的批次开盘那一笔赚得少（2023、2025 年 {sg(_xp("A", "开盘那一笔", "2023"), 1)}、{sg(_xp("A", "开盘那一笔", "2025"), 1)}），但 2023 年那批仍多赚 {sg(_wg(A, "2023"), 1)}。前提是开盘那一笔能按开盘价成交。</li>
<li><b>收盘推荐</b>：按批看起伏比盘中推荐小（6 批标准差 {f0(_wgs(B).std(ddof=1), 1)} 对 {f0(_wgs(A).std(ddof=1), 1)}，最差一批 {sg(min(_wg(B, y) for y in YEARS), 1)}）；按份看对冲误差四组都略大于每日对冲。1 月起息那组多赚比盘中推荐少，7 月、其余月份两组不少（第 1 页下表）。</li>
</ul></div>
<p class="note">AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成。</p>
""")

# ───────────────────────── 排版（同 build_call_report.py） ─────────────────────────
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

NETTAG = [("_v11", "模拟训"), ("_v10", "模拟训·30 分钟"), ("_v6", "真实训·分块重抽样"), ("_v5", "真实训·去漂移"), ("_v2", "模拟训·收盘"), ("_ft", "预训练 + 真实微调")]


def readable(t):
    """11-14 用户："尽量把v什么去掉，要能看懂，你的v几谁能看懂"：网络族的代号（_v2、_v10……）换成怎么训的（第 5 页的表）。
    文件名、代码里的 _v6（如 final_v6i183、ntb_cao_ens5_v6）前面是字母或数字，不换。同 report/sb30b_figs.py 的 readable。"""
    import re as _re
    for tok, nm in NETTAG:
        t = _re.sub(rf"不交易带 {tok} 集成", f"不交易带网络（{nm}）", t)
        t = _re.sub(rf"不交易带 {tok} 种子 (\d)", rf"不交易带网络（{nm}，种子 \1）", t)
        t = _re.sub(rf"不交易带 {tok}(?![A-Za-z0-9])", f"不交易带网络（{nm}）", t)
        t = _re.sub(rf"(?<![A-Za-z0-9/]){tok}(?![A-Za-z0-9])", f"「{nm}」", t)
    return t


sections = [readable(s) for s in sections]
# 11-15 晚用户："13和20页删掉"：两条推荐分情况的那一页（cond）、按结局拆开（二）（out2）不放进 PDF；代码和断言留着，数字在研究日志里
_ib, _ig = (next(i_ for i_, x_ in enumerate(sections) if f"⟪{k_}⟫" in x_) for k_ in ("batch", "gain"))
if _ig > _ib:
    sections.insert(_ib, sections.pop(_ig))                            # 11-15 晚：先讲钱从哪来，再按批次、按结局
DROP = {"cond", "out2", "attr", "y2025old", "out1"}                  # 11-16 用户"一页讲2024，一页讲2025"：旧的 2025 页、按结局那页不放
sections = [s_ for s_ in sections if re.findall(r"⟪(\w+)⟫", s_)[0] not in DROP]
_PG = {}
for _i, _s in enumerate(sections):                                       # 11-15：页码自动编（每节一页，下面的 overflow 检查保证）
    for _k in re.findall(r"⟪(\w+)⟫", _s):
        _PG[_k] = _i + 1


def _fill(t):
    t = re.sub(r"⟪\w+⟫", "", t)
    for _k in set(re.findall(r"⟦(\w+)⟧", t)):
        assert _k in _PG, _k
        t = t.replace(f"⟦{_k}⟧", str(_PG[_k]))
    return t


_ANC = [re.findall(r"⟪(\w+)⟫", s_)[0] for s_ in sections]                  # 每节第一个锚点 = 这一节的名字（下面按名字定放大档）
sections = [_fill(s) for s in sections]
sections = [s.replace("−", "-") for s in sections]                       # 冬青黑体没有 U+2212
sections = [re.sub(r"(?<=[0-9%）⟧])\s*–\s*(?=[0-9+\-⟦（第])", "～", s) for s in sections]        # 11-16 十遍检查：数字范围"2016–2020"在这款字体里跟减号一样
sections = [re.sub(r"(?<=[A-Za-z])–(?=[A-Za-z])", "-", s) for s in sections]                     # 人名之间"Whalley–Wilmott"
sections = [re.sub(r"」 (?=[\u4e00-\u9fff])", "」", s) for s in sections]

# 11-15 晚用户："有的页码空的话字大一些"：每节一个放大档，0 = 不放大，1–5 = 正文、表格、注释的字号 ×1.08 / ×1.16 / ×1.25 / ×1.4 / ×1.6（标题不变）。
# 档位是逐节试出来的：从 3 档开始，排不下一页就降一档，取排得下的最大档（环境变量 SB30_UP 可以临时覆盖，调档时用）。
UPF = {1: 1.08, 2: 1.16, 3: 1.25, 4: 1.4, 5: 1.6}                       # 11-15 晚：只放结果的页很空，加 4、5 两档
UP = {"cover": 0, "setup": 0, "methods": 0, "method": 0, "band": 1, "bandpath": 4, "reg": 2, "nn": 4, "nngrid": 3, "nnpath": 4, "res": 0,
      "resreg": 4, "gain": 0, "batch": 1, "y2024": 0, "y2025": 0}      # 11-15 晚 scratchpad tune_up.py 逐节试出来的
if os.environ.get("SB30_UP"):
    UP = json.loads(os.environ["SB30_UP"])
    print("ANC", json.dumps(_ANC, ensure_ascii=False))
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


SUBDIR = Path(tempfile.gettempdir()) / "sb30b_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT = "卖出个股雪球的对冲，每 30 分钟可以调一次 · 711 只深市个股 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 只跟每日对冲比"
chars = "".join(sorted(set("".join(sections) + FOOT + "0123456789+-.,%（）()/ ")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
arch = pymupdf.Archive(str(FIG))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "sb30b_tmp.pdf"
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
        overflow.append((k + 1, n))
writer.close()
doc = pymupdf.open(str(tmp))
font = pymupdf.Font(fontfile=str(SUBDIR / "zh-regular.ttf"))
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((34, PAGE.height - 14), FOOT, font=font, fontsize=7.5)
    _pg = f"{i + 1} / {len(doc)}"
    tw.append((PAGE.width - 34 - font.text_length(_pg, fontsize=7.5), PAGE.height - 14), _pg, font=font, fontsize=7.5)          # 11-16：右对齐
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "sb30b_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
import shutil
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "overflow sections:", overflow, f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
