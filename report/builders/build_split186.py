"""第 186 步的单独报告：对冲的好处在不同股票上一样吗——按市值、行业、板块拆开（每 30 分钟版）。用户 11-13："不要放进报告，给我出一个单独的报告"。
数字读 outputs/stocks/grid711/p3/final_split186/（python -m src.final_split186 labels / placebo / perm 2000 10 / perm 2000 / split 12 / split 6 / split 24 / tables），
图读 outputs/report_split186/figs（report/split186_figs.py）。只跟每日对冲（只在收盘）比，不做方法之间的比较。
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_split186
页面上的负号用 ASCII "-"（Hiragino 没有 U+2212）。
"""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf
from fontTools import subset as ftsub
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont, newTable

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
D = P3 / "final_split186"
FIG = ROOT / "outputs" / "report_split186" / "figs"
OUTFILE = ROOT / "report" / "exports" / "对冲效果按市值和行业拆开_每30分钟.pdf"
BASE = "每日 delta（基准）｜收盘"
PRODS = ("雪球", "call")
REPD = {"雪球": P3 / "final_report30", "call": P3 / "final_report30c"}
TAG = {"雪球": "sb", "call": "call"}
DIMS = {"市值": ["小", "中", "大"], "行业 6 类": ["电子信息", "装备制造", "医药", "材料化工", "消费", "其他"], "证监会门类": ["制造业", "信息技术", "其他"], "板块": ["主板", "创业板"]}
KEYM = {"雪球": ["每 30 分钟调到 delta｜每 30 分钟", "WW γ1000｜收盘", "WW γ1000｜每 30 分钟", "Zakamouline γ30｜每 30 分钟", "LMKW η1000｜每 30 分钟",
                 "Relaxed Hull-White + WW 带｜每 30 分钟", "不交易带 _v10 集成｜每 30 分钟", "不交易带 _v6 集成｜每 30 分钟"],
        "call": ["每 30 分钟调到 delta｜每 30 分钟", "WW γ1000｜收盘", "WW γ1000｜每 30 分钟", "Zakamouline γ100｜每 30 分钟", "LMKW η1000｜每 30 分钟",
                 "Hull-White｜收盘", "Hull-White + WW 带｜每 30 分钟", "不交易带 _c2 种子 1｜每 30 分钟", "不交易带 _c6 种子 0｜每 30 分钟"]}
FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"

# ─────────────────────────── 数据 ───────────────────────────
SP = {p: pd.read_csv(D / f"split_{p}_two_way_b12.csv") for p in PRODS}
TP = {p: pd.read_csv(D / f"test_perm_{p}.csv") for p in PRODS}
TB = {p: {b: pd.read_csv(D / f"test_{p}_two_way_b{b}.csv") for b in (6, 12, 24)} for p in PRODS}
CV = {p: pd.read_csv(D / f"covars_{p}_two_way_b12.csv") for p in PRODS}
FR = {p: pd.read_csv(D / f"frontier_{p}.csv") for p in PRODS}
LS = {p: pd.read_csv(D / f"limsplit_{p}.csv") for p in PRODS}
PL = pd.read_csv(D / "placebo.csv")
PLP = {p: pd.read_csv(D / f"placebo_perm_{p}.csv") for p in PRODS}
LAB = pd.read_csv(D / "labels.csv", dtype={"code": str})
UNIT = pd.read_csv(D / "check_turnover_unit.csv", dtype={"code": str})
SC = {p: pd.read_csv(REPD[p] / "scores.csv") for p in PRODS}
PASS = {p: SC[p][(SC[p].group == "711 只三组合起来") & SC[p].crit1 & SC[p].crit2].mid.tolist() for p in PRODS}
for p in PRODS:
    for m in KEYM[p]:
        assert m in set(SP[p].method), (p, m)


def g(v, nd=0, sign=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{float(v):+.{nd}f}" if sign else f"{float(v):.{nd}f}"
    return "0" if float(s) == 0 else s


def qf(q):
    return "&lt; 0.001" if q < 0.001 else f"{q:.3f}"


def short(m):
    return m.replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）").replace("每 30 分钟调到 delta（每 30 分钟）", "每 30 分钟都调到 delta")


def flag(p, m):
    """call 的回归、网络多拿股票（第 172、180 步按登记的读法不推荐）；雪球的网络不过合理性判据（只作对照）。"""
    if p == "call" and (any(k in m for k in ("Hull-White", "Delta-", "Relaxed")) or "_c2" in m or "_c6" in m):
        return " †"
    if p == "雪球" and ("集成" in m or "种子" in m):
        return " ‡"
    return ""


def sval(p, dim, m, grp, col="d_score"):
    return SP[p][(SP[p].dim == dim) & (SP[p].method == m) & (SP[p].group == grp)].iloc[0][col]


def q(p, dim, m, stat="d_score", kind="perm", b=12):
    T = TP[p] if kind == "perm" else TB[p][b]
    return T[(T.dim == dim) & (T.method == m) & (T.stat == stat)].iloc[0].q


def fr(p, dim, grp, rule):
    F = FR[p]
    return F[(F.dim == dim) & (F.group == grp) & (F.src == "method") & (F.rule == rule)].iloc[0]


def rel_sd(p, dim, grp, m):
    """标准差比基准降了多少，占基准标准差的 %。"""
    b, x = fr(p, dim, grp, BASE), fr(p, dim, grp, m)
    return (x.sd - b.sd) / b.sd * 100


def med(p, dim, grp):
    return SP[p][(SP[p].dim == dim) & (SP[p].group == grp) & SP[p].method.isin(PASS[p])].d_score.median()


def n_neg(p, dim):
    s = SP[p][(SP[p].dim == dim) & SP[p].method.isin(PASS[p])]
    return int((s.groupby("method").d_score.min() < 0).sum())


def n_sig(p, dim, stat="d_score", kind="perm", b=12):
    T = TP[p] if kind == "perm" else TB[p][b]
    t = T[(T.dim == dim) & (T.stat == stat) & T.method.isin(PASS[p])]
    return int((t.q < 0.05).sum())


def cov(p, dim, grp, col):
    return CV[p][(CV[p].dim == dim) & (CV[p].group == grp)].iloc[0][col]


# ─────────────────────────── 排版小工具（同 report/build_sb30b.py） ───────────────────────────
CSS = open(ROOT / "report" / "build_call_report.py", encoding="utf-8").read().split('CSS = f"""')[1].split('"""')[0].replace("{{", "{").replace("}}", "}") \
    .replace("{F_REG}", F_REG).replace("{F_BOLD}", F_BOLD)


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


CONS = pd.read_csv(D / "consistency.csv")


def cons(p, dim, a, b, col="all_three_same"):
    return int(CONS[(CONS["prod"] == p) & (CONS.kind == "两组比较") & (CONS.dim == dim) & (CONS.a == a) & (CONS.b == b)].iloc[0][col])


def consb(p, dim, grp, col):
    return CONS[(CONS["prod"] == p) & (CONS.kind == "跟基准比") & (CONS.dim == dim) & (CONS.a == grp)].iloc[0][col]


def med_col(p, dim, grp, col):
    return SP[p][(SP[p].dim == dim) & (SP[p].group == grp) & SP[p].method.isin(PASS[p])][col].median()


def med_relsd(p, dim, grp):
    return float(np.median([rel_sd(p, dim, grp, m) for m in PASS[p]]))


def exceptions(p, dim):
    s = SP[p][(SP[p].dim == dim) & SP[p].method.isin(PASS[p]) & (SP[p].d_score < 0)]
    return "；".join(f"{short(r.method)}在{'“' + r.group + '”' if dim != '市值' else r.group + '盘'} {g(r.d_score)}" for r in s.itertuples())


def n_sd_small_most(p):
    return sum(1 for m in PASS[p] if np.argmin([rel_sd(p, "市值", x, m) for x in DIMS["市值"]]) == 0)


def mark(p, m):
    return flag(p, m) + ("" if m in PASS[p] else " §")


def lsv(p, m, dim, grp, lim, col="d_score"):
    L = LS[p]
    return L[(L.method == m) & (L.dim == dim) & (L.group == grp) & (L.lim == lim)].iloc[0][col]


SEC = []                                                                        # (名字, html)；页码按"一节一页"算，排完检查没有溢出
NC = len(LAB)
NM = {p: len(SP[p].method.unique()) for p in PRODS}
WWI = "WW γ1000｜每 30 分钟"
D30 = "每 30 分钟调到 delta｜每 30 分钟"
NOL, HASL = "没有涨跌停", "存续期有涨跌停"

# ─────────────────────────── 第 1 页：总结 ───────────────────────────
PAIRK = {("雪球", "市值"): ("小", "大"), ("雪球", "行业 6 类"): ("装备制造", "其他"), ("雪球", "板块"): ("创业板", "主板"),
         ("call", "市值"): ("小", "大"), ("call", "行业 6 类"): ("装备制造", "消费"), ("call", "板块"): ("创业板", "主板")}
key = []
for p in PRODS:
    for dim in ("市值", "行业 6 类", "板块"):
        a_, b_ = PAIRK[(p, dim)]
        key.append([p if dim == "市值" else "", dim, "、".join(f"{x} {g(med(p, dim, x))}" for x in DIMS[dim]), f"{n_sig(p, dim)} / {len(PASS[p])}",
                    f"{n_sig(p, dim, kind='boot')} / {len(PASS[p])}", f"{a_} 对 {b_}：{cons(p, dim, a_, b_)} / {len(PASS[p])}", f"{n_neg(p, dim)} / {len(PASS[p])}"])
sm = {x: rel_sd("call", "市值", x, WWI) for x in DIMS["市值"]}
SEC.append(("sum", f"""
<h1>对冲的好处在不同股票上一样吗：按市值、行业、板块拆开</h1>
<p class="sub">现行两份每 30 分钟版报告（卖出个股雪球、卖出个股 call）的同一批合约：2021 年以后起息的 {NC:,} 份（711 只深市个股的 1 月、7 月、其余月份起息，加另外 249 只的 1 月起息）· 每 30 分钟可以对冲一次 · 默认成本口径 = 手续费（买万 2 / 卖万 7）+ 冲击成本（Y = 0.2，每份 300 万）· 每个方法、每一组都只跟每日对冲（只在收盘调到 delta）比 · 研究日志第 186 步</p>
<div class="box"><p><b>问的是什么</b>：报告里每个方法比每日对冲多出来的好处（得分差 = 均值 − 1.5 × 标准差的差），在大盘股和小盘股、不同行业、主板和创业板之间是不是一样。这里只描述和检验，<b>不按组另定规则</b>：第 8 步按组挑规则，样本外不如"全体同一条"，是过拟合。按登记，说"某组好处更大"要得分差、均值差、比基准好的占比三个方向一致才算（第 §PG[cons]§ 页）。</p></div>
<h3>结论</h3>
<ul>
<li><b>call：小盘股的好处大得多，三个指标方向一致。</b>判定都过的 {len(PASS["call"])} 个方法，得分差中位数小盘 {g(med("call", "市值", "小"))}、中盘 {g(med("call", "市值", "中"))}、大盘 {g(med("call", "市值", "大"))} bp / 份；小盘对大盘 {cons("call", "市值", "小", "大")} / {len(PASS["call"])} 个方法的得分差、均值差、比基准好的占比都是小盘更高；WW γ1000（每 30 分钟）的标准差降了基准的 {g(-sm["小"], 0, False)}% / {g(-sm["中"], 0, False)}% / {g(-sm["大"], 0, False)}%。行业里装备制造最大（{g(med("call", "行业 6 类", "装备制造"))}）、消费最小（{g(med("call", "行业 6 类", "消费"))}），也是 {cons("call", "行业 6 类", "装备制造", "消费")} / {len(PASS["call"])} 一致。只有 2 个只在收盘的方法各有一组略差（第 §PG[call_size]§、§PG[call_ind]§ 页）。主板对创业板、证监会门类之间没有稳的差别。</li>
<li><b>call 小盘股好处大，主要来自存续期碰到过涨跌停的合约。</b>WW γ1000（每 30 分钟）在没碰到涨跌停的合约上好处很小（小 {g(lsv("call", WWI, "市值", "小", NOL))}、中 {g(lsv("call", WWI, "市值", "中", NOL))}、大 {g(lsv("call", WWI, "市值", "大", NOL))}），碰到过的 {g(lsv("call", WWI, "市值", "小", HASL))} / {g(lsv("call", WWI, "市值", "中", HASL))} / {g(lsv("call", WWI, "市值", "大", HASL))}；小盘股碰到涨跌停也最多。跟两份报告的读法一致：盘中检查的好处主要是在涨停前买进（第 §PG[why]§ 页）。</li>
<li><b>雪球：按登记的规则，市值、行业、板块之间都没有稳的差别。</b>只看得分差，创业板（{g(med("雪球", "板块", "创业板"), 1)}）高于主板（{g(med("雪球", "板块", "主板"), 1)}），医药（{g(med("雪球", "行业 6 类", "医药"), 1)}）和"其他"（{g(med("雪球", "行业 6 类", "其他"), 1)}）比基准略差；但这些都是标准差带出来的，均值差、比基准好的占比方向相反（创业板对主板 {cons("雪球", "板块", "创业板", "主板")} / {len(PASS["雪球"])} 个方法三个指标一致，第 §PG[cons]§ 页）。</li>
<li><b>显著性</b>（第 §PG[test]§ 页）：按股票整体置换的检验下，得分差显著的方法数 call 市值 {n_sig("call", "市值")} / {len(PASS["call"])}、行业 {n_sig("call", "行业 6 类")} / {len(PASS["call"])}、板块 {n_sig("call", "板块")} / {len(PASS["call"])}；雪球板块 {n_sig("雪球", "板块")} / {len(PASS["雪球"])}、行业 {n_sig("雪球", "行业 6 类")} / {len(PASS["雪球"])}、市值 {n_sig("雪球", "市值")} / {len(PASS["雪球"])}。两向自助法（还把"换一段行情会怎样"算进去，偏保守）下只有 call 市值 {n_sig("call", "市值", kind="boot")} / {len(PASS["call"])}，其余都是 0。所以 call 的大小盘差别在 2021–2025 年里是确定的；换一个时期是不是还这么大，证据不够。</li>
</ul>
{table(["产品", "分法", "各组得分差（判定都过的方法的中位数，bp / 份）", "置换检验显著", "两向自助法显著", "三个指标方向一致", "有组比基准差"], key, cls="wide small", text_cols=3, widths=[32, 52, 300, 60, 66, 112, 60])}
<p class="note">"判定都过"= 两份报告里 711 只三组合起来判定 1、2 都过的方法（雪球 {len(PASS["雪球"])} 个、call {len(PASS["call"])} 个）；"显著"= 按方法数做 Benjamini–Hochberg 校正以后 q &lt; 0.05，指标是得分差；"三个指标方向一致"= 两组比较时得分差、均值差、比基准好的占比都是前一组更高（或都更低）的方法数。call 里判定都过的回归、网络比 delta 多拿股票，两份报告和第 172、180 步按登记的读法不推荐（表里标 †）；雪球的网络不过合理性判据，只作对照（标 ‡）。</p>
<p class="note">页码：§PG[set]§ 设定和分组 · §PG[test]§ 显著性怎么检验 · §PG[cons]§ 方向一致检查 · §PG[sb_size]§–§PG[sb_fr2]§ 雪球（市值、行业、板块、前沿）· §PG[call_size]§–§PG[call_fr2]§ call · §PG[why]§ 为什么、局限 · §PG[appA1]§–§PG[appB]§ 附录</p>
"""))

# ─────────────────────────── 设定和分组 ───────────────────────────
dt = [["市值", "起息前 20 个交易日的平均流通市值 = 成交额 ÷ 换手率（data/stocks）；每个起息月内按市值分三档，边界每月重算", "起息时就知道；不用 stock_info 的快照市值（下载时的，有前视）"],
      ["行业 6 类", "证监会行业大类归并成 6 类：电子信息、装备制造、医药、材料化工、消费、其他（第 8 步的归并，p3_segments.sector）", "我们以前的归并，不是官方分类；用它是为了跟第 8 步可比"],
      ["证监会门类", "industry_history 的门类；制造业约占 72%，只分制造业 / 信息技术 / 其他", "官方分类；另外 249 只没有历史记录，用大类按对照表补"],
      ["板块", "代码 30 开头 = 创业板（2020-08-24 起涨跌停 20%），其余 = 主板（10%）", "跟涨跌停规则有关，用户没问，另报"]]
rows = []
for dim in ("市值", "板块", "行业 6 类"):
    for x in DIMS[dim]:
        bs, bc = fr("雪球", dim, x, BASE), fr("call", dim, x, BASE)
        rows.append([dim if x == DIMS[dim][0] else "", x, f"{int(cov('雪球', dim, x, 'n')):,}", f"{int(cov('雪球', dim, x, 'n_stocks'))}",
                     g(cov("雪球", dim, x, "fcap_med_yi"), 0, False), g(cov("雪球", dim, x, "sigma0"), 2, False), g(cov("雪球", dim, x, "adv20_med_yi"), 1, False),
                     g(cov("雪球", dim, x, "lim_share_pct"), 1, False) + "%", g(cov("call", dim, x, "lim_share_pct"), 1, False) + "%", g(cov("雪球", dim, x, "chinext_pct"), 0, False) + "%",
                     f"{g(bs['mean'])} / {g(bs.sd, 0, False)}", f"{g(bc['mean'])} / {g(bc.sd, 0, False)}"])
nfr, npc = int((UNIT.unit == "小数").sum()), int((UNIT.unit == "百分数").sum())
SEC.append(("set", f"""
<h2>一、设定和分组</h2>
{table(["分法", "怎么分", "说明"], dt, cls="wide", text_cols=3, widths=[55, 430, 245])}
<p class="note">换手率的单位因股票而异：{nfr} 只存的是小数（0.018 = 1.8%）、{npc} 只存的是百分数；同一只股票内部不变（20 日中位数最大只跳 10 倍，是新股解禁，没有 100 倍的跳）。只用快照市值判断单位，起息时的市值仍按当时的成交额 ÷ 换手率算。抽查：宁德时代 2021-01 约 3,607 亿，平安银行约 3,610 亿。行业用 2024 年以后的记录，对 2021–2023 年起息的合约有轻微前视；行业很少变。</p>
<h3>各组的特点（两个产品同一批合约）</h3>
{table(["分法", "组", "合约", "股票", "流通市值中位数（亿）", "起息 vol", "起息前 20 天成交额中位数（亿）", "涨跌停天数占比：雪球存续期", "call 存续期", "创业板", "雪球基准 均值 / 标准差", "call 基准 均值 / 标准差"], rows, cls="wide small", text_cols=2,
        widths=[42, 46, 44, 32, 56, 38, 70, 70, 44, 36, 90, 90])}
<p class="note">样本都是深市股票，"大"档（中位数约 {g(cov('雪球', '市值', '大', 'fcap_med_yi'), 0, False)} 亿）只是样本里相对大，不等于沪深 300 那种大盘股。每个起息月每档最少 {int(LAB.groupby(['month', '市值']).size().min())} 份，共 {LAB.month.nunique()} 个起息月。"涨跌停天数占比"= 存续期内收盘涨跌停的交易日 ÷ 存续交易日，按各产品自己的存续期算（雪球敲出就结束，中位数约 2 个月；call 跟满一年）。基准 = 每日对冲（只在收盘调到 delta；雪球用 local vol delta，call 用 BS delta）的每份合约损益（bp / 份，占名义本金）。<b>call 的基准在小盘股里亏得多、波动大得多</b>（标准差 {g(fr('call', '市值', '小', BASE).sd, 0, False)} 对大盘 {g(fr('call', '市值', '大', BASE).sd, 0, False)}），所以后面另报"标准差降了基准的百分之几"。</p>
"""))

# ─────────────────────────── 显著性怎么检验 ───────────────────────────
pl = PL.groupby(["prod", "mode", "stat"]).p.apply(lambda v: (v < 0.05).mean())
pp = {p: PLP[p].groupby("stat").p.apply(lambda v: (v < 0.05).mean()) for p in PRODS}
cal = []
for lab, mode in (("只按起息月重抽（作废）", "month"), ("两向重抽：起息月 × 股票", "two_way")):
    cal.append([lab] + [f"{pl[(p, mode, st)] * 100:.1f}%" for p in PRODS for st in ("d_mean", "d_score")])
cal.append(["按股票整体置换（主检验）"] + [f"{pp[p][st] * 100:.1f}%" for p in PRODS for st in ("d_mean", "d_score")])
SEC.append(("test", f"""
<h2>二、显著性怎么检验</h2>
<div class="box"><p><b>难点</b>：合约之间不独立。① 同一个月起息的合约共享同一段大盘行情；② 相邻月份起息的合约，一年的存续期有 11 个月重叠；③ 同一只股票在很多个月里反复出现，股票自己的特点（波动大、常涨停）会跟着它进每一组。所以不能拿 {NC:,} 份合约当独立样本算标准误。</p></div>
<h3>试过的三种做法，和"本来没有差别"时它们误报多少</h3>
<p>安慰剂：每只股票随机分到 3 组（同一只股票所有合约同一组），重复做检验，看 p &lt; 0.05 的比例。检验对的话应约 5%。</p>
{table(["做法", "雪球：均值差", "雪球：得分差", "call：均值差", "call：得分差"], cal, cls="wide", text_cols=1, widths=[250, 110, 110, 110, 110])}
<ul>
<li><b>只按起息月重抽</b>（平稳自助法，Politis &amp; Romano 1994，平均块长 12 个月）：保留了 ① ②，但每组里是哪些股票固定不变，漏了 ③，误报 29%–62%。第一次跑出来"大多数方法都显著"就是它，已作废。</li>
<li><b>两向重抽</b>：起息月（同上）和股票（独立有放回）各抽一遍，每份合约的权重 = 两边被抽中次数的乘积（Owen 2007 的 pigeonhole bootstrap，原文本地没有）。它把"换一段行情会怎样"也算进去，误报只有 0%–0.3%，偏保守，会漏掉真的差别。各组的 95% 区间用它。</li>
<li><b>按股票整体置换（主检验）</b>：原假设是分组跟好处无关。每次置换把每只股票整条按月的标签换给另一只同类型的股票（711 只之间、另外 249 只之间），统计量是各组好处的加权组间方差，置换 2,000 次。误报 0.6%–7%，跟 5% 相符（同一次随机分组里各方法高度相关，只相当于 10 次独立试验，所以上下浮动）。</li>
</ul>
<p>正式检验重抽、置换各 2,000 次；安慰剂为了省时间，按月、两向重抽各 999 次，置换 499 次，随机分组按月、两向 20 次，置换 10 次，每 3 个方法取 1 个。每个产品、每种分法、每个指标里，按方法数做 Benjamini–Hochberg 校正，q &lt; 0.05 才说"显著不同"。</p>
<div class="key"><p><b>两种检验怎么一起读</b>：置换检验问"2021–2025 这几年里，分组跟好处有没有关系"，两向自助法还问"换一段行情还会这样吗"。下面每张表两个 q 都列。前者显著、后者不显著 = 这几年里确实不同，但不能保证以后也这样。另外，显著只说明"不一样"，要说"哪组更好"，还要过下一页的方向一致检查。</p></div>
"""))

# ─────────────────────────── 方向一致检查 ───────────────────────────
PAIRS = [("市值", "小", "大"), ("市值", "小", "中"), ("市值", "中", "大"), ("板块", "创业板", "主板"), ("行业 6 类", "装备制造", "消费"), ("行业 6 类", "装备制造", "医药"),
         ("行业 6 类", "装备制造", "其他"), ("行业 6 类", "电子信息", "医药"), ("行业 6 类", "电子信息", "其他")]
cr = []
for p in PRODS:
    for dim, a_, b_ in PAIRS:
        n = len(PASS[p])
        cr.append([p if (dim, a_, b_) == PAIRS[0] else "", f"{dim}：{a_} 对 {b_}", f"{cons(p, dim, a_, b_, 'score_a_gt_b')} / {n}", f"{cons(p, dim, a_, b_, 'mean_a_gt_b')} / {n}",
                   f"{cons(p, dim, a_, b_, 'better_a_gt_b')} / {n}", f"<b>{cons(p, dim, a_, b_)} / {n}</b>"])
bn = []
for p in PRODS:
    for dim, grp in (("行业 6 类", "医药"), ("行业 6 类", "其他"), ("市值", "大"), ("行业 6 类", "消费")):
        n = len(PASS[p])
        bn.append([p if (dim, grp) == ("行业 6 类", "医药") else "", f"{dim}：{grp}", f"{int(consb(p, dim, grp, 'score_neg'))} / {n}", f"{int(consb(p, dim, grp, 'mean_neg'))} / {n}",
                   f"{int(consb(p, dim, grp, 'better_lt_half'))} / {n}", f"{int(consb(p, dim, grp, 'neg_all_three'))} / {n}", g(consb(p, dim, grp, "med_d_score"), 1), g(consb(p, dim, grp, "med_d_mean"), 1),
                   g(consb(p, dim, grp, "med_better"), 2, False)])
SEC.append(("cons", f"""
<h2>三、方向一致检查（登记的规则）</h2>
<p>第 186 步登记的研究前反思 3(b)：得分差对标准差很敏感，少数几份极端合约就能拉动它。所以说"A 组比 B 组好处大"，要<b>得分差、均值差、比基准好的合约占比</b>三个都是 A 组更高才算。下表是判定都过的方法里，各项"A 组更高"的方法数（11-14 按独立核对补做；第一版报告没做）。</p>
{table(["产品", "比较（A 对 B）", "得分差 A 更高", "均值差 A 更高", "比基准好的占比 A 更高", "三个都一致"], cr, cls="wide small", text_cols=2, widths=[40, 190, 100, 100, 130, 100])}
<ul>
<li><b>call</b>：小盘对大盘、小盘对中盘、装备制造对消费、装备制造对医药都是 {cons("call", "市值", "小", "大")} / {len(PASS["call"])} 或接近，好处大的那一组三个指标都更高，是稳的差别。创业板对主板只有 {cons("call", "板块", "创业板", "主板")} / {len(PASS["call"])}：均值差几乎都是创业板高，得分差多数是主板高。</li>
<li><b>雪球</b>：没有一项过半。创业板对主板的得分差 {cons("雪球", "板块", "创业板", "主板", "score_a_gt_b")} / {len(PASS["雪球"])} 是创业板高，均值差只有 {cons("雪球", "板块", "创业板", "主板", "mean_a_gt_b")} / {len(PASS["雪球"])}；电子信息对医药、电子信息对"其他"三个都一致的是 0。</li>
</ul>
<h3>"某组比基准差"也要三个一致：得分差为负的方法里，均值差也为负、比基准好的占比也低于一半的有几个</h3>
{table(["产品", "组", "得分差为负", "均值差为负", "比基准好的占比 &lt; 50%", "三个都比基准差", "得分差中位数", "均值差中位数", "比基准好的占比中位数"], bn, cls="wide small", text_cols=2, widths=[36, 100, 64, 64, 92, 84, 68, 68, 90])}
<p class="note">雪球医药、"其他"得分差为负的方法各有 {int(consb("雪球", "行业 6 类", "医药", "score_neg"))}、{int(consb("雪球", "行业 6 类", "其他", "score_neg"))} 个，但均值差中位数为正、比基准好的占比中位数在 0.53 以上：得分差为负来自标准差略高（中位数 {g(med_relsd("雪球", "行业 6 类", "医药"), 1)}%、{g(med_relsd("雪球", "行业 6 类", "其他"), 1)}%），不是多数合约变差。数字来自 outputs/stocks/grid711/p3/final_split186/consistency.csv（python -m src.final_split186 consistency）。</p>
"""))


# ─────────────────────────── 每个产品：市值、行业、板块、前沿 ───────────────────────────
def detail_table(p, dim, small=False):
    """得分差（各组）、标准差变化（占基准的 %，组数 ≤ 3 时才列）、置换 q、两向 q、均值差的置换 q。列宽之和 + 每列内边距要放得进 774px 的版心。"""
    lv = DIMS[dim]
    sdc = len(lv) <= 3
    rows = []
    for m in KEYM[p]:
        rows.append([short(m) + mark(p, m)] + [g(sval(p, dim, m, x)) for x in lv] + ([g(rel_sd(p, dim, x, m), 0) + "%" for x in lv] if sdc else []) +
                    [qf(q(p, dim, m)), qf(q(p, dim, m, kind="boot")), qf(q(p, dim, m, stat="d_mean"))])
    head = ["方法"] + ([f"得分差：{x}" for x in lv] if sdc else list(lv)) + ([f"标准差变化：{x}" for x in lv] if sdc else []) + ["置换 q", "两向 q", "均值差 置换 q"]
    w = [170] + [46] * len(lv) + ([52] * len(lv) if sdc else []) + [46, 46, 56]
    if not sdc:
        w = [170] + [52] * len(lv) + [50, 50, 60]
    return table(head, rows, cls="wide small" if (small or not sdc) else "wide", text_cols=1, widths=w)


MARKS = "† call 的回归、网络比 delta 多拿股票，按登记的读法不推荐（第 172、180 步）；‡ 雪球的网络不过合理性判据，只作对照（雪球报告附录 C）；§ 报告里判定没过（711 合起来），只作对照。"


def prod_pages(p):
    pre = "sb" if p == "雪球" else "call"
    ch = "四" if p == "雪球" else "五"
    n = len(PASS[p])
    other = "（电力热力、金融、建筑、商务服务、环保等）"
    readsize = {"雪球": f"差别小：判定都过的 {n} 个方法里，置换检验下得分差显著的只有 {n_sig(p, '市值')} 个，两向自助法下 {n_sig(p, '市值', kind='boot')} 个；中位数小 {g(med(p, '市值', '小'), 1)}、中 {g(med(p, '市值', '中'), 1)}、大 {g(med(p, '市值', '大'), 1)}。小盘对大盘三个指标方向一致的只有 {cons(p, '市值', '小', '大')} / {n}，不算稳的差别。{n_neg(p, '市值')} 个方法有一档比基准差。",
                "call": f"差别很大、方向一致：判定都过的 {n} 个方法里，置换检验下 {n_sig(p, '市值')} 个显著（两向自助法下 {n_sig(p, '市值', kind='boot')} 个）；中位数小 {g(med(p, '市值', '小'))}、中 {g(med(p, '市值', '中'))}、大 {g(med(p, '市值', '大'))}；小盘对大盘三个指标 {cons(p, '市值', '小', '大')} / {n} 一致。标准差降低的比例也是小盘最大（{n_sd_small_most(p)} / {n} 个方法），所以不只是小盘股的基准风险本来就大。只有 1 个方法有一档比基准差：{exceptions(p, '市值')}。"}[p]
    pages = [(f"{pre}_size", f"""
<h2>{ch}、{'卖出雪球' if p == '雪球' else '卖出 call'}：按市值</h2>
<table class="wide"><tr><td class="lay" style="width: 470px">{img(f"dots_{TAG[p]}_市值.png", 465)}</td>
<td class="lay" style="padding-left: 8px"><p>{readsize}</p>
<p class="note">图：每个方法比每日对冲的得分差（bp / 份），三种颜色 = 小、中、大三档；横线是两向自助法的 95% 区间（偏宽）；右边是置换检验的 q（加粗 = q &lt; 0.05）。下表的"标准差变化"= （方法的标准差 − 基准的标准差）÷ 基准的标准差，同一组内算。</p></td></tr></table>
{detail_table(p, '市值')}
<p class="note">{MARKS}"均值差 置换 q"：同一个检验换成均值差。</p>
""")]
    readind = {"雪球": f"医药和“其他”{other}的得分差多为负（中位数 {g(med(p, '行业 6 类', '医药'), 1)}、{g(med(p, '行业 6 类', '其他'), 1)}），其余四个行业 +12 到 +20；置换检验下 {n_sig(p, '行业 6 类')} / {n} 个显著，两向自助法下 {n_sig(p, '行业 6 类', kind='boot')} 个。但这两个行业的均值差为正（中位数 {g(med_col(p, '行业 6 类', '医药', 'd_mean'), 1)}、{g(med_col(p, '行业 6 类', '其他', 'd_mean'), 1)}），比基准好的合约占比是六个行业里最高的：得分差为负是标准差略高带出来的。按登记的规则不算稳的差别（第 §PG[cons]§ 页），写进局限，不按行业另定规则。",
               "call": f"每个行业的得分差都为正（只有 1 个方法例外：{exceptions(p, '行业 6 类')}）；装备制造最大（中位数 {g(med(p, '行业 6 类', '装备制造'))}），消费最小（{g(med(p, '行业 6 类', '消费'))}），三个指标 {cons(p, '行业 6 类', '装备制造', '消费')} / {n} 一致。得分差在置换检验下 {n_sig(p, '行业 6 类')} / {n} 个显著；均值差显著的多得多（见表最后一列）。"}[p]
    pages.append((f"{pre}_ind", f"""
<h2>{ch}（续）：按行业（6 类）</h2>
<table class="wide"><tr><td class="lay" style="width: 470px">{img(f"dots_{TAG[p]}_行业6类.png", 465)}</td>
<td class="lay" style="padding-left: 8px"><p>{readind}</p>
<p class="note">下表六个行业的列都是得分差（bp / 份，比每日对冲，同一行业内算）。各行业的合约数：{"、".join(f"{x} {int(cov(p, '行业 6 类', x, 'n')):,}" for x in DIMS['行业 6 类'])}。"其他"= 没归进前五类的证监会大类{other}。</p></td></tr></table>
{detail_table(p, '行业 6 类')}
<p class="note">{MARKS}</p>
"""))
    cs = []
    for m in KEYM[p]:
        cs.append([short(m) + mark(p, m)] + [g(sval(p, "证监会门类", m, x)) for x in DIMS["证监会门类"]] + [qf(q(p, "证监会门类", m)), qf(q(p, "证监会门类", m, kind="boot")), qf(q(p, "证监会门类", m, stat="d_mean"))])
    readb = {"雪球": f"创业板的得分差高于主板（中位数 {g(med(p, '板块', '创业板'), 1)} 对 {g(med(p, '板块', '主板'), 1)}；置换检验 {n_sig(p, '板块')} / {n} 个显著，两向自助法 {n_sig(p, '板块', kind='boot')} 个），但全部来自标准差（标准差变化中位数 {g(med_relsd(p, '板块', '创业板'), 1)}% 对 {g(med_relsd(p, '板块', '主板'), 1)}%）；均值差反而是主板高（{g(med_col(p, '板块', '创业板', 'd_mean'), 1)} 对 {g(med_col(p, '板块', '主板', 'd_mean'), 1)}），表里“均值差 置换 q”显著的是这个反方向的差别。三个指标一致的只有 {cons(p, '板块', '创业板', '主板')} / {n}，按登记的规则不算稳的差别。证监会门类之间得分差显著的 {n_sig(p, '证监会门类')} / {n} 个。",
             "call": f"主板和创业板之间、证监会门类之间，得分差都没有显著差别（置换检验 {n_sig(p, '板块')} / {n}、{n_sig(p, '证监会门类')} / {n}）。均值差却是 {cons(p, '板块', '创业板', '主板', 'mean_a_gt_b')} / {n} 个方法创业板更高（置换检验下显著 {n_sig(p, '板块', stat='d_mean')} / {n}），跟得分差方向不一致（三个指标一致 {cons(p, '板块', '创业板', '主板')} / {n}），不算稳的差别。门类的均值差显著 {n_sig(p, '证监会门类', stat='d_mean')} / {n}。"}[p]
    pages.append((f"{pre}_board", f"""
<h2>{ch}（续二）：按板块，和证监会门类</h2>
<table class="wide"><tr><td class="lay" style="width: 400px">{img(f"dots_{TAG[p]}_板块.png", 395)}</td>
<td class="lay" style="padding-left: 8px"><p>{readb}</p></td></tr></table>
{detail_table(p, '板块', small=True)}
<h3>证监会门类（制造业 / 信息技术 / 其他）</h3>
{table(["方法"] + [f"得分差：{x}" for x in DIMS["证监会门类"]] + ["置换 q", "两向 q", "均值差 置换 q"], cs, cls="wide small", text_cols=1, widths=[200, 65, 65, 65, 50, 50, 60])}
<p class="note">{MARKS}</p>
"""))
    for k, (dim, nm) in enumerate((("市值", "按市值"), ("行业 6 类", "按行业"))):
        pages.append((f"{pre}_fr{k + 1}", f"""
<h2>{ch}（续）：均值–标准差前沿，{nm}</h2>
{img(f"frontier_{TAG[p]}_{dim.replace(' ', '')}.png", 760 if dim == "市值" else 640)}
<p class="note">每个小图是一组合约：横轴每份合约损益的标准差，纵轴均值（bp / 份）；黑星 = 基准（每日对冲，只在收盘），黑叉 = 每 30 分钟都调到 delta。公式带每族扫一串参数连成线（第 178b 步的 101 条规则；虚线 = 只在收盘，实线 = 每 30 分钟）；回归、HedgeNet、神经网络每个方法一个点（空心 = 只在收盘，实心 = 每 30 分钟）。实斜线 = 跟基准得分一样（均值 − 1.5 × 标准差相同），往左上 = 得分更高；点线 = 得分 {"+15、+30" if p == "雪球" else "+100、+200、+300"}。坐标按各组基准定（横轴 = 基准标准差的 {"0.93–1.13" if p == "雪球" else "0.72–1.08"} 倍），少数点在图外{"（DDPG 不画）" if p == "雪球" else "（多是 _c6 网络）"}。</p>
"""))
    return pages


SEC += prod_pages("雪球")
SEC += prod_pages("call")

# ─────────────────────────── 为什么、局限 ───────────────────────────
lsr = []
for p in ("call", "雪球"):
    for dim in ("市值", "板块"):
        for x in DIMS[dim]:
            lsr.append([p if (dim == "市值" and x == "小") else "", f"{dim}：{x}", f"{int(lsv(p, WWI, dim, x, HASL, 'n')):,}", g(lsv(p, WWI, dim, x, HASL)), g(lsv(p, WWI, dim, x, HASL, 'd_mean')),
                        f"{int(lsv(p, WWI, dim, x, NOL, 'n')):,}", g(lsv(p, WWI, dim, x, NOL)), g(lsv(p, WWI, dim, x, NOL, 'd_mean')), g(lsv(p, D30, dim, x, NOL))])
SEC.append(("why", f"""
<h2>六、为什么不同，和局限</h2>
<h3>按存续期有没有碰到涨跌停拆开（WW γ1000，每 30 分钟；看了结果以后加的，只描述）</h3>
{table(["产品", "组", "碰到过涨跌停：合约", "得分差", "均值差", "没碰到：合约", "得分差", "均值差", "对照：每 30 分钟都调到 delta，没碰到的得分差"], lsr, cls="wide small", text_cols=2, widths=[40, 85, 85, 55, 55, 75, 55, 55, 170])}
<ul>
<li><b>call</b>：碰到过涨跌停的合约好处大得多；没碰到的合约好处很小（小 {g(lsv("call", WWI, "市值", "小", NOL))}、中 {g(lsv("call", WWI, "市值", "中", NOL))}、大 {g(lsv("call", WWI, "市值", "大", NOL))}）。小盘股好处大，主要是因为小盘股碰到涨跌停多、碰到过的合约好处也最大：盘中检查能在涨停前买进（第 176、178 步）。每 30 分钟都调到 delta 在没碰到涨跌停的合约里各组都比基准差。call 的存续期按它自己的一年算（第一版报告误用了雪球的存续期，11-14 按独立核对改）。</li>
<li><b>雪球</b>：碰到过涨跌停的合约好处小或为负（创业板碰到过的 {int(lsv("雪球", WWI, "板块", "创业板", HASL, "n")):,} 份 {g(lsv("雪球", WWI, "板块", "创业板", HASL))}），没碰到的各组都为正。</li>
<li>"存续期有没有碰到涨跌停"是事后才知道的，这张表只用来解释，不能用来选规则。</li>
</ul>
<h3>局限</h3>
<ul>
<li>差别是不是换一段行情还在，证据不够：两向自助法（把行情也当随机）下大多数不显著。样本只有 2021–2025 年（加近 1 年），{LAB.month.nunique()} 个起息月。</li>
<li>雪球：医药、"其他"得分差为负，创业板得分差高，都是标准差带出来的，均值差、比基准好的占比方向相反，按登记的规则不算稳的差别（第 §PG[cons]§ 页），不按组另定规则。</li>
<li>置换检验的统计量没有按各组的波动标准化。原假设"分组跟好处完全无关"下它是精确的；但如果各组好处一样、只是波动不同，误报率不一定是 5%（Chung &amp; Romano 2013，原文本地没有；安慰剂是随机分组，各组波动一样，测不出这一点）。call 小盘的标准差约是大盘的 2 倍；call 市值的结论（p 是 2,000 次置换能给出的最小值 0.0005，三个指标 43 / 43 一致）不受影响，q 在 0.02–0.05 之间的结果可能受影响。</li>
<li>市值、行业、板块互相混着：小盘档里创业板多（第 §PG[set]§ 页），行业之间的波动、涨跌停天数也不同。这里没有做多元回归把它们分开（登记时定的，不加新的设计）。</li>
<li>只有深市股票、只有存续的股票（用户要求不要退市的数据）；"大"档不等于沪深 300 的大盘股。行业用的是 2024 年以后的记录，对早几年的合约有轻微前视；"行业 6 类"是我们以前的归并，不是官方分类（证监会门类另报）。</li>
<li>细节：两向自助法重抽股票时没有按 711 只 / 另外 249 只分层；同一只股票同一个月有两份合约的（1,422 份，"近 1 年"那批跟其余月份起息在同一个月），置换时整条标签按一份记，其中 26 对的市值档不同。影响很小。</li>
</ul>
"""))


# ─────────────────────────── 附录 A：判定都过的全部方法 ───────────────────────────
def appendix(p, part, methods):
    rows = []
    for m in methods:
        r = [short(m) + flag(p, m)]
        for dim in ("市值", "板块", "行业 6 类"):
            r += [g(sval(p, dim, m, x)) for x in DIMS[dim]] + [qf(q(p, dim, m))]
        rows.append(r)
    head = ["方法"] + [f"市值 {x}" for x in DIMS["市值"]] + ["q"] + list(DIMS["板块"]) + ["q"] + DIMS["行业 6 类"] + ["q"]
    w = [135] + [34] * 3 + [34] + [34] * 2 + [34] + [36] * 6 + [34]
    return f"""
<h2>附录 A{part}：{p}，报告里判定都过的方法，各组得分差</h2>
{table(head, rows, cls="wide small", text_cols=1, widths=w)}
<p class="note">得分差 = 均值 − 1.5 × 标准差比每日对冲（只在收盘），同一组内算，bp / 份；q = 按股票整体置换、BH 校正以后。全部方法（雪球 {NM['雪球']} 个、call {NM['call']} 个，含判定没过的）、各组的均值差、比基准好的占比和两向自助法的区间在 outputs/stocks/grid711/p3/final_split186/split_*_two_way_b12.csv。† ‡ 同前。</p>
"""


SEC.append(("appA1", appendix("雪球", "1", PASS["雪球"])))
half = (len(PASS["call"]) + 1) // 2
SEC.append(("appA2", appendix("call", "2", PASS["call"][:half])))
SEC.append(("appA3", appendix("call", "3", PASS["call"][half:])))

rb = []
for p in PRODS:
    for dim in ("市值", "行业 6 类", "板块", "证监会门类"):
        rb.append([p if dim == "市值" else "", dim, f"{n_sig(p, dim)}", f"{n_sig(p, dim, stat='d_mean')}"] + [f"{n_sig(p, dim, kind='boot', b=b)}" for b in (6, 12, 24)] +
                  [f"{n_sig(p, dim, stat='d_mean', kind='boot', b=b)}" for b in (6, 12, 24)])
vb = lambda p, dim: " / ".join(str(n_sig(p, dim, stat="d_mean", kind="boot", b=b)) for b in (6, 12, 24))
SEC.append(("appB", f"""
<h2>附录 B：稳健性和数据说明</h2>
<h3>显著（q &lt; 0.05）的方法数（判定都过的方法：雪球 {len(PASS['雪球'])} 个、call {len(PASS['call'])} 个）</h3>
{table(["产品", "分法", "置换：得分差", "置换：均值差", "两向 块长 6：得分差", "块长 12", "块长 24", "两向 块长 6：均值差", "块长 12", "块长 24"], rb, cls="wide", text_cols=2, widths=[40, 65, 62, 62, 80, 50, 50, 80, 50, 50])}
<p class="note">两向自助法的平均块长（起息月）换成 6、24 个月：得分差显著的个数基本不变；均值差在雪球上随块长变（板块 {vb("雪球", "板块")}、市值 {vb("雪球", "市值")}，依次是块长 6 / 12 / 24）。置换检验不分块（每只股票整条标签一起换）。</p>
<h3>数据和做法</h3>
<ul>
<li>合约、逐份损益：两份每 30 分钟版报告的数据（outputs/stocks/grid711/p3/final_report30、final_report30c 的 pnl.npz、contracts.csv）；前沿的公式带网格读第 178b 步存的逐份损益，跟报告的基准逐份对上（差 &lt; 0.001bp）。</li>
<li>起息日：第 148b 步、第 180 步存的逐日数据的第一天，两个产品逐份相同。存续期涨跌停天数按各产品 contracts.csv 里自己的结束日算。</li>
<li>代码：src/final_split186.py（labels、placebo、perm、split、tables、consistency）、report/split186_figs.py、report/build_split186.py；研究日志第 186 步（登记、对登记的修改、结果、独立核对后的更正）。</li>
<li>重抽样：平稳自助法的下标用 src/call_spa.stationary_idx（第 152 步多重检验用的同一个函数）。正式检验重抽、置换各 2,000 次；安慰剂见第 §PG[test]§ 页。</li>
<li>独立核对（11-14，另起子任务、只读）：独立重算了 1,378 个格子，跟 PDF、csv 全部对上；置换检验、两向自助法另写实现，Q、p 值在随机误差以内。查出并已改：call 的涨跌停天数误用了雪球的存续期；登记的方向一致检查没做；几处说法过头；另外 249 只里 4 只制造业（"其他制造业""金属制品、机械和设备修理业"）被归成了"其他"门类。</li>
<li>没做的：按组另定规则；多元回归分开市值、行业、板块；按组的整本账。</li>
</ul>
"""))

# 页码：一节一页（排完检查没有溢出）
PG = {k: i + 1 for i, (k, _) in enumerate(SEC)}
sections = []
for k, h in SEC:
    for kk, v in PG.items():
        h = h.replace(f"§PG[{kk}]§", str(v))
    assert "§PG[" not in h, k
    sections.append(h)


# ─────────────────────────── 排版 ───────────────────────────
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


sections = [s.replace("−", "-") for s in sections]                        # Hiragino 没有 U+2212
SUBDIR = Path(tempfile.gettempdir()) / "split186_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT = "对冲的好处按市值、行业、板块拆开 · 每 30 分钟可以对冲 · 默认成本口径 = 手续费 + 冲击（Y = 0.2） · 只跟每日对冲比 · 研究日志第 186 步"
chars = "".join(sorted(set("".join(sections) + FOOT + "0123456789+-.,%（）()/ ")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
arch = pymupdf.Archive(str(FIG))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "split186_tmp.pdf"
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
if overflow:
    raise RuntimeError(f"有节排不下一页，页码引用会错：{overflow}")
doc = pymupdf.open(str(tmp))
font = pymupdf.Font(fontfile=str(SUBDIR / "zh-regular.ttf"))
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((34, PAGE.height - 14), FOOT, font=font, fontsize=7.5)
    tw.append((PAGE.width - 60, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "split186_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "overflow sections:", overflow, f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
