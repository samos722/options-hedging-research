"""第 189 步的单独报告：波动率和手续费（每 30 分钟口径，雪球 + call）。用户 11-15："那就在30分钟口径下补做这一章"。
数字读 outputs/stocks/grid711/p3/final_volfee189/（python -m src.final_volfee189 leland / engine / terciles），图读 outputs/report_volfee189/figs（report/volfee189_figs.py）。
只跟每日对冲（只在收盘）比，不做方法之间的比较。
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_volfee189
页面上的负号用 ASCII "-"（Hiragino 没有 U+2212）。
"""
import json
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
D = P3 / "final_volfee189"
FIG = ROOT / "outputs" / "report_volfee189" / "figs"
OUTFILE = ROOT / "report" / "exports" / "波动率和手续费_每30分钟.pdf"
BASE = "每日 delta（基准）｜收盘"
D30 = "每 30 分钟调到 delta｜每 30 分钟"
PRODS = ("雪球", "call")
TAG = {"雪球": "sb", "call": "call"}
GRPS = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
RULE = {"雪球": [D30, "WW γ100｜每 30 分钟", "WW γ1000｜收盘"], "call": [D30, "WW γ1000｜每 30 分钟", "WW γ1000｜收盘"]}
FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"

L = pd.read_csv(D / "leland.csv")
V = pd.read_csv(D / "volupd.csv")
FV = pd.read_csv(D / "fee_by_vol.csv")
T1 = pd.read_csv(D / "tercile.csv")
T2 = pd.read_csv(D / "tercile_test.csv")
T3 = pd.read_csv(D / "tercile_consistency.csv")
CK = pd.read_csv(D / "check_leland.csv")
CE = pd.read_csv(D / "check_engine.csv")
K = pd.read_parquet(D / "contracts_leland.parquet")
VS = pd.read_csv(P3 / "final_nn179" / "varshare.csv")
VSI = json.load(open(P3 / "final_nn179" / "varshare_info.json"))
W = VS.w.values / VS.w.sum() * VSI["sum_seg_over_cc"]
SUMSQ = float(np.sqrt(W).sum())
SUMSQ_N = float(np.sqrt(VS.w.values / VS.w.sum()).sum())


def g(v, nd=0, sign=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{float(v):+.{nd}f}" if sign else f"{float(v):.{nd}f}"
    return "0" if float(s) == 0 else s


def f(v, nd=0):
    return g(v, nd, False)


def short(m):
    return m.replace("｜每 30 分钟", "（每 30 分钟）").replace("｜收盘", "（只在收盘）").replace("每 30 分钟调到 delta（每 30 分钟）", "每 30 分钟都调到 delta")


def lrow(p, grp="四组合起来"):
    return L[(L["prod"] == p) & (L.group == grp)].iloc[0]


def vrow(p, grp="四组合起来"):
    return V[(V["prod"] == p) & (V.group == grp)].iloc[0]


def trow(p, terc, rule=BASE, grp="四组合起来"):
    return T1[(T1["prod"] == p) & (T1.terc == terc) & (T1.rule == rule) & (T1.group == grp)].iloc[0]


def tt(p, rule, what, stat):
    return T2[(T2["prod"] == p) & (T2.rule == rule) & (T2.what == what) & (T2.stat == stat)].iloc[0]


def cons(p, rule, stat):
    return int(T3[(T3["prod"] == p) & (T3.rule == rule) & (T3.stat == stat)].iloc[0].n_pos)


def hl(p, rule, what, stat, nd=1):
    r = tt(p, rule, what, stat)
    return f"{g(r.high_minus_low, nd)}，区间 [{g(r.lo, nd)}, {g(r.hi, nd)}]"


def same_dir(p, rule, what, stat):
    """四组里，各组自己的"高档 − 低档"跟四组合起来的同号的组数。"""
    st3 = {"d_sd": "d_sd", "d_score": "d_score", "d_mean": "d_mean"}[stat] if what == "得分差" else ("d_fee" if what == "手续费差" else "d_imp")
    r3 = T3[(T3["prod"] == p) & (T3.rule == rule) & (T3.stat == st3)].iloc[0]
    pooled = tt(p, rule, what, stat).high_minus_low
    return int(sum(np.sign(r3[gg]) == np.sign(pooled) for gg in GRPS))


def fv1(p, col, dec):
    return FV[(FV["prod"] == p) & (FV.decile == dec)][col].iloc[0]


def sdshare(p, rule):
    """得分差的高 − 低里，标准差那部分（−1.5 × 标准差差的高 − 低）占多少。"""
    return -1.5 * tt(p, rule, "得分差", "d_sd").high_minus_low / tt(p, rule, "得分差", "d_score").high_minus_low


def costhl(p, rule):
    """手续费 + 冲击之差的高 − 低（正 = 高档多付）。"""
    return tt(p, rule, "手续费差", "d_mean").high_minus_low + tt(p, rule, "冲击差", "d_mean").high_minus_low


def fvr(p, col):
    x = FV[FV["prod"] == p][col]
    return x.min(), x.max()


CSS = open(ROOT / "report" / "build_call_report.py", encoding="utf-8").read().split('CSS = f"""')[1].split('"""')[0].replace("{{", "{").replace("}}", "}") \
    .replace("{F_REG}", F_REG).replace("{F_BOLD}", F_BOLD)


def table(head, body, cls="", hl_=None, text_cols=1, widths=None):
    h = "".join(f'<th style="width: {w}px">{c}</th>' if w else f"<th>{c}</th>" for c, w in zip(head, widths or [None] * len(head)))
    out = []
    for i, r in enumerate(body):
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        c_ = hl_(i, r) if hl_ else ""
        out.append(f'<tr class="{c_}">{tds}</tr>' if c_ else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def img(name, width):
    return f'<img src="{name}" style="width: {width}px"/>'


SEC = []
NC = int(lrow("雪球").n)
ls, lc = lrow("雪球"), lrow("call")
vs_, vc_ = vrow("雪球"), vrow("call")
WWI = {"雪球": "WW γ100｜每 30 分钟", "call": "WW γ1000｜每 30 分钟"}
WWC = "WW γ1000｜收盘"

# ─────────────────────────── 第 1 页：总结 ───────────────────────────
b_sd = {p: [trow(p, t).sd for t in "低中高"] for p in PRODS}
ds = lambda p, r: " / ".join(g(trow(p, t, r).d_score, 1) for t in "低中高")
SEC.append(("sum", f"""
<h1>波动率和手续费：每 30 分钟可以对冲时，两者是什么关系</h1>
<p class="sub">卖出个股雪球、卖出 1 年平值 call · 每 30 分钟可以对冲 · 默认成本口径 = 手续费 + 冲击 · "2021 年以后"四组，各 {NC:,} 份合约 · 只描述，不改规则</p>
<div class="box"><p><b>问的是什么</b>：每次调仓都要付手续费，而调仓是因为 delta 变了；delta 变多少，取决于 gamma 和股价动了多少，股价动多少又取决于波动率。所以波动率和手续费是连在一起的。这份报告回答三个问题：(1) 手续费到底由什么决定，波动高是不是手续费就多；(2) 对冲用的 vol 每天更新，要多付多少手续费；(3) 每 30 分钟检查一次比只在收盘多付的成本、换回的风险，跟波动高低有没有关系。</p></div>
<ul>
<li><b>手续费基本能用 Leland 的公式算出来</b>（第 §PG[leland]§–§PG[lfig]§ 页）：逐份合约的实际手续费跟公式的对数相关，雪球 {f(ls.corr_log_c, 2)}（只在收盘）/ {f(ls.corr_log30, 2)}（每 30 分钟），call {f(lc.corr_log_c, 2)} / {f(lc.corr_log30, 2)}；水平上实际是公式的 {f(min(ls.ratio30, lc.ratio30), 2)}–{f(max(ls.ratio_c, lc.ratio_c), 2)} 倍。</li>
<li><b>手续费几乎不随波动高低变</b>（第 §PG[byvol]§ 页）：按起息时的 vol 分十档，只在收盘时雪球每份 {f(fvr('雪球', 'fee_c')[0])}–{f(fvr('雪球', 'fee_c')[1])}bp、call {f(fvr('call', 'fee_c')[0])}–{f(fvr('call', 'fee_c')[1])}bp。原因在公式里：波动高时股价动得多，但 gamma 按比例变小，两者乘起来差不多不变。每 30 分钟时略随 vol 下降（雪球第 1 档 {f(fv1('雪球', 'fee30', 1))} → 第 10 档 {f(fv1('雪球', 'fee30', 10))}，最高 {f(fvr('雪球', 'fee30')[1])} 在第 2 档；call {f(fv1('call', 'fee30', 1))} → {f(fv1('call', 'fee30', 10))}），跟"起息 vol 低的合约后来实际波动偏高、起息 vol 高的偏低"同方向。</li>
<li><b>每 30 分钟检查，手续费变成约 {f(ls.mult_act, 1)} 倍</b>（雪球 {f(ls.mult_act, 2)}、call {f(lc.mult_act, 2)}），公式说是 {f(ls.mult_pred, 2)} 倍；十档里都在 {f(min(fvr('雪球', 'mult_act')[0], fvr('call', 'mult_act')[0]), 1)}–{f(max(fvr('雪球', 'mult_act')[1], fvr('call', 'mult_act')[1]), 1)} 倍，跟波动高低关系不大。</li>
<li><b>vol 每天更新多付的手续费不到 1bp</b>（第 §PG[volupd]§ 页）：只在收盘时雪球 {f(vs_.feevol_c, 2)}、call {f(vc_.feevol_c, 2)}bp / 份；每 30 分钟时 {f(vs_.feevol_30, 2)} / {f(vc_.feevol_30, 2)}bp（收盘那一笔里 vol 部分占得更多，但仍然很小）。</li>
<li><b>波动改变的是风险，以及多查几次值不值</b>（第 §PG[tbase]§–§PG[tsb]§ 页）：按起息 vol 在每个起息月内分低 / 中 / 高三档，雪球每日对冲的标准差 {" / ".join(f(x) for x in b_sd["雪球"])}bp，手续费三档都是约 {f(trow('雪球', '中').fee)}bp。比每日对冲的得分差，高档改善得更多：每 30 分钟都调到 delta {ds("雪球", D30)}（高 − 低 {hl("雪球", D30, "得分差", "d_score")}），WW γ100（每 30 分钟）{ds("雪球", WWI["雪球"])}（高 − 低 {hl("雪球", WWI["雪球"], "得分差", "d_score")}），四组都是高档更好。高 − 低里 {f(sdshare("雪球", D30) * 100)}% / {f(sdshare("雪球", WWI["雪球"]) * 100)}% 来自标准差降得多（方向四组一致，但单看标准差，区间含 0），其余来自均值；均值那部分大多不是成本（成本的高 − 低只有 {g(costhl('雪球', D30), 1)} / {g(costhl('雪球', WWI['雪球']), 1)}bp）。只在收盘的 WW γ1000 没有这个规律。</li>
<li><b>call 上看不到这个规律</b>（第 §PG[tcall]§ 页）：每 30 分钟检查三档都大幅降标准差、提高得分（WW γ1000（每 30 分钟）{ds("call", WWI["call"])}），但高 − 低的区间都含 0，方向还跟预期相反。原因没查。</li>
</ul>
<div class="box"><p><b>合起来</b>：手续费由"gamma × 股价变动"决定，按名义本金算几乎不随波动水平变，vol 每天更新也几乎不多花钱。波动水平改变的是风险：雪球上波动越高，每日对冲的标准差越大，每 30 分钟检查带来的得分改善也越多（大约一半来自标准差、一半来自均值），而多付的手续费差不多，所以盘中检查的好处集中在中、高波动的合约上。call 上看不出这个规律。这是描述，不按波动另定规则。</p></div>
<p class="note">页码：§PG[how]§ 公式和假设 · §PG[leland]§–§PG[byvol]§ 手续费从哪来 · §PG[volupd]§ vol 每天更新 · §PG[tbase]§–§PG[frcall]§ 按起息 vol 分档 · §PG[read]§ 怎么读、局限 · §PG[app]§ 数据和自查</p>
"""))

# ─────────────────────────── 第 2 页：公式和假设 ───────────────────────────
seg = "、".join(f"{s} {f(w_ * 100, 1)}%" for s, w_ in zip(VS.segment, W))
SEC.append(("how", f"""
<h2>一、问题、公式和假设</h2>
<h3>调仓为什么要花钱</h3>
<p>对冲的持股 = delta。delta 变了就要调仓，每调一次付一次手续费（买万 2、卖万 7）。delta 变有两个原因：</p>
<ol>
<li><b>股价动了</b>：delta 变多少 ≈ Γ × 股价变动（Γ = gamma，delta 对股价的斜率）；股价一段时间动多少，由波动率 σ 决定。</li>
<li><b>对冲用的 vol 更新了</b>：vol 每天收盘按历史波动重算（各期限历史波动的加权平均），股价不动 delta 也会跟着变。盘中检查用昨天的 vol，所以这部分只出现在收盘那一笔。</li>
</ol>
<h3>三个公式</h3>
<ul>
<li><b>手续费（Leland 1985，据 Chen 2010 第 3.1 节转述）</b>：股价一步的变动近似正态时，一步的期望手续费 ≈ λ̄ × |Γ| × S² × σ × √(Δt) × √(2/π)，占名义本金。λ̄ = 买卖平均费率万 4.5（买卖成交额大约各占一半）。<b>波动和手续费的直接关系就在这里</b>：σ 越高股价动得越多，但平值附近 Γ ≈ φ(d₁) / (S σ √T) 跟 σ 成反比，σ·Γ 几乎不变，所以按名义本金算，手续费几乎不随波动水平变。</li>
<li><b>检查频率</b>：一天查 n 次、每次都调到 delta，手续费 ∝ Σ√(各段方差占一天的比例)。各段一样长时是 √n（一天 9 段就是 3 倍）。A 股隔夜和开盘那半小时占的方差多：{seg}（各段方差之和是收盘到收盘方差的 {f(VSI["sum_seg_over_cc"], 3)} 倍），Σ√份额 = {SUMSQ_N:.2f}，乘 √{f(VSI['sum_seg_over_cc'], 3)} 得 {f(SUMSQ, 2)} 倍。</li>
<li><b>离散调仓的风险</b>（Kamal–Derman 1999 式 (1)）：到期前一共调 N 次，对冲误差的标准差 ≈ √(π/4) × vega × σ / √N；平值附近 vega ≈ S√T·φ(d₁) 几乎不随 σ 变，所以标准差 ∝ σ / √N。<b>波动越高，调得不够勤的代价越大</b>；调仓次数翻 4 倍，误差才减半。</li>
</ul>
<h3>事先写的预期（看结果之前）</h3>
<ol>
<li>手续费几乎不随起息 vol 变。</li>
<li>冲击随 vol 升（冲击模型里两段都乘日波动：小单跟成交占比成线性，大单跟成交占比的平方根成正比）。</li>
<li>每 30 分钟检查比只在收盘降的标准差，高 vol 的合约更多。</li>
<li>每 30 分钟 ÷ 只在收盘的手续费之比，实际会小于公式的 {f(SUMSQ, 2)}：日内、隔夜收益厚尾，|股价变动| 的平均比正态小；delta 顶在 2 倍上限时目标不动。</li>
</ol>
<p class="note">样本：两份每 30 分钟版报告的"2021 年以后"四组（711 只 1 月、7 月起息，另外 249 只 1 月起息，711 只其余月份），每个产品 {NC:,} 份。第 1、2 部分只算手续费、截 2 倍上限，不加涨跌停和"最多 7 天不调"（为了跟公式比）；第 3 部分是默认成本口径（手续费 + 冲击、涨跌停买卖限制、7 天规则），跟两份报告一样。</p>
"""))

# ─────────────────────────── 第 3 页：Leland 表 ───────────────────────────
rows = []
for p in PRODS:
    for grp in GRPS + ["四组合起来"]:
        r = lrow(p, grp)
        rows.append([p if grp == GRPS[0] else "", grp, f"{int(r.n):,}", f(r.fee_c, 1), f(r.pred_c, 1), f(r.ratio_c, 2), f(r.corr_log_c, 2),
                     f(r.fee30, 1), f(r.pred30, 1), f(r.ratio30, 2), f(r.corr_log30, 2), f(r.mult_act, 2), f(r.mult_pred, 2)])
SEC.append(("leland", f"""
<h2>二、手续费从哪来：实际 vs Leland 公式</h2>
<p>两条"每次检查都调到 delta"的规则：只在收盘（每天一步）、每 30 分钟（每天 9 步）。每份合约把每一步的实际手续费、公式预测的手续费各自加起来（bp / 份，不含起息、结束当天和雪球敲入当天）。</p>
{table(["产品", "组", "份数", "收盘：实际", "公式", "实际 ÷ 公式", "对数相关", "30 分钟：实际", "公式", "实际 ÷ 公式", "对数相关", "30 分钟 ÷ 收盘：实际", "公式"], rows,
       cls="wide small", text_cols=2, hl_=lambda i, r: "tot" if r[1] == "四组合起来" else "", widths=[34, 98, 40, 44, 38, 48, 44, 50, 38, 48, 44, 62, 36])}
<ul>
<li><b>逐份合约对得上</b>：对数相关 {f(min(ls.corr_log_c, lc.corr_log_c), 2)}–{f(max(ls.corr_log30, lc.corr_log30), 2)}，分开四组最低也有 {f(L.corr_log_c.min(), 2)}。手续费的高低几乎全部由 Γ、S、σ 和调仓间隔决定。</li>
<li><b>水平上实际比公式少 {f((1 - max(ls.ratio_c, lc.ratio_c)) * 100)}%–{f((1 - min(ls.ratio30, lc.ratio30)) * 100)}%</b>：只在收盘时雪球 {f(ls.ratio_c, 2)}、call {f(lc.ratio_c, 2)}；每 30 分钟 {f(ls.ratio30, 2)} / {f(lc.ratio30, 2)}，偏得更多。没有拆原因；让实际变少的可能来源：|股价变动| 比正态小（厚尾，短间隔更明显）；delta 顶在 2 倍上限上时目标不动（只雪球）；定价用的 σ 跟实际波动不一样（第 §PG[byvol]§ 页）。反方向还有一项：实际成交里含时间衰减、（收盘那一步）vol 更新带来的调仓，公式里没有。</li>
<li><b>每 30 分钟检查让手续费变成 {f(ls.mult_act, 2)}（雪球）/ {f(lc.mult_act, 2)}（call）倍</b>，比公式少约一成（预期 4）。公式的倍数怎么来：各段一样长时是 √9 = 3；A 股的方差集中在隔夜和开盘半小时，Σ√份额只有 {SUMSQ_N:.2f}；各段方差之和又比一天的多 {f((VSI['sum_seg_over_cc'] - 1) * 100, 1)}%，乘回来是 {SUMSQ:.2f}（逐步加总的公式值之比是 {f(ls.mult_pred, 2)}，因为各段的 Γ、S 不完全一样）。所以方差分布不均只让倍数小了一点，大头是实际比公式再少的那一成（{f(ls.mult_pred, 2)} → {f(ls.mult_act, 2)}），即厚尾等"实际跟公式的差"。两个产品几乎一样，说明倍数主要由股价日内收益的特征决定。</li>
<li>雪球敲入当天单列：只在收盘 {f(ls.fee_c_ki, 2)}、每 30 分钟 {f(ls.fee30_ki, 2)}bp / 份，很小。</li>
</ul>
<p class="note">公式里的 Γ 是每一步开始时的 gamma（从存下来的 WW 半宽反推：半宽 = (1.5 × 万 7 × S × Γ² / 1000)^(1/3)），σ 是这一步用的对冲 vol（盘中用昨天的）。call 上反推的 Γ 跟 BS 公式现算的相对差中位数 {CK[CK['prod'] == 'call'].chk_gam_rel_med.max():.0e}。</p>
"""))

SEC.append(("lfig", f"""
<h2>二（续）：逐份合约，实际手续费 vs 公式</h2>
{img("leland_scatter.png", 530)}
<p class="note">每个格子是一组合约（颜色越深合约越多，对数刻度）；虚线 = 实际等于公式。雪球的点分成两团：左下是很快敲出、存续短的合约，右上是存续长的。偏在虚线下方 = 实际比公式少。</p>
"""))

# ─────────────────────────── 第 5 页：按 vol 十档 ───────────────────────────
k = K.copy()
rows = []
for p in PRODS:
    P = k[(k["prod"] == p) & (k.pred30 > 0.05) & (k.fee30 > 0.05)].copy()
    P["dec"] = pd.qcut(P.sigma0.rank(method="first"), 10, labels=False)
    for dd, x in P.groupby("dec"):
        if dd in (0, 4, 9):
            rows.append([p if dd == 0 else "", f"第 {dd + 1} 档", f((x.sigma0.median()) * 100, 0) + "%", f((x.rv.median()) * 100, 0) + "%", f((x.rv / x.sigma0).median(), 2),
                         f(x.fee_c.sum() / x.pred_c.sum(), 2), f(x.fee30.sum() / x.pred30.sum(), 2)])
    cc = np.corrcoef(np.log(P.rv / P.sigma0), np.log(P.fee30 / P.pred30))[0, 1]
    rows.append(["", "逐份相关", "", "", "", "", f"{cc:.2f}"])
SEC.append(("byvol", f"""
<h2>二（续二）：按起息时的 vol 分十档</h2>
<table class="wide"><tr><td class="lay" style="width: 440px">{img("fee_by_vol.png", 435)}</td>
<td class="lay" style="padding-left: 8px; font-size: 8.4px">
<ul>
<li><b>只在收盘</b>：雪球 {f(fvr('雪球', 'fee_c')[0], 1)}–{f(fvr('雪球', 'fee_c')[1], 1)}bp、call {f(fvr('call', 'fee_c')[0], 1)}–{f(fvr('call', 'fee_c')[1], 1)}bp，从 vol 约 24% 到 69%，几乎是平的（预期 1）。</li>
<li><b>每 30 分钟</b>：雪球第 1 档 {f(fv1('雪球', 'fee30', 1))} → 第 10 档 {f(fv1('雪球', 'fee30', 10))}（最高 {f(fvr('雪球', 'fee30')[1])} 在第 2 档）、call {f(fv1('call', 'fee30', 1))} → {f(fv1('call', 'fee30', 10))}，随 vol 略降；公式基本是平的。</li>
<li><b>略降的方向跟"实际波动 ÷ 起息 vol"一致</b>（看了结果以后加的对照，只描述）：起息 vol 低的合约后来的实际波动偏高，高的偏低（下表）。公式用的是定价 vol，实际成交跟着实际波动走，所以低 vol 档的实际 ÷ 公式更高。逐份看，log(实际波动 ÷ 起息 vol) 跟 log(实际 ÷ 公式) 的相关见表末行。</li>
<li><b>倍数</b>（下排）：十档都在 {f(min(fvr('雪球', 'mult_act')[0], fvr('call', 'mult_act')[0]), 2)}–{f(max(fvr('雪球', 'mult_act')[1], fvr('call', 'mult_act')[1]), 2)} 倍，低 vol 档略高。</li>
</ul>
</td></tr></table>
{table(["产品", "起息 vol 档", "起息 vol 中位数", "实际波动中位数", "实际 ÷ 起息（中位数）", "只在收盘：实际 ÷ 公式", "每 30 分钟：实际 ÷ 公式"], rows, cls="wide small", text_cols=2, widths=[40, 70, 90, 90, 110, 120, 120])}
<p class="note">十档按两个产品各自全部 {NC:,} 份合约的起息 vol 分；起息 vol = 起息日的定价 vol，实际波动 = 存续期内日收益的年化标准差。</p>
"""))

# ─────────────────────────── 第 6 页：vol 更新 ───────────────────────────
rows = []
for p in PRODS:
    for grp in GRPS + ["四组合起来"]:
        r = vrow(p, grp)
        rows.append([p if grp == GRPS[0] else "", grp, f"{int(r.n):,}", f(r.feevol_c, 2), f(r.share_vol_c * 100, 0) + "%", f(r.opp_c * 100, 0) + "%",
                     f(r.feevol_30, 2), f(r.share_vol_30 * 100, 0) + "%", f(r.opp_30 * 100, 0) + "%"])
SEC.append(("volupd", f"""
<h2>三、对冲用的 vol 每天更新，多付多少手续费</h2>
<p>收盘那一步把目标拆成两块：<b>vol 部分</b> = δ(今天的股价、今天的期限、今天的 vol) − δ(今天的股价、今天的期限、昨天的 vol)；其余是股价和时间带来的。"vol 部分多付的手续费" = 实际那一笔的手续费 − 去掉 vol 部分以后那一笔的手续费。收盘前的持仓：只在收盘是昨天收盘的目标，每 30 分钟是 14:30 那个检查点的目标。这一部分的合计含雪球敲入当天（第二节不含）。</p>
{table(["产品", "组", "份数", "收盘：vol 多付（bp / 份）", "vol 部分占这一笔", "跟股价部分反向", "30 分钟：vol 多付", "vol 部分占这一笔", "跟股价部分反向"], rows,
       cls="wide small", text_cols=2, hl_=lambda i, r: "tot" if r[1] == "四组合起来" else "", widths=[34, 98, 40, 90, 70, 70, 78, 70, 70])}
<ul>
<li><b>只在收盘</b>：每份多付 {f(vs_.feevol_c, 2)}bp（雪球）、{f(vc_.feevol_c, 2)}bp（call）。vol 部分只占收盘那一笔变动的 {f(vs_.share_vol_c * 100, 0)}% / {f(vc_.share_vol_c * 100, 0)}%，而且 {f(vs_.opp_c * 100, 0)}% 的天跟股价带来的变动方向相反，互相抵掉。</li>
<li><b>每 30 分钟</b>：{f(vs_.feevol_30, 2)} / {f(vc_.feevol_30, 2)}bp。收盘前已经在 14:30 调过一次，收盘那一笔里股价部分只剩最后半小时，vol 部分占到 {f(vs_.share_vol_30 * 100, 0)}% / {f(vc_.share_vol_30 * 100, 0)}%，多付的也多了几倍，但跟每份 {f(ls.fee30)}–{f(lc.fee30)}bp 的手续费比仍然很小。</li>
<li>所以"vol 每天更新"本身不是手续费的来源；手续费几乎全部来自股价变动 × gamma。</li>
</ul>
"""))

# ─────────────────────────── 第 7 页：分档设定和基准 ───────────────────────────
rows = []
for p in PRODS:
    for t in "低中高":
        r = trow(p, t)
        rows.append([p if t == "低" else "", t, f"{int(r.n):,}", f(r.sigma0 * 100, 0) + "%", f(r.rv * 100, 0) + "%", f"{f(r.size_小 * 100, 0)} / {f(r.size_中 * 100, 0)} / {f(r.size_大 * 100, 0)}",
                     g(r["mean"], 1), f(r.sd), f(r.fee, 1), f(r.imp, 1)])
bt = lambda p, what, stat="mean": tt(p, BASE, what, stat)
rows2 = []
for p in PRODS:
    for lab, what, stat in (("手续费", "基准的手续费", "mean"), ("冲击", "基准的冲击", "mean"), ("标准差", "基准的损益", "sd"), ("均值", "基准的损益", "mean")):
        r = bt(p, what, stat)
        rows2.append([p if lab == "手续费" else "", lab, f(r.low, 1), f(r.mid, 1), f(r.high, 1), g(r.high_minus_low, 1), f"[{g(r.lo, 1)}, {g(r.hi, 1)}]"])
SEC.append(("tbase", f"""
<h2>四、按起息 vol 分三档：怎么分、每日对冲本身怎样</h2>
<p>每份合约按起息时的定价 vol，在<b>同一个起息月里</b>分成低 / 中 / 高三档（避开"某几年整体 vol 高"）。两个产品用同样的股票和起息日，分档一样。下表是基准（每日对冲，只在收盘）在各档的样子（默认成本口径，bp / 份）。</p>
{table(["产品", "档", "份数", "起息 vol 中位数", "实际波动中位数", "小 / 中 / 大盘（%）", "均值", "标准差", "手续费", "冲击"], rows, cls="wide small", text_cols=2,
       widths=[34, 26, 46, 70, 70, 90, 54, 50, 50, 46])}
<h3>高档 − 低档（两向自助法 95% 区间：起息月 × 股票，2,000 次）</h3>
{table(["产品", "基准的", "低", "中", "高", "高 − 低", "95% 区间"], rows2, cls="small", text_cols=2, widths=[34, 50, 50, 50, 50, 54, 100])}
<ul>
<li><b>手续费三档一样</b>（预期 1 成立）。<b>冲击也一样</b>，预期 2 不成立。看了结果以后查的一个粗略解释：高 vol 的股票成交额也大（冲击用的 20 日均成交额每天更新；起息日那一天的中位数，雪球高档约 3.95 亿元、低档约 1.16 亿元），冲击公式里日波动变大、成交占比变小，大致抵掉。冲击模型是分段的（小单跟成交占比成线性、大单跟平方根），没有拆。</li>
<li><b>雪球的风险随 vol 明显上升</b>：标准差 {f(trow('雪球', '低').sd)} → {f(trow('雪球', '高').sd)}bp。call 的标准差三档差不多，均值却差得很多（低档 {g(trow('call', '低')['mean'])}、高档 {g(trow('call', '高')['mean'])}）：卖出 call 是 short gamma，实际波动低于定价 vol 时赚；起息 vol 低的那档后来实际波动偏高（{f(trow('call', '低').rv * 100, 0)}% 对 {f(trow('call', '低').sigma0 * 100, 0)}%），所以亏得多。</li>
<li>高 vol 档小盘股多一些（{f(trow('雪球', '高').size_小 * 100, 0)}% 对低档 {f(trow('雪球', '低').size_小 * 100, 0)}%），但三档都有大量大、中、小盘，不是"按市值分"换了个名字。</li>
</ul>
"""))


# ─────────────────────────── 第 8、9 页：各档 vs 基准 ───────────────────────────
def terc_page(p):
    rows = []
    for r in RULE[p]:
        for lab, what, stat in (("标准差之差", "得分差", "d_sd"), ("均值之差", "得分差", "d_mean"), ("手续费之差", "手续费差", "d_mean"), ("冲击之差", "冲击差", "d_mean"), ("得分差", "得分差", "d_score")):
            x = tt(p, r, what, stat)
            cst = {"d_sd": "d_sd", "d_score": "d_score"}.get(stat, "d_fee" if what == "手续费差" else "d_imp")
            rows.append([short(r) if lab == "标准差之差" else "", lab, g(x.low, 1), g(x.mid, 1), g(x.high, 1), g(x.high_minus_low, 1), f"[{g(x.lo, 1)}, {g(x.hi, 1)}]",
                         f"{same_dir(p, r, what, stat)} / 4"])
    return rows


SB_D30, SB_I = tt("雪球", D30, "得分差", "d_sd"), tt("雪球", WWI["雪球"], "得分差", "d_sd")
SEC.append(("tsb", f"""
<h2>五、雪球：三档里，每条规则比每日对冲（只在收盘）差多少</h2>
{img("terc_sb.png", 760)}
{table(["规则", "比每日对冲", "低", "中", "高", "高 − 低", "95% 区间", "四组里同方向"], terc_page("雪球"), cls="wide small", text_cols=2,
       widths=[150, 64, 44, 44, 44, 50, 96, 66])}
<ul style="font-size: 8.3px">
<li><b>每 30 分钟检查带来的得分改善，高档更多</b>（预期 3）：每 30 分钟都调到 delta 的得分差从低档 {g(tt('雪球', D30, '得分差', 'd_score').low, 1)} 到高档 {g(tt('雪球', D30, '得分差', 'd_score').high, 1)}，高 − 低的区间不含 0，四组都是高档更好。拆开看：标准差降 {g(-SB_D30.low, 1, False)} / {g(-SB_D30.mid, 1, False)} / {g(-SB_D30.high, 1, False)}bp，四组都是高档降得多，但单看标准差，高 − 低的区间含 0；均值差高 − 低 {hl('雪球', D30, '得分差', 'd_mean')}；多付的手续费三档差不多（{f(tt('雪球', D30, '手续费差', 'd_mean').low)} / {f(tt('雪球', D30, '手续费差', 'd_mean').mid)} / {f(tt('雪球', D30, '手续费差', 'd_mean').high)}），高档还略少。得分差的高 − 低里约 {f(sdshare('雪球', D30) * 100)}% 来自标准差、其余来自均值；均值差里高档少付的成本占 {f(-costhl('雪球', D30), 1)}bp，其余的来源没拆。</li>
<li><b>WW γ100（每 30 分钟）的好处几乎都在中、高档</b>：得分差 {ds("雪球", WWI["雪球"])}，低档跟每日对冲差不多；高 − 低里约一半来自均值（{hl('雪球', WWI['雪球'], '得分差', 'd_mean')}），一半来自标准差（区间含 0）；它的手续费跟每日对冲接近。</li>
<li><b>WW γ1000（只在收盘）三档差不多</b>：它主要是省手续费（三档都省约 {f(-tt('雪球', WWC, '手续费差', 'd_mean').mid)}bp），标准差三档都略升，跟 vol 关系不大。</li>
</ul>
"""))
SEC.append(("tcall", f"""
<h2>五（续）：call：三档里，每条规则比每日对冲（只在收盘）差多少</h2>
{img("terc_call.png", 760)}
{table(["规则", "比每日对冲", "低", "中", "高", "高 − 低", "95% 区间", "四组里同方向"], terc_page("call"), cls="wide small", text_cols=2,
       widths=[150, 64, 44, 44, 44, 50, 96, 66])}
<ul style="font-size: 8.3px">
<li><b>每 30 分钟检查在三档都大幅降风险</b>：每 30 分钟都调到 delta 的标准差降 {g(-tt('call', D30, '得分差', 'd_sd').low, 0, False)} / {g(-tt('call', D30, '得分差', 'd_sd').mid, 0, False)} / {g(-tt('call', D30, '得分差', 'd_sd').high, 0, False)}bp，得分差 {ds("call", D30)}。</li>
<li><b>预期 3 在 call 上不成立</b>：低档降得最多，高 − 低的区间很宽、含 0，四组里 {cons('call', D30, 'd_sd')} 组是"高档降得少"。没有查原因；可能跟 call 的风险里涨跌停占得多有关，也可能跟低 vol 档实际波动偏高（实际 {f(trow('call', '低').rv * 100)}% 对起息 {f(trow('call', '低').sigma0 * 100)}%）有关。</li>
<li>多付的手续费三档差不多（{f(tt('call', D30, '手续费差', 'd_mean').low)} / {f(tt('call', D30, '手续费差', 'd_mean').mid)} / {f(tt('call', D30, '手续费差', 'd_mean').high)}），高档略少，跟雪球一样。</li>
</ul>
"""))

# ─────────────────────────── 第 10、11 页：前沿 ───────────────────────────
for p, key in (("雪球", "frsb"), ("call", "frcall")):
    SEC.append((key, f"""
<h2>六{'' if p == '雪球' else '（续）'}：{p}，三档各自的均值–标准差前沿</h2>
{img(f"frontier_{TAG[p]}.png", 760)}
<p class="note">每条线是一族规则把参数从严到松扫一遍（虚线 = 只在收盘，实线 = 每 30 分钟）；★ = 每日对冲（只在收盘）；斜线 = 得分（均值 − 1.5 × 标准差）跟基准相同，往左上越好（点线每条 {'+15bp' if p == '雪球' else '+100bp'}）。每档的坐标范围按该档的基准定（标准差的 {('93%–113%' if p == '雪球' else '72%–108%')}），范围外的点没画。</p>
<ul>
<li>{'雪球：低档里各族的线大多落在基准的等得分线附近；中、高档里每 30 分钟的带（实线）明显在基准左上方，越往高档离得越远，同第 §PG[tsb]§ 页的读法。' if p == '雪球' else 'call：三档里每 30 分钟检查的点（实线、×、◆）都在基准左边很远（标准差降一到两成），只在收盘的线贴着基准；三档的形状差不多，跟第 §PG[tcall]§ 页一样看不出随 vol 变的规律。'}</li>
</ul>
"""))

# ─────────────────────────── 第 12 页：怎么读、局限 ───────────────────────────
SEC.append(("read", f"""
<h2>七、怎么读：跟"波动率和手续费"的关系，以及局限</h2>
<h3>结论</h3>
<ol>
<li><b>手续费由"gamma × 股价变动"决定</b>，Leland 的公式逐份能对上（对数相关 0.95–0.97）。按名义本金算，波动高低几乎不改变手续费：σ 大一倍，gamma 小一半。所以"波动大 → 手续费多"在我们这里不成立。</li>
<li><b>vol 每天更新几乎不花钱</b>（不到 1bp / 份）：按带教的要求每天更新 vol，不需要为手续费担心。</li>
<li><b>检查频率决定手续费的倍数</b>：一天查 9 次是只在收盘的约 {f(ls.mult_act, 1)} 倍。公式给 {f(ls.mult_pred, 2)}–{SUMSQ:.2f}：比 √9 = 3 少一点，是因为方差集中在隔夜和开盘半小时；实际再少一成，是厚尾等实际跟公式的差。这个倍数跟波动高低、跟产品都关系不大。</li>
<li><b>波动高低改变的是风险，从而改变"多查几次值不值"</b>：雪球上，高 vol 的合约每日对冲的标准差更大（{f(b_sd['雪球'][0])} → {f(b_sd['雪球'][2])}bp），每 30 分钟检查带来的得分改善也更多（大约一半来自标准差、一半来自均值；单看标准差，区间含 0），而多付的手续费差不多；所以盘中检查（尤其配 WW 带）的好处集中在中、高 vol 的合约。call 上每日对冲的标准差不随 vol 升，盘中检查三档都划算，看不出随 vol 变。</li>
<li><b>跟带的关系</b>：WW 半宽 = (3/2 × 手续费 × S × Γ² / γ)^(1/3)，同时用到手续费和 gamma（gamma 由 vol 决定）；它回答的正是"调一次的手续费和不调的风险哪个大"。这份报告从数据上说明：这个权衡里手续费那一边几乎不随 vol 变；风险那一边，雪球上随 vol 升，call 上看不出。</li>
</ol>
<h3>局限</h3>
<ul>
<li>只描述，不检验因果；起息 vol 跟市值、行业相关（高档小盘略多），没有做控制。不据此按 vol 另定规则（要另外登记；以前试过按组挑规则，样本外不如全体用同一条）。</li>
<li>第 1、2 部分为了跟公式比，没有涨跌停和 7 天规则；第 3 部分有。两部分的手续费数字不能直接相加或互相替代。</li>
<li>公式偏高的原因没拆（实际是公式的 {f(min(ls.ratio30, lc.ratio30), 2)}–{f(max(ls.ratio_c, lc.ratio_c), 2)}；可能是厚尾、2 倍上限、定价 vol 跟实际波动的差，反方向还有时间衰减和 vol 更新带来的调仓）；雪球得分差里均值那部分的来源没拆；call 上预期 3 不成立的原因没查。</li>
<li>冲击模型用的是全天成交额和日波动，没有按日内成交量分布校准；冲击三档一样这一条依赖这个模型。</li>
<li>只是 2021–2025 年的"2021 年以后"四组；分档的区间用两向自助法（起息月 × 股票），比只按合约算宽，偏保守。</li>
</ul>
"""))

# ─────────────────────────── 附录 ───────────────────────────
ck = CK.copy()
SEC.append(("app", f"""
<h2>附录：数据、做法和自查</h2>
<ul>
<li><b>合约和损益</b>：两份每 30 分钟版报告的合约（雪球 sb_final_real / fresh、call call172_real / fresh 里"2021 年以后"四组，各 {NC:,} 份）。第 3 部分用同一个损益引擎（final_nn179.pnl）重算 4 条规则，逐份损益跟两份报告存的逐份损益最大差 {CE.max_abs_diff_bp.max():.1e}bp。前沿的公式带网格读存好的 101 条参数网格的逐份损益，基准跟报告逐份对上。</li>
<li><b>Γ 从半宽反推</b>：存的 WW 半宽 = (1.5 × 万 7 × S × Γ² / 1000)^(1/3)，反过来得 |Γ|。雪球只在收盘这一半，用"当天的状态"算的公式值跟以前只在收盘口径下直接用 gamma 算的逐组完全相同（例如 711 只 1 月起息 21.99bp / 份），实际手续费也相同；call 上跟 BS 公式现算的 gamma 相对差中位数 {ck[ck['prod'] == 'call'].chk_gam_rel_med.max():.0e}、99% 分位 {ck[ck['prod'] == 'call'].chk_gam_rel_p99.max():.0e}。</li>
<li><b>vol 部分</b>：雪球的 δ(昨天的 vol) 用定价表查（同一个查表函数），用今天的 vol 查出来的跟存的目标最大差 {ck[ck['prod'] == '雪球'].chk_tab.max():.0e}；call 用 BS，跟存的目标最大差 {ck[ck['prod'] == 'call'].chk_dx.max():.0e}。</li>
<li><b>日内方差份额</b>：710 只股票 2016 年以来的 30 分钟线，9 段（隔夜、开盘–10:00、……、14:30–15:00）的平均方差份额；每 30 分钟的公式用"份额 × {f(VSI['sum_seg_over_cc'], 3)}"（各段方差之和 ÷ 收盘到收盘方差）。</li>
<li><b>分档和区间</b>：起息 vol 在每个起息月内按排名三等分；高 − 低的 95% 区间用两向自助法（起息月按平均块长 12 个月的平稳自助法 × 股票独立重抽，权重相乘，2,000 次）。"四组里同方向"是四组各自算的高 − 低跟四组合起来的高 − 低同号的组数。</li>
<li><b>没做的</b>：按 vol 另定规则；控制市值、行业的回归；公式偏差的拆分；整本账。</li>
<li>代码：src/final_volfee189.py（leland、engine、terciles）、report/volfee189_figs.py、report/build_volfee189.py；研究日志第 189 步（登记、结果）。</li>
</ul>
"""))

# 页码
PG = {k_: i + 1 for i, (k_, _) in enumerate(SEC)}
sections = []
for k_, h in SEC:
    for kk, v in PG.items():
        h = h.replace(f"§PG[{kk}]§", str(v))
    assert "§PG[" not in h, k_
    sections.append(h)


# ─────────────────────────── 排版 ───────────────────────────
def subset_ttf(src, dst, text):
    f_ = TTFont(str(src), fontNumber=0) if str(src).lower().endswith(".ttc") else TTFont(str(src))
    opt = ftsub.Options()
    opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.desubroutinize = True; opt.layout_features = []
    sub = ftsub.Subsetter(options=opt)
    sub.populate(text=text)
    sub.subset(f_)
    if "CFF " in f_:
        order_, gs = f_.getGlyphOrder(), f_.getGlyphSet()
        glyf = newTable("glyf"); glyf.glyphOrder = order_; glyf.glyphs = {}
        for name in order_:
            pen = TTGlyphPen(gs)
            gs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
            glyf.glyphs[name] = pen.glyph()
        f_["loca"] = newTable("loca"); f_["glyf"] = glyf
        maxp = newTable("maxp"); maxp.tableVersion = 0x00010000
        for k2 in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
            setattr(maxp, k2, 0)
        maxp.maxZones = 1
        f_["maxp"] = maxp
        f_["head"].glyphDataFormat = 0
        post = f_["post"]; post.formatType = 2.0; post.extraNames = []; post.mapping = {}; post.glyphOrder = order_
        for t_ in ("CFF ", "VORG"):
            if t_ in f_:
                del f_[t_]
        f_.sfntVersion = "\000\001\000\000"
    f_.save(str(dst))


sections = [s.replace("−", "-") for s in sections]
SUBDIR = Path(tempfile.gettempdir()) / "volfee189_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT = "波动率和手续费 · 每 30 分钟可以对冲 · 第二、三节只算手续费，第四到六节是默认成本口径（手续费 + 冲击，Y = 0.2） · 只跟每日对冲比 · 研究日志第 189 步"
chars = "".join(sorted(set("".join(sections) + FOOT + "0123456789+-.,%（）()/ ")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace(f'url("{F_REG}")', 'url("zh-regular.ttf")').replace(f'url("{F_BOLD}")', 'url("zh-bold.ttf")')
arch = pymupdf.Archive(str(FIG))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (34, 28, -34, -34)
tmp = Path(tempfile.gettempdir()) / "volfee189_tmp.pdf"
writer = pymupdf.DocumentWriter(str(tmp))
overflow = []
for k_, html in enumerate(sections):
    story = pymupdf.Story(html=f"<body>{html}</body>", user_css=CSS, archive=arch)
    more, n = 1, 0
    while more:
        if n > 3:
            raise RuntimeError(f"第 {k_ + 1} 节排不下")
        dev = writer.begin_page(PAGE)
        more, _ = story.place(WHERE)
        story.draw(dev)
        writer.end_page()
        n += 1
    if n > 1:
        overflow.append((k_ + 1, n))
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
final_tmp = Path(tempfile.gettempdir()) / "volfee189_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), f"{OUTFILE.stat().st_size / 1e6:.1f} MB")
