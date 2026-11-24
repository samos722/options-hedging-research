"""卖出个股 call 的对冲，每 30 分钟可以调一次：公式带、回归、机器学习——全部只跟每日 delta 比（同雪球版 build_report30.py 的版式；
研究日志"11-13 用户对报告的要求，和雪球每 30 分钟版报告的重写登记"；call 每 30 分钟版 PDF 独立核对指出的 11 处在这一版改了）。
数字读 p3/final_report30c/（python -m src.final_report30c main / costs），图读 p3/final_report30c/figs/（report/report30_figs.py call）；
敏感性读第 178b 步 sens_call.csv、第 180 步 sens_*.csv；网络形状读 p3/final_call172/shape.csv；引擎核对读 p3/final_calli184/check.csv。
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_report30c
"""
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

T_START = time.time()
ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
D = P3 / "final_report30c"
FIGD = D / "figs"
OUTFILE = ROOT / "report" / "exports" / "卖出个股call对冲_每30分钟.pdf"
if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"

G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
GL = "711 只 1 月起息 / 7 月起息 / 另外 249 只 1 月起息 / 711 只其余月份（2021 年以后起息）"
GC = "711 只三组合起来"
BASE = "每日 delta（基准）｜收盘"
MD = pd.read_csv(D / "methods.csv")
T = pd.read_csv(D / "scores.csv")
BT = pd.read_csv(D / "batches.csv", dtype={"batch": str})
BO = pd.read_csv(D / "by_outcome_rv.csv")
CC = pd.read_csv(D / "costs.csv")
CA = pd.read_csv(D / "check_align.csv")
CT = pd.read_csv(D / "contracts.csv", dtype={"window": str, "batch": str})
PN = np.load(D / "pnl.npz")
TC = T[T.group == GC].set_index("mid")


def sg(v, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    v = 0.0 if abs(float(v)) < 0.5 * 10 ** -nd else float(v)
    return f"{v:+.{nd}f}"


def yn(b):
    return "过" if bool(b) else "不过"


def g4(mid, col="d_score", nd=1):
    x = T[(T.mid == mid) & T.group.isin(G4)].set_index("group").loc[G4, col]
    return " / ".join(sg(v, nd) for v in x)


def tc(mid, col):
    return float(TC.loc[mid, col])


def cost(mid, col="cost", g=GC):
    x = CC[(CC.mid == mid) & (CC.group == g)][col]
    return float(x.iloc[0]) if len(x) else np.nan


def batches(mid):
    x = BT[BT.mid == mid]
    return int((x.d_score > 0).sum()), len(x), float(x.d_score.min())


def name(mid):
    if mid == BASE:
        return "每日 delta（基准，只在收盘调）"
    s, v = mid.split("｜")
    return f"{s}（{'只在收盘' if v == '收盘' else '每 30 分钟'}）"


s711 = CT.grp.str.startswith("711").values
up = (CT.own.values > 0) & s711
dn = (CT.own.values <= 0) & s711
bpn = PN[BASE].astype(np.float64)


def updn(mid):
    x = PN[mid].astype(np.float64) - bpn
    return x[up].mean(), x[dn].mean()


def odelta(mid):
    """第 184 步存的"比 δ 多拿"（持仓 − δ，占名义本金，存续日平均），四组的范围；只有网络有。"""
    return None


ww_i, ww_c, zk_i, lm_i, lm_c, d30 = "WW γ1000｜每 30 分钟", "WW γ1000｜收盘", "Zakamouline γ100｜每 30 分钟", "LMKW η1000｜每 30 分钟", "LMKW η1000｜收盘", "每 30 分钟调到 delta｜每 30 分钟"
KEY = [BASE, d30, ww_c, ww_i, zk_i, lm_c, lm_i]
NB = len(BT[BT.mid == BASE])
n4 = [int(T[(T.mid == BASE) & (T.group == g)].n.iloc[0]) for g in G4]
b_mean, b_sd, b_score = (tc(BASE, c) for c in ("mean", "sd", "score"))
# 敏感性：第 178b 步（公式带：滑点、只算手续费）、第 180 步（去掉涨跌停；回归）。基准 = 同一口径下的每日 delta（滑点只加在盘中，基准同主口径）
GK = [("711", "1 月起息"), ("711", "7 月起息"), ("另外249", "1 月起息"), ("711", "其余月份（2021 起）")]
S8 = pd.read_csv(P3 / "final_intraday178b" / "sens_call.csv", dtype={"sample": str}).set_index(["variant", "rule", "sample", "kind"]).score
S0 = pd.concat([pd.read_csv(P3 / "final_callb180" / f"sens_call172_{s}.csv", dtype={"sample": str}) for s in ("real", "fresh")]).set_index(["variant", "rule", "sample", "kind"]).score


def sens_d(S, variant, rule):
    bv = variant if (variant, "每日 delta｜收盘", "711", "1 月起息") in S.index else "主口径"
    rv_ = variant if (variant, rule, "711", "1 月起息") in S.index else "主口径"
    assert (bv == variant or variant.startswith("滑点")) and (rv_ == variant or (variant.startswith("滑点") and rule.endswith("收盘"))), (variant, rule)
    Sb = S if bv == variant else S8
    Sr = S if rv_ == variant else S8
    return [Sr[(rv_, rule, s, k)] - Sb[(bv, "每日 delta｜收盘", s, k)] for s, k in GK]


WW_NOLIM = sens_d(S0, "去掉涨跌停", "WW γ1000｜盘中")
D30_NOLIM = sens_d(S0, "去掉涨跌停", "每 30 分钟调到 delta｜盘中")
WWC_NOLIM = sens_d(S0, "去掉涨跌停", "WW γ1000｜收盘")
fmt4 = lambda v: " / ".join(sg(x) for x in v)

# ───────────────────────── 排版小工具 ─────────────────────────
CSS = open(ROOT / "report" / "build_report30.py", encoding="utf-8").read().split('CSS = """')[1].split('"""')[0]


def table(head, body, cls="", text_cols=1, hl=None):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for i, r in enumerate(body):
        if isinstance(r, str):
            out.append(f'<tr class="sec"><td colspan="{len(head)}">{r}</td></tr>')
            continue
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        c_ = hl(i, r) if hl else ""
        out.append(f'<tr class="{c_}">{tds}</tr>' if c_ else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def fig(name_, width, cap):
    return f'<div><img src="{name_}" style="width: {width}px"/><p class="cap">{cap}</p></div>'


def ul(items):
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items if x) + "</ul>"


sections = []

# ───────────────────────── 封面 ─────────────────────────
def cover_row(mid):
    if mid == BASE:
        return [name(mid), "—", "—", "—", "—", "—", "—", "—", "—", f"{cost(mid):.1f}", f"{cost(mid, 'trade_days'):.0f}"]
    pos, nb, worst = batches(mid)
    return [name(mid), sg(tc(mid, "d_score")), g4(mid), f"{yn(tc(mid, 'crit1'))} / {yn(tc(mid, 'crit2'))}", sg(tc(mid, "d_mean")), sg(-1.5 * tc(mid, "d_sd")),
            sg(tc(mid, "d_cvar5"), 0), f"{pos}/{nb}", sg(worst), f"{cost(mid):.1f}", f"{cost(mid, 'trade_days'):.0f}"]


rvq = BO[(BO.mid == BASE) & (BO.by == "rvq")]
oc = BO[(BO.mid == BASE) & (BO.by == "outcome")].set_index("cat")
REG = list(MD[MD.cat == "回归"].mid)
ML = list(MD[MD.cat == "机器学习"].mid)
BANDS_I = list(MD[(MD.cat == "公式带") & (MD.ver == "每 30 分钟")].mid)
BANDS_C = list(MD[(MD.cat == "公式带") & (MD.ver == "收盘")].mid)
SU4 = pd.read_csv(P3 / "final_calli184" / "summary.csv").set_index("rule")
od = lambda keys: [float(v) for k in keys for v in SU4.loc[k, "over_delta_pct"].split()]
c2_i = [f"{k}_cao_s{s}_c2｜盘中" for k in ("ntb", "ffn") for s in (0, 1)]
c6_i = [f"{k}_cao_s{s}_c6｜盘中" for k in ("ntb", "ffn") for s in (0, 1)]
c2_c = [f"{k}_cao_s{s}_c2｜收盘" for k in ("ntb", "ffn") for s in (0, 1)]
rng = lambda v, nd=1: f"{min(v):.{nd}f}–{max(v):.{nd}f}"
hw_ww_i = "Hull-White + WW 带｜每 30 分钟"
sections.append(f"""
<h1>卖出个股 call 的对冲：每 30 分钟可以调一次</h1>
<p class="sub">711 只深市个股 + 另外 249 只检验 · 卖出 1 年期平值欧式 call（K = 起息价，252 个交易日，到期按 max(S/S0 − 1, 0) 结算，不续作），用标的股票对冲 · 2021 年以后起息的真实合约，四组：{GL}，共 {sum(n4):,} 份 · 估值、delta：BS 解析式，vol = 加权历史波动、每天更新（用户 11-10"call就用bs吧"）· 主口径：开盘 + 7 根 30 分钟线收盘 + 收盘可以调仓；成本 = 手续费（买万 2 / 卖万 7）+ 冲击（Y = 0.2，按全天成交额），盘中不加半个价差；涨跌停价不能交易；持仓上限 2 倍名义本金；最多 7 天不调 · 所有方法都跟<b>基准 = 每日 delta（只在收盘调到 BS delta）</b>比，同一份合约配对相减</p>
<div class="lead"><b>读法</b>：call 不在推荐范围（最终方案第九节第 3 条：最终对比先只做雪球），本报告只描述，各方法照各步登记的读法：公式带（第 178b 步）；回归（第 180 步：不推荐，多拿股票算不算方向待用户、带教定）；神经网络（第 172、184 步：对照，不进推荐）。
{ul([
 f"WW 带每 30 分钟版比基准：711 只三组合起来得分差 {sg(tc(ww_i, 'd_score'))}bp（四组 {g4(ww_i)}），{batches(ww_i)[1]} 个起息批次里 {batches(ww_i)[0]} 个为正；只在收盘版 {sg(tc(ww_c, 'd_score'))}bp。",
 f"<b>盘中检查的好处来自涨停</b>：卖出 call 大涨时要加仓，收盘涨停买不进，盘中在涨停前买得进。去掉涨跌停限制以后（基准也去掉），WW 带每 30 分钟版只剩 {fmt4(WW_NOLIM)}，不过判定 1（第 8 章）。",
 f"<b>回归、网络比基准更好的那部分来自多拿股票</b>：回归的目标比 BS delta 多 0.2%–1.8%（delta 单位），网络 _c2 比 δ 多拿 {rng(od(c2_i))}%、_c6 多拿 {rng(od(c6_i))}%（名义本金）；涨的合约多赚、跌的合约少赚（第 5、6 章）。按＂不押方向＂不当成对冲变好。",
])}</div>
{table(["方法", "得分差（711 合起来）", "四组得分差", "判定 1 / 2", "均值差", "−1.5 × 标准差差", "最差 5% 差", "为正的批次", "最差一批", "成本", "有成交的天"], [cover_row(m) for m in KEY], cls="small wide", text_cols=1)}
<p class="note">得分 = 每份合约损益的均值 − 1.5 × 标准差（bp / 份）；得分差、均值差、标准差差、最差 5% 差都是方法 − 基准，正 = 好。四组顺序：{GL}。批次：每组按起息时间分（共 {NB} 批），每批单独算得分差。成本（手续费 + 冲击，含平仓）、有成交的天是绝对值（711 只三组按份数加权）。判定 2 在 call 上分不出＂降低方向暴露＂和＂押多＂（基准的斜率本来就很负，多拿股票都会让它变小，第 172 步）。</p>
<h2>另外几点</h2>
{ul([
 f"<b>基准本身</b>：711 只三组合起来每份 {b_mean:+.1f}bp、标准差 {b_sd:.0f}bp、得分 {b_score:.1f}bp。卖方 short gamma：按实现波动 ÷ 起息日 vol 分五档，最低一档 {rvq.base_mean.iloc[0]:+.0f}bp、最高一档 {rvq.base_mean.iloc[-1]:+.0f}bp。到期价外的占 {100 * oc.loc['到期价外（S/S0 ≤ 1）', 'share']:.0f}%（{oc.loc['到期价外（S/S0 ≤ 1）', 'base_mean']:+.0f}bp / 份），涨超 20% 的 {100 * oc.loc['到期价内 > 1.2', 'share']:.0f}%（{oc.loc['到期价内 > 1.2', 'base_mean']:+.0f}bp）（第 6、7 章）。",
 f"<b>公式带</b>：只在收盘调的带（每 2 天除外）比基准 {sg(min(tc(m, 'd_score') for m in BANDS_C if not m.startswith('每 2 天')))} 到 {sg(max(tc(m, 'd_score') for m in BANDS_C))}bp；每 30 分钟版 {sg(min(tc(m, 'd_score') for m in BANDS_I))} 到 {sg(max(tc(m, 'd_score') for m in BANDS_I))}bp，判定的 {len(BANDS_I)} 条都过判定 1、2，盘中每笔加 20bp 也还过（第 8 章）。",
 f"<b>回归</b>（第 180 步）：{sum(bool(TC.loc[m, 'crit1']) for m in REG)} / {len(REG)} 条过判定 1，比基准 {sg(min(tc(m, 'd_score') for m in REG))} 到 {sg(max(tc(m, 'd_score') for m in REG))}bp。<b>网络</b>（第 172 步训、第 184 步放到每 30 分钟）：{sum(bool(TC.loc[m, 'crit1']) for m in ML)} / {len(ML)} 个过判定 1，比基准 {sg(min(tc(m, 'd_score') for m in ML))} 到 {sg(max(tc(m, 'd_score') for m in ML))}bp。读法见上。",
 "<b>前沿</b>（第 4 章图 4.1）：每 30 分钟版的带整体在只在收盘版的左边（标准差小 100–150bp），等值线隔 100bp 一条。",
])}
<p class="note">章节：一、设定 · 二、方法 · 三、带长什么样 · 四、各方法比基准、前沿 · 五、按起息批次 · 六、PnL 归因 · 七、按结局拆开 · 八、稳健性与成本 · 附录。数字出处：研究日志第 172、176、178b、180、184 步；本报告只读这些步存下的逐份损益（src/final_report30c.py）。AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成，另起子任务独立核对。</p>
""")

# ───────────────────────── 一、设定 ─────────────────────────
meth_rows = []
for cat in ("基准", "公式带", "回归", "机器学习"):
    for fam, y in MD[MD.cat == cat].groupby("fam", sort=False):
        meth_rows.append([cat, fam, "、".join(sorted(set(y.show))), "、".join(sorted(set(y.ver)))])
sections.append(f"""
<h1>一、设定</h1>
{table(["项目", "取值", "出处"], [
 ["标的、样本", f"711 只深市个股 + 另外 249 只（只用来检验）；2021 年以后起息的真实合约，四组：{GL}。股票和起息日跟雪球四组一样", "第 172、176 步"],
 ["合约", "卖出 1 年期（252 个交易日）平值欧式 call，K = 起息价；到期按 max(S/S0 − 1, 0) 结算，当天起目标 = 0、平掉对冲（最多再留 7 天平仓）；不续作", "第 172 步登记"],
 ["估值、delta、gamma", "BS 解析式，vol = 0.15·HV20 + 0.25·HV60 + 0.30·HV120 + 0.30·HV250，每天更新", "用户 11-10 23:47＂call就用bs吧＂（第 172 步改登记）"],
 ["检查点", "开盘价，10:00、10:30、11:00、11:30、13:30、14:00、14:30 这 7 根 30 分钟线的收盘价，再加收盘，一天 9 次；盘中只用昨天收盘的状态加盘中价格", "最终方案 11-11 19:48；第 176、178 步"],
 ["成本", "手续费买万 2 / 卖万 7 + 冲击 Y = 0.2（Bucci 等 2019，按全天 20 日平均成交额、当天日波动率）；盘中不加半个价差", "带教 11-01；最终方案 11-11 23:48"],
 ["约束", "涨停价买不进、跌停价卖不出（盘中、收盘）；净 delta ≤ 2 倍名义本金；最多 7 天不调；连续持仓（没按手取整）", "带教"],
], cls="small wide", text_cols=3)}
<h2>比较的方法</h2>
{table(["类别", "族", "方法", "频率"], meth_rows, cls="small wide", text_cols=4)}
<p class="note">公式带的参数在 call 的早期样本上按得分选（其余月份里 2021 年以前起息的，2018-02 到 2020-12；第 178 步登记），只在收盘、每 30 分钟分开选；WW γ1000、LMKW η1000 事先定。回归按 Ruf–Wang 2022 滚动拟合：样本内 900 个交易日、样本外 180 天、每次滚 180 天（第 180 步登记）。网络：Imaki 等 2021 官方代码的不交易带 / 前馈网络，输入 3 个（ln(S/S0)、剩余期限、vol），训练目标 Cao 等 2021；训练集 _c2 = 常数波动的几何布朗运动，_c6 = 分块重抽样的真实行情 + Stutzer 权重（第 172 步）；按＂每天收盘调一次＂训，第 184 步不重训、放到每 30 分钟的检查点上。</p>
""")

# ───────────────────────── 二、方法 ─────────────────────────
sections.append(f"""
<h1>二、方法：PnL 记账、归因和评价</h1>
<p>日 PnL = 期权重估 + 股票盈亏 − 资金成本 − 手续费 − 冲击，期权按 BS 重估，到期那天换成实际支付；股票盈亏在每个检查点之间按持仓 × 价格变动记。每份合约从起息到平仓一共多少 bp。</p>
<p><b>归因</b>：同一份合约上期权一侧各方法完全一样，所以 方法 − 基准 = 敞口（不含成本的对冲盈亏之差）+ 省下的手续费 + 省下的冲击；得分差 = 省下的成本 + 敞口 − 1.5 × 标准差差。各方法共同的那部分按＂实现波动 ÷ 起息日 vol＂分档描述（第 6 章）。</p>
{table(["指标", "定义"], [
 ["得分差（主指标）", "得分 = 均值 − 1.5 × 标准差（Cao 等 2021），方法减基准"],
 ["均值差、标准差差、最差 5% 差", "方法减基准；表里另报 −1.5 × 标准差差（正 = 风险降了）"],
 ["为正的批次、最差一批", f"每组按起息时间分批（共 {NB} 批），每批单独算得分差"],
 ["判定 1、2（第 147 步）", "判定 1：四组得分都比基准高；判定 2：四组 |方向斜率| 都不比基准大（在 call 上分不出降暴露和押多，另报多拿的股票、涨跌拆开）"],
 ["前沿", "横轴标准差、纵轴均值；带参数的族扫一串参数连成线；等值线 = 得分相同"],
], cls="small wide", text_cols=2)}
<p class="note">只跟基准比，不在方法之间互相排高低（用户 11-13）。call 没做多重检验（第 152c 步只放了雪球；第 180 步登记写了要进多重检验的全集，没有执行）。</p>
""")

# ───────────────────────── 三、带长什么样 ─────────────────────────
SH = pd.read_csv(P3 / "final_call172" / "shape.csv", dtype={"sample": str}).groupby("rule").mean(numeric_only=True)
sh_rows = []
for t_ in ("ntb_cao_s0_c2", "ntb_cao_s1_c2", "ntb_cao_s0_c6", "ntb_cao_s1_c6"):
    r = SH.loc[t_]
    sh_rows.append([t_.replace("ntb_cao_s", "不交易带 种子 ").replace("_c", " _c"), f"{100 * r.delta_in_band:.0f}%", f"{r.half_med:.3f}", f"{r.ww_half_med:.3f}", f"{r.rank_corr_ww:+.2f}", f"{r.offset_over_half_med:.2f}"])
for t_ in ("ffn_cao_s0_c2", "ffn_cao_s1_c2", "ffn_cao_s0_c6", "ffn_cao_s1_c6"):
    r = SH.loc[t_]
    sh_rows.append([t_.replace("ffn_cao_s", "前馈 种子 ").replace("_c", " _c"), "—", "—", "—", "—", f"学出来的 delta − δ 平均 {r.dev_mean:+.3f}"])
sections.append(f"""
<h1>三、带长什么样</h1>
<p>WW 带的半宽 = (3/2 · λ S Γ² / γ)^(1/3)（λ = 平均费率，Γ = BS gamma），围着 BS delta；Zakamouline 带的中心、宽度按 Zakamouline 2005。网络在 2021 年以后真实合约日上的带（第 172 步，只描述）：</p>
{table(["网络", "δ 在带里的天", "半宽中位数", "WW 半宽中位数", "带宽跟 WW 半宽的秩相关", "带中点偏离 δ ÷ 半宽"], sh_rows, cls="small", text_cols=1)}
<p class="note">四组平均（p3/final_call172/shape.csv）。_c2 的不交易带宽窄跟 WW 差不多、秩相关高，但中心在 δ 上方 1.2–1.3 个半宽，δ 几乎不在带里：学到的是＂比 δ 多拿约 1% 股票＂；_c6 中心在 δ 上方 4–6 个半宽，跟 WW 半宽负相关。</p>
""")

# ───────────────────────── 四、各方法比基准 ─────────────────────────
H4 = ["方法", "得分差（711 合起来）", "四组得分差", "均值差", "−1.5 × 标准差差", "最差 5% 差", "判定 1 / 2", "成本", "有成交的天"]
tabs = []
for cats in (("基准", "公式带"), ("回归",), ("机器学习",)):
    rows = []
    for cat in cats:
        rows.append({"基准": "基准", "公式带": "公式带（第 178b 步）", "回归": "回归（第 180 步）", "机器学习": "机器学习（第 172、184 步）"}[cat])
        for fam, y in MD[MD.cat == cat].groupby("fam", sort=False):
            if cat == "机器学习":
                rows.append(f"　{fam}")
            for m in y.mid:
                if m == BASE:
                    rows.append([name(m), "—", "—", "—", "—", "—", "—", f"{cost(m):.1f}", f"{cost(m, 'trade_days'):.0f}"])
                    continue
                rows.append([name(m), sg(tc(m, "d_score")), g4(m), sg(tc(m, "d_mean")), sg(-1.5 * tc(m, "d_sd")), sg(tc(m, "d_cvar5"), 0), f"{yn(tc(m, 'crit1'))} / {yn(tc(m, 'crit2'))}",
                             f"{cost(m):.1f}", f"{cost(m, 'trade_days'):.0f}"])
    tabs.append(rows)
reg_up = {m: updn(m) for m in REG}
ml_up = {m: updn(m) for m in ML}
ww_up = updn(ww_i)
sections.append(f"""
<h1>四、各方法：比基准的收益、尾部和风险</h1>
{''.join(table(H4, r, cls="small wide", text_cols=1) for r in tabs)}
<p class="note">都比基准（每日 delta，只在收盘调），bp / 份；四组顺序：{GL}。成本、有成交的天是绝对值（711 只三组按份数加权）。</p>
{fig("frontier.png", 780, "图 4.1 均值–标准差前沿（711 只三组合起来）。左：公式带每族扫一串参数；右：回归、神经网络各一个点。灰线 = 得分等值线（隔 100bp），实线过基准（★）。")}
{ul([
 f"<b>公式带</b>：{sum(bool(TC.loc[m, 'crit1']) for m in BANDS_C + BANDS_I)} / {len(BANDS_C + BANDS_I)} 条过判定 1（只在收盘的 {sum(bool(TC.loc[m, 'crit1']) for m in BANDS_C)} 条、每 30 分钟的 {sum(bool(TC.loc[m, 'crit1']) for m in BANDS_I)} 条）。每 30 分钟版的好处在标准差（WW γ1000 −1.5 × 标准差差 {sg(-1.5 * tc(ww_i, 'd_sd'))}）和均值（{sg(tc(ww_i, 'd_mean'))}）；涨跌拆开（711 合起来，比基准的均值差）：上涨 {sg(ww_up[0])}、下跌 {sg(ww_up[1])}，好处在上涨的合约上、下跌的不差。",
 f"<b>回归</b>：每条都过判定 1；比基准的均值差，上涨的合约 {sg(min(v[0] for v in reg_up.values()))} 到 {sg(max(v[0] for v in reg_up.values()))}、下跌的 {sg(min(v[1] for v in reg_up.values()))} 到 {sg(max(v[1] for v in reg_up.values()))}：回归的目标比 BS delta 多拿股票（Delta-only 0.24%、Delta-Vega-Vanna 1.35%、Delta-Vega-Gamma-Vanna、Hull–White、放宽的 1.70%–1.77%，delta 单位；独立核对按第 180 步的定义重算），涨的时候赚、跌的时候亏。",
 f"<b>网络</b>：每个都过判定 1；比基准的均值差，上涨 {sg(min(v[0] for v in ml_up.values()))} 到 {sg(max(v[0] for v in ml_up.values()))}、下跌 {sg(min(v[1] for v in ml_up.values()))} 到 {sg(max(v[1] for v in ml_up.values()))}。_c2 比 δ 多拿 {rng(od(c2_i + c2_c))}%、_c6 {rng(od(c6_i))}%（每 30 分钟版；名义本金）。按第 172 步的读法：_c2 接近＂常数多对冲＂，_c6 是方向。",
])}
""")

# ───────────────────────── 五、批次 ─────────────────────────
BM = [BASE, ww_c, ww_i, zk_i, lm_i, d30, hw_ww_i, "不交易带 _c2 种子 0｜每 30 分钟", "不交易带 _c6 种子 0｜每 30 分钟"]
blocks = []
for g in G4:
    bs = sorted(BT[(BT.group == g) & (BT.mid == BASE)].batch.unique(), key=lambda v: (v.startswith("last"), v))
    lab = lambda v: "近 1 年" if v.startswith("last") else v
    rows = []
    for m in BM:
        x = BT[(BT.group == g) & (BT.mid == m)].set_index("batch")
        if m == BASE:
            rows.append(["基准本身的均值（bp）"] + [f"{x.loc[v, 'base_mean']:+.0f}" for v in bs])
            rows.append(["份数"] + [f"{int(x.loc[v, 'n']):,}" for v in bs])
            continue
        rows.append([name(m)] + [sg(x.loc[v, "d_score"]) for v in bs])
    blocks.append(f"<h3>{g}</h3>" + table(["方法（得分差，比基准）"] + [lab(v) for v in bs], rows, cls="small wide", text_cols=1))
sections.append(f"""
<h1>五、按起息批次</h1>
{''.join(blocks)}
<p class="note">每批单独算的得分差（方法 − 基准，bp / 份）；第一行是基准本身每份的平均损益。全部方法的逐批数在 p3/final_report30c/batches.csv。</p>
""")

# ───────────────────────── 六、归因 ─────────────────────────
rq = BO[BO.by == "rvq"]
qcats = list(rq[rq.mid == BASE].cat)
ql = [q.replace("(", "").replace("]", "").replace(", ", "–") for q in qcats]
rv_rows = [["基准本身（bp / 份）"] + [f"{rq[(rq.mid == BASE) & (rq.cat == q)].base_mean.iloc[0]:+.0f}" for q in qcats]]
for m in KEY[1:] + [hw_ww_i, "不交易带 _c2 种子 0｜每 30 分钟", "不交易带 _c6 种子 0｜每 30 分钟"]:
    rv_rows.append([name(m)] + [sg(rq[(rq.mid == m) & (rq.cat == q)].d_mean.iloc[0]) for q in qcats])
att_tabs = []
for cats in (("公式带", "基准"), ("回归",), ("机器学习",)):
    rows = []
    for cat in cats:
        for m in MD[MD.cat == cat].mid:
            if m == BASE:
                continue
            sav = cost(BASE) - cost(m)
            rows.append([name(m), sg(tc(m, "d_score")), sg(sav), sg(cost(BASE, "fee") - cost(m, "fee")), sg(cost(BASE, "imp") - cost(m, "imp")), sg(tc(m, "d_mean") - sav), sg(-1.5 * tc(m, "d_sd"))])
    att_tabs.append(rows)
sections.append(f"""
<h1>六、PnL 归因</h1>
<h2>各方法共同的部分：基准按实现波动 ÷ 起息日 vol 分档</h2>
{table(["711 只三组合起来"] + [f"实现 / σ0 {q}" for q in ql], rv_rows, cls="small wide", text_cols=1)}
<p class="note">五档各 20% 的合约；下面几行是各方法在每一档里比基准的均值差。卖出 call 是 short gamma：实现波动高于起息日 vol 时亏，低于时赚（跟卖出雪球相反）。</p>
<h2>各方法不同的部分：得分差 = 省下的成本 + 敞口 − 1.5 × 标准差差</h2>
{''.join(table(["方法", "得分差", "省下的成本", "其中手续费", "其中冲击", "敞口（不含成本的均值差）", "−1.5 × 标准差差"], r, cls="small wide", text_cols=1) for r in att_tabs)}
<p class="note">711 只三组合起来，bp / 份。＂敞口＂= 均值差 − 省下的成本，是持仓偏离 δ（或调得更勤）在这段行情里多赚的，按＂不押方向＂不当成对冲变好；但 call 的每 30 分钟版里，涨停前买进本身也落在这一项（它让上涨合约少亏），不全是方向。</p>
{fig("attrib.png", 700, "图 6.1 几条主要方法的得分差拆成三块（711 只三组合起来）；菱形 = 合计。")}
""")

# ───────────────────────── 七、按结局 ─────────────────────────
OUTC = ["到期价外（S/S0 ≤ 1）", "到期价内 1–1.2", "到期价内 > 1.2", "数据结束时还没到期"]
ob = BO[BO.by == "outcome"]
o1 = []
for c in OUTC:
    x = ob[(ob.mid == BASE) & (ob.cat == c)].iloc[0]
    o1.append([c, f"{int(x.n):,}（{100 * x.share:.0f}%）", f"{x.base_mean:+.0f}", "—" if np.isnan(x.q5) else f"{x.q5:+.0f}"])
o2 = [[name(m)] + [sg(ob[(ob.mid == m) & (ob.cat == c)].d_mean.iloc[0]) for c in OUTC] for m in KEY[1:] + [hw_ww_i, "不交易带 _c2 种子 0｜每 30 分钟", "不交易带 _c6 种子 0｜每 30 分钟"]]
sections.append(f"""
<h1>七、按结局拆开</h1>
{table(["结局", "份数（占比）", "基准每份（bp）", "最差 5%（bp）"], o1, cls="small", text_cols=1)}
<p class="note">711 只三组合起来（{int(ob[ob.mid == BASE].n.sum()):,} 份）；按到期时 S/S0 分。</p>
{table(["方法（均值差，比基准）"] + OUTC, o2, cls="small wide", text_cols=1)}
""")

# ───────────────────────── 八、稳健性 ─────────────────────────
s_rows = []
for r in ["WW γ1000｜盘中", "Zakamouline γ100｜盘中", "固定带宽 H0.01｜盘中", "股价容忍带 h0.02｜盘中", "delta 容忍带 H0.03｜盘中", "LMKW η1000｜盘中", "每 30 分钟调到 delta｜盘中", "WW γ1000｜收盘"]:
    a10, a20, fe = sens_d(S8, "滑点 +10bp", r), sens_d(S8, "滑点 +20bp", r), sens_d(S8, "只算手续费", r)
    nl = sens_d(S0, "去掉涨跌停", r) if (("去掉涨跌停", r, "711", "1 月起息") in S0.index) else None
    s_rows.append([r.replace("｜盘中", "（每 30 分钟）").replace("｜收盘", "（只在收盘）"), fmt4(a10), yn(min(a10) > 0), fmt4(a20), yn(min(a20) > 0), fmt4(fe), yn(min(fe) > 0),
                   fmt4(nl) if nl else "—", yn(min(nl) > 0) if nl else "—"])
for r in ["B Hull-White｜收盘", "B Hull-White + WW 带｜盘中", "B Delta-only + WW 带｜盘中"]:
    a10, a20, fe, nl = (sens_d(S0, v, r) for v in ("滑点 +10bp", "滑点 +20bp", "只算手续费", "去掉涨跌停"))
    s_rows.append([r.replace("B ", "").replace("｜盘中", "（每 30 分钟）").replace("｜收盘", "（只在收盘）"), fmt4(a10), yn(min(a10) > 0), fmt4(a20), yn(min(a20) > 0), fmt4(fe), yn(min(fe) > 0), fmt4(nl), yn(min(nl) > 0)])
lm_fee = sens_d(S8, "只算手续费", "LMKW η1000｜盘中")
sections.append(f"""
<h1>八、稳健性与成本</h1>
{table(["规则", "盘中 +10bp", "判定 1", "盘中 +20bp", "判定 1", "只算手续费", "判定 1", "去掉涨跌停", "判定 1"], s_rows, cls="small wide", text_cols=1)}
<p class="note">四组得分差，都比同一口径下的基准（滑点只加在盘中成交上，基准不变；只算手续费 = 去掉冲击和涨跌停限制，基准也一样；去掉涨跌停 = 冲击照算、涨跌停价也能成交，基准也一样）。数据：第 178b 步 sens_call.csv（滑点、只算手续费），第 180 步 sens_*.csv（去掉涨跌停、回归）。网络没算这几档。</p>
{fig("sens.png", 760, "图 8.1 WW 带每 30 分钟版、每 30 分钟都调到 delta 在各口径下的四组得分差（比同一口径下的基准）。")}
{ul([
 "盘中每笔加 20bp，判定的带都还过判定 1；每 30 分钟都调到 delta 成交最多，加 20bp 不过。call 的盘中好处大，对盘中成本不敏感（雪球上带的盘中版多付 0.6–5.1bp 就不过）。",
 f"去掉涨跌停、只算手续费以后，带的每 30 分钟版大多不过判定 1：盘中检查的好处靠涨停前买进。例外：LMKW η1000｜每 30 分钟只算手续费时仍过（{fmt4(lm_fee)}）：只算手续费时它的速度是无穷大、又在开盘那一档不交易，几乎就是＂开盘不调的 WW 带＂（第 178b 步读代码的解释，没单独验证）。",
 f"Hull–White 类回归去掉涨跌停以后仍过（Hull–White｜收盘 {fmt4(sens_d(S0, '去掉涨跌停', 'B Hull-White｜收盘'))}、Hull–White + WW 带｜每 30 分钟 {fmt4(sens_d(S0, '去掉涨跌停', 'B Hull-White + WW 带｜盘中'))}）：它们的好处不靠涨停，靠多拿的股票（第 180 步）；多拿得少的 Delta-only + WW 带｜每 30 分钟去掉涨跌停就不过（{fmt4(sens_d(S0, '去掉涨跌停', 'B Delta-only + WW 带｜盘中'))}）。",
])}
""")

# ───────────────────────── 附录 ─────────────────────────
ck = CA.groupby("source").max_diff_bp.max()
C4 = pd.read_csv(P3 / "final_calli184" / "check.csv")
a1 = C4[C4.check.str.startswith("(a1)")]
sections.append(f"""
<h1>附录</h1>
<h2>A. 口径核对</h2>
{ul([
 "本报告的三个来源（第 178b、180、184 步）都存了每日 delta 的逐份损益，逐份比：最大差 " + " / ".join(f"第 {s} 步 {v:.4f}" for s, v in ck.items()) + "bp。三者在 4 条共同规则（每日 delta、每 30 分钟调到 delta、WW γ1000 收盘 / 每 30 分钟）上逐份差 0（两套数据）。",
 f"第 184 步用的是雪球网络的引擎（final_nn179.pnl，结束日输入改正后）：网络的只在收盘版跟第 172 步存的逐份损益一样（最大差 {a1[a1.max_abs_bp <= 0.01].max_abs_bp.max():.4f}bp；不交易带 _c6 种子 0 在 fresh 上有 2 份差 19.7bp、1.5bp，是批大小不同的 float32 舍入翻了＂当天有没有成交＂的判断，单独算这两份跟第 172 步一样）；永远输出 δ 的假网络走网络那条路径，跟＂每 30 分钟调到 delta＂逐份差 0；到期以后的平仓期没有盘中交易；网络在盘中实际收到的 3 个输入跟手算的最大差 3.6e-7（独立核对截获）。",
])}
<h2>B. 数据、代码在哪</h2>
{table(["内容", "位置"], [
 ["本报告的数据", "src/final_report30c.py → p3/final_report30c/"],
 ["图", "report/report30_figs.py call → p3/final_report30c/figs/；敏感性图 report/call30_report_figs.py"],
 ["公式带", "src/final_intraday178.py（S178_SPREAD=0）→ p3/final_intraday178b/"],
 ["回归", "src/final_callb180.py → p3/final_callb180/"],
 ["网络", "src/final_call172.py（训练、只在收盘）、src/final_calli184.py（每 30 分钟）→ p3/final_call172/、p3/final_calli184/"],
 ["研究日志", "docs/第三阶段_研究日志.md"],
], cls="small wide", text_cols=2)}
<h2>参考文献</h2>
{ul([
 "Black, F., Scholes, M. (1973). The pricing of options and corporate liabilities. Journal of Political Economy 81(3): 637–654.",
 "Whalley, A. E., Wilmott, P. (1997). Mathematical Finance 7(3): 307–324（公式据 Zakamouline 2005、Luoma 2010）。Zakamouline, V. (2005). Optimal hedging of options with transaction costs. EFMA 2005.",
 "Liu, R., Muhle-Karbe, J., Weber, M. H. (2017). Rebalancing with linear and quadratic costs. SIAM J. Control Optim. 55(6): 3533–3563.",
 "Hull, J., White, A. (2017). Optimal delta hedging for options. Journal of Banking & Finance 82: 180–190. Ruf, J., Wang, W. (2022). Hedging with linear regressions and neural networks. JBES 40(4): 1442–1454.",
 "Imaki, S. 等 (2021). No-transaction band network. arXiv:2103.01775. Cao, J., Chen, J., Hull, J., Poulos, Z. (2021). Journal of Financial Data Science 3(1): 10–27.",
 "Bucci, F., Benzaquen, M., Lillo, F., Bouchaud, J.-P. (2019). Crossover from linear to square-root market impact. Physical Review Letters 122: 108302.",
])}
""")

# ───────────────────────── 排版（同 build_four_report.py；加了总时限） ─────────────────────────
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from html.parser import HTMLParser

sections = [s.replace("−", "-").replace("＂", '"') for s in sections]           # 冬青黑体没有 U+2212
T_LIMIT = 240.0


def subset_ttf(src, dst, text):
    f = TTFont(str(src), fontNumber=0) if str(src).lower().endswith(".ttc") else TTFont(str(src))
    opt = ftsub.Options()
    opt.name_IDs = ["*"]; opt.notdef_outline = True; opt.desubroutinize = True; opt.layout_features = []
    sub = ftsub.Subsetter(options=opt)
    sub.populate(text=text)
    sub.subset(f)
    if "CFF " in f:
        order, gs = f.getGlyphOrder(), f.getGlyphSet()
        glyf = newTable("glyf"); glyf.glyphOrder = order; glyf.glyphs = {}
        for name in order:
            pen = TTGlyphPen(gs)
            gs[name].draw(Cu2QuPen(pen, max_err=1.0, reverse_direction=True))
            glyf.glyphs[name] = pen.glyph()
        f["loca"] = newTable("loca"); f["glyf"] = glyf
        maxp = newTable("maxp"); maxp.tableVersion = 0x00010000
        for k in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
                  "maxSizeOfInstructions", "maxComponentElements"):
            setattr(maxp, k, 0)
        maxp.maxZones = 1
        f["maxp"] = maxp
        f["head"].glyphDataFormat = 0
        post = f["post"]; post.formatType = 2.0; post.extraNames = []; post.mapping = {}; post.glyphOrder = order
        for t in ("CFF ", "VORG"):
            if t in f:
                del f[t]
        f.sfntVersion = "\000\001\000\000"
    f.save(str(dst))


SUBDIR = Path(tempfile.gettempdir()) / "report30c_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT_TXT = "卖出个股 call 的对冲，每 30 分钟可以调一次 · 所有方法只跟每日 delta（只在收盘调）比 · 盘中只算手续费 + 冲击，不加价差 · BS 估值 · 只描述"
chars = "".join(sorted(set("".join(sections) + FOOT_TXT + "0123456789/ +-.,%（）()")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace("FREG", "zh-regular.ttf").replace("FBOLD", "zh-bold.ttf")
arch = pymupdf.Archive(str(FIGD))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (36, 30, -36, -36)


def split_blocks(html):
    starts = [0]
    for ln in html.splitlines(keepends=True):
        starts.append(starts[-1] + len(ln))

    class P(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.depth, self.cuts, self.start = 0, [], None

        def _off(self):
            ln, col = self.getpos()
            return starts[ln - 1] + col

        def handle_starttag(self, tag, attrs):
            if tag in ("img", "br"):
                if self.depth == 0:
                    self.cuts.append((self._off(), self._off() + len(self.get_starttag_text()), tag))
                return
            if self.depth == 0:
                self.start = self._off()
            self.depth += 1

        def handle_startendtag(self, tag, attrs):
            if self.depth == 0:
                self.cuts.append((self._off(), self._off() + len(self.get_starttag_text()), tag))

        def handle_endtag(self, tag):
            self.depth -= 1
            if self.depth == 0:
                self.cuts.append((self.start, self._off() + len(f"</{tag}>"), tag))

    pr = P()
    pr.feed(html)
    pr.close()
    blocks, pend = [], ""
    for a, b, tag in pr.cuts:
        piece = html[a:b]
        if tag in ("h1", "h2", "h3") or (tag == "p" and piece.rstrip().endswith("：</p>")):
            pend += piece
            continue
        if tag == "p" and (piece.startswith('<p class="note">') or piece.startswith('<p class="cap">')) and blocks and not pend:
            blocks[-1] += piece
            continue
        blocks.append(pend + piece)
        pend = ""
    if pend:
        blocks.append(pend)
    return blocks


tmp = Path(tempfile.gettempdir()) / "report30c_tmp.pdf"
writer = pymupdf.DocumentWriter(str(tmp))
starts, npage, state = [], 0, {"dev": None, "y": 0.0}
TOP, BOT, X0, X1 = WHERE.y0, WHERE.y1, WHERE.x0, WHERE.x1


def newpage():
    global npage
    if time.time() - T_START > T_LIMIT:
        raise RuntimeError(f"排版超过 {T_LIMIT:.0f} 秒，停下（第 {npage} 页）")
    if state["dev"] is not None:
        writer.end_page()
    state["dev"] = writer.begin_page(PAGE)
    state["y"] = TOP
    npage += 1


def mk(b):
    return pymupdf.Story(html=f"<body>{b}</body>", user_css=CSS, archive=arch)


tall = []
for k, html in enumerate(sections):
    newpage()
    starts.append(npage)
    for b in split_blocks(html):
        story = mk(b)
        more, filled = story.place(pymupdf.Rect(X0, state["y"], X1, BOT))
        if more and state["y"] > TOP + 1:
            newpage()
            story = mk(b)
            more, filled = story.place(pymupdf.Rect(X0, TOP, X1, BOT))
        story.draw(state["dev"])
        state["y"] = pymupdf.Rect(filled).y1 + 2
        guard = 0
        while more:
            tall.append((k + 1, b[:40]))
            guard += 1
            if guard > 8:
                raise RuntimeError(f"block never fits (section {k + 1}): {b[:300]}")
            newpage()
            more, filled = story.place(pymupdf.Rect(X0, TOP, X1, BOT))
            story.draw(state["dev"])
            state["y"] = pymupdf.Rect(filled).y1 + 2
writer.end_page()
writer.close()
doc = pymupdf.open(str(tmp))
font = pymupdf.Font(fontfile=str(SUBDIR / "zh-regular.ttf"))
for i, page in enumerate(doc):
    page.wrap_contents()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((36, PAGE.height - 14), FOOT_TXT, font=font, fontsize=7.5)
    tw.append((PAGE.width - 62, PAGE.height - 14), f"{i + 1} / {len(doc)}", font=font, fontsize=7.5)
    tw.write_text(page, color=(0.36, 0.42, 0.48))
final_tmp = Path(tempfile.gettempdir()) / "report30c_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "section start pages:", starts, f"{OUTFILE.stat().st_size / 1e6:.1f} MB",
      "blocks longer than a page:", tall, f"{time.time() - T_START:.0f}s")

