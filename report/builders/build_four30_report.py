"""四种方法对比报告 PDF，"每 30 分钟可以对冲一次"版（研究日志第 179 步）：local vol 神经网络（_v10，30 分钟网格上重训）、local vol delta、对称 WW 带、Zakamouline 带。

主口径（最终方案 11-11 19:48、23:48 两条）：开盘 + 7 根 30 分钟线收盘 + 收盘可以调仓；盘中成交只算手续费 + 冲击，不加半个价差；冲击按全天成交额和日波动率。
数字读 p3/final_four179/（python -m src.final_four179 run / grid / tables / consistency；图 python -m src.final_four179_figs），
网络的判据读 p3/final_nn179/criteria_ns.csv（python -m src.final_nn179 criteria v2,v10），按手取整读 lots_v10_ns.csv，模拟检验集读 table_sim_v2_v10_ns.csv，
同一口径下其他会话的结果读 p3/final_mv178c/、p3/final_mv181/。
S179_NETFAM=v2 时读 p3/final_four179_draft/（_v10 训完之前试排版），输出文件名加"_草稿"。
排版：perl -e 'alarm 300; exec @ARGV' <venv311>/bin/python -m report.build_four30_report（PyMuPDF；Python 3.11 venv；每块最多翻 8 页，整份最多 240 秒）
"""
import json
import os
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
NETFAM = os.environ.get("S179_NETFAM", "v10")
DRAFT = NETFAM != "v10"
O = P3 / ("final_four179" if not DRAFT else "final_four179_draft")
FN = P3 / "final_nn179"
FIGD = O / "figs"
OUTFILE = ROOT / "report" / ("雪球对冲_四种方法对比_每30分钟.pdf" if not DRAFT else "雪球对冲_四种方法对比_每30分钟_草稿.pdf")
# 11-12 晚用户要"完整的 pdf"，_v10 还在重训：S179_PROVISIONAL=1 排临时版（改正后的引擎 + 改正前训的 _v10 检查点，数据由 S179_CKPT_DIR=…/_v10_oldlnx 重算），文件名另起，不覆盖今晚重训后的正式版
PROV = os.environ.get("S179_PROVISIONAL", "0") != "0" and not DRAFT
if PROV:
    OUTFILE = ROOT / "report" / "exports" / "雪球对冲_四种方法对比_每30分钟_v10重训前.pdf"

if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"

INFO = json.load(open(O / "run_info.json"))
GZC, GZI = INFO["gc"], INFO["gi"]
BASE, D30 = "每日 delta｜收盘", "每 30 分钟调到 delta｜盘中"
WWC, WWI = "WW γ1000｜收盘", "WW γ1000｜盘中"
ZAKC, ZAKI = f"Zakamouline γ{GZC}｜收盘", f"Zakamouline γ{GZI}｜盘中"
NETC, NETI = f"_{NETFAM} 集成｜收盘", f"_{NETFAM} 集成｜盘中"
NET2C, NET2I = "_v2 集成｜收盘", "_v2 集成｜盘中"
NL = f"_{NETFAM}"
SHOW = {BASE: "local vol delta（只在收盘）", D30: "local vol delta（每 30 分钟）", WWC: "WW 带（只在收盘）", WWI: "WW 带（每 30 分钟）",
        ZAKC: f"Zakamouline 带 γ{GZC}（只在收盘）", ZAKI: f"Zakamouline 带 γ{GZI}（每 30 分钟）", NETC: f"神经网络 {NL}（只在收盘）", NETI: f"神经网络 {NL}（每 30 分钟）",
        NET2C: "原网络 _v2（只在收盘）", NET2I: "原网络 _v2 直接放到 30 分钟"}
MAIN = [D30, WWI, ZAKI, NETI]
G4 = ["711 1 月起息", "711 7 月起息", "711 其余月份", "另外 249 只 1 月起息"]
GC = "711 只三组合起来"

# ───────────────────────── 数据 ─────────────────────────
R = pd.read_csv(O / "scores.csv")
JD = pd.read_csv(O / "judge.csv").set_index("rule")
SN = pd.read_csv(O / "sens.csv")
MTT = pd.read_csv(O / "mt.csv").set_index("rule")
CS = pd.read_csv(O / "criteria_shape.csv").set_index("rule")
UD = pd.read_csv(O / "updown.csv")
YR = pd.read_csv(O / "years.csv", dtype={"year": str})
CK = pd.read_csv(O / "check_run.csv")
CON = pd.read_csv(O / "consistency.csv")
TR = pd.read_csv(O / "train_table.csv") if (O / "train_table.csv").stat().st_size > 5 else pd.DataFrame()
_crf = FN / "criteria_ns.csv"
CRN = pd.read_csv(_crf) if _crf.exists() else None
if CRN is not None and not (CRN.family == NETFAM).any():
    CRN = None
_lf = FN / (f"lots_{NETFAM}_ns.csv" if not DRAFT else "lots_v2_ns.csv")
LOTS = pd.read_csv(_lf) if _lf.exists() else None
VS = json.load(open(FN / "varshare_info.json"))
VW = pd.read_csv(FN / "varshare.csv")
assert float(CK.value.max()) == 0.0, CK[CK.value > 0]                 # 两套引擎逐份一样、跟第 178b 步一样
assert float(CON.max_diff_bp.dropna().max()) == 0.0, CON[CON.max_diff_bp > 0]
N_CON = int(CON.max_diff_bp.notna().sum())
SRC_OK = sorted(CON[CON.max_diff_bp.notna()].source.unique())
SRC_NA = sorted(set(CON[CON.max_diff_bp.isna()].source.unique()) - set(SRC_OK))


def sg(v, nd=1):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    v = 0.0 if abs(float(v)) < 0.5 * 10 ** -nd else float(v)                # 不印 "-0.0"
    return f"{v:+.{nd}f}"


def pc(v, nd=0):
    return f"{100 * v:.{nd}f}%"


def rv(rule, group, col):
    return float(R[(R.rule == rule) & (R.group == group)][col].iloc[0])


def rng(s, fmt="{:.2f}", pct=False):
    lo, hi = float(np.min(s)), float(np.max(s))
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: fmt.format(v))
    return f"{f(lo)}–{f(hi)}"


d4 = lambda h: " / ".join(sg(rv(h, g, "d_score")) for g in G4)
dc = lambda h: rv(h, GC, "d_score")
vsc = lambda hi, hc: " / ".join(sg(rv(hi, g, "score") - rv(hc, g, "score")) for g in G4)
vscc = lambda hi, hc: rv(hi, GC, "score") - rv(hc, GC, "score")
def be(h):
    """盘中每笔多付多少 bp 就不再四组都赢：0 和 +10bp 两点线性插值（同第 178b 步），取四组里最紧的一组；已有一组不赢时 = 0。"""
    v = []
    for g in G4:
        d0, d1 = rv(h, g, "d_score"), rv(h + "#+10bp", g, "d_score")
        v.append(0.0 if d0 <= 0 else 10 * d0 / (d0 - d1))
    return min(v)
_jf = lambda h, k: "过" if JD.loc[h, k] in (True, "True") else "不过"
jflag = lambda h, k: "—" if h == BASE else (f"集成{_jf(h, k)}；成员 {mem_c1 if k == 'crit1' else mem_c2} / 5 个过" if h == NETI else _jf(h, k))
ud = lambda h, g, half: float(UD[(UD.rule == h) & (UD.group == g) & (UD.half == half)].d_mean.iloc[0])
yr = lambda h: YR[YR.rule == h].set_index("year").d_score
N_ALL = int(sum(rv(BASE, g, "n") for g in G4))
N_GC = int(rv(BASE, GC, "n"))
members = [f"ntb_cao_s{k}_{NETFAM}" for k in range(5)]
mem_i = [f"{m}｜盘中" for m in members]
mem_c = [f"{m}｜收盘" for m in members]
mem_pass = sum(1 for m in mem_i if m in JD.index and JD.loc[m, "crit1"] in (True, "True") and JD.loc[m, "crit2"] in (True, "True"))
mem_c1 = sum(1 for m in mem_i if m in JD.index and JD.loc[m, "crit1"] in (True, "True"))
mem_c2 = sum(1 for m in mem_i if m in JD.index and JD.loc[m, "crit2"] in (True, "True"))


def sens_row(h, s):
    x = SN[(SN.rule == h) & (SN.sens == s)].iloc[0]
    return x.d_score.replace(" ", " / "), "过" if x.crit1 in (True, "True") else "不过", float(x.d_comb)


# 第 170 步判据（网络：final_nn179.criteria；Zakamouline：本报告在收盘状态上算）
if CRN is not None:
    CN = CRN[(CRN.family == NETFAM)]
    CNc, CNi = CN[CN.conv == "收盘"], CN[CN.conv == "盘中"]
    crit_net = dict(inband=rng(CNi.delta_in_band, pct=True), rho=rng(CNi.rho_half_ww), off=rng(CNi.offset_over_half), half=rng(CNi.half_med, "{:.3f}"),
                    lin=rng(CNi.linear_dev, "{:+.3f}"), sp=pc(float(CNi.seed_spread_gt1.iloc[0])), sp_c=pc(float(CNc.seed_spread_gt1.iloc[0])),
                    iin=rng(CNi.intra_delta_in_band, pct=True), irho=rng(CNi.intra_rho_half_ww), ioff=rng(CNi.intra_offset_over_half),
                    c1=int(CNi.c1.sum()), c3=bool(CNi.c3.all()), c4=int(CNi.c4.sum()), ok=int(CNi.reasonable.sum()))
else:                                                              # 草稿：只有收盘状态上的带（本报告算的），判据 1、3 待算
    cm = CS[CS.index.str.startswith(f"_{NETFAM} 种子")]
    crit_net = dict(inband=rng(cm.inband, pct=True), rho=rng(cm.rho), off=rng(cm.offset), half=rng(cm.half_med, "{:.3f}"), lin="（待算）", sp="（待算）", sp_c="（待算）",
                    iin="（待算）", irho="（待算）", ioff="（待算）", c1=0, c3=False, c4=int(((cm.inband >= 0.5) & (cm.rho >= 0.3) & (cm.offset <= 0.25)).sum()), ok=0)
cz = CS.loc[ZAKC]
ens_row = CS[CS.index.str.contains("集成")].iloc[0]
ZAK_OK = bool(cz.inband >= 0.5 and cz.rho >= 0.3 and cz.offset <= 0.25)
NET_OK = crit_net["ok"] == 5

# 同一口径下其他会话的结果：第 178c 步、第 181 步（四组顺序按它们的 GROUPS_LATE：711 1 月 / 711 7 月 / 另外 249 / 711 其余 → 换成本报告的顺序）
def _reorder(s):
    v = s.split()
    return " / ".join([v[0], v[1], v[3], v[2]]) if len(v) == 4 else s


# WW γ1000｜盘中加不加价差平均差多少（本报告 run 存的 #价差 变体；只用来说明核对为什么有效）
_d = [np.load(O / f"pnl_{nm_}.npz", allow_pickle=True) for nm_ in ("sb_final_real", "sb_final_fresh")]
_sc = lambda x: x.astype(float) * (1e4 if np.nanmax(np.abs(x)) < 10 else 1.0)
SPD = [float(np.mean(_sc(z[f"c|{WWI}#价差"]) - _sc(z[f"c|{WWI}"]))) for z in _d]
SPD_ALL = float(np.mean(np.concatenate([_sc(z[f"c|{WWI}#价差"]) - _sc(z[f"c|{WWI}"]) for z in _d])))
# 同一批窗口（真实合约 711 只 1 月 + 7 月）上网络比 WW，跟模拟检验集同一批窗口
_g = _d[0]["grp"]; _m = np.isin(_g, ["711 1 月起息", "711 7 月起息"])
_s15 = lambda k: float(_sc(_d[0][f"p|{k}"])[_m].mean() - 1.5 * _sc(_d[0][f"p|{k}"])[_m].std())
REAL17 = _s15(NETI) - _s15(WWI)
# 多重检验（第 152c 步，final/mt152c）：本报告的规则名 → 多重检验里的名字（收盘版去重时并到了已有方法上，看 aliases.csv）
MTD = ROOT / "outputs" / "stocks" / "grid711" / "final" / "mt152c"
MT_OK = (MTD / "stepm_l12.csv").exists() and not DRAFT
if MT_OK:
    _al = pd.read_csv(MTD / "aliases.csv"); _al = dict(zip(_al.config, _al.same_as))
    _st = {b_: pd.read_csv(MTD / f"stepm_l{b_}.csv").set_index("method") for b_ in (6, 12, 24)}
    _mc = pd.read_csv(MTD / "mcs_l12.csv").set_index("method")
    _mtname = {NETC: None, D30: "每 30 分钟调到 delta｜盘中"}
    def mt_flag(h, what):
        if h == NETC:
            return "（没放进）"
        m = _al.get(h, h)
        if what == "stepm":
            return " / ".join("是" if bool(_st[b_].loc[m, "superior"]) else "否" for b_ in (6, 12, 24))
        return "是" if bool(_mc.loc[m, "in_R"]) else "否"
    _s12 = _st[12]
    MT_CRIT = float((_s12[_s12.superior].t.min() + _s12[~_s12.superior].t.max()) / 2)
    _nm = pd.read_csv(MTD / "new_methods.csv"); _nm = _nm[_nm.same_as.isna()]
    _sig = _nm[_nm.stepm_l12 | _nm.stepm_l24].method.tolist()
    MT_NOTE = ("新加的每 30 分钟方法里，StepM 显著的只有：" + "、".join(_sig) + "（块长 6 不显著；它是有限速度规则，盘中一点一点往带里走，每笔都按全天成交额算冲击，冲击被少算：冲击 / 手续费之比 0.35–0.46，WW γ1000｜盘中 0.41–0.53；研究日志第 152c 步）。" if _sig else "新加的每 30 分钟方法在 StepM 下都不显著。") + "_v10 的收盘版是描述，没放进多重检验。"
else:
    mt_flag = lambda h, what: "—"
    MT_CRIT, MT_NOTE = float("nan"), "（第 152c 步还没有结果。）"
if PROV and MT_OK:
    MT_NOTE += "（临时版：第 152c 步要跑约 4 小时，这一版没有重跑。StepM、MCS 是 254 个方法一起算的，所以临界值和每一行显著与否都来自上午那次，那次网络用的是改正前的序列（当时网络每 30 分钟版块长 12 的 t 是 1.43）；表里的 t 是本版按改正后的结果重算的。）"

# 模拟检验集（final_nn179 eval sim）：比每日 delta｜收盘的得分差
_sf = FN / f"table_sim_v2_{NETFAM}_ns.csv"
SIM = None
if _sf.exists():
    _t = pd.read_csv(_sf)
    _t["g"] = _t["sample"].astype(str) + " " + _t["kind"].astype(str)
    _b = _t[_t.rule == "每日 delta"].set_index("g").score
    SIM_G = list(_b.index)
    SIM = {r: (_t[_t.rule == r].set_index("g").score - _b).reindex(SIM_G) for r in _t.rule.unique()}
    SIM_LAB = {"每 30 分钟调到 delta": SHOW[D30], "对称 WW 带": SHOW[WWC], "WW γ1000 + 盘中": SHOW[WWI],
               f"_{NETFAM} 集成｜收盘": SHOW[NETC], f"_{NETFAM} 集成｜盘中": SHOW[NETI], "_v2 集成｜盘中": "原网络 _v2 直接放到 30 分钟"}
    SIM_GC = [g for g in SIM_G if "三组合起来" in g][0]
    sim_net_ww = float(SIM[f"_{NETFAM} 集成｜盘中"][SIM_GC] - SIM["WW γ1000 + 盘中"][SIM_GC])

OTHER = []
# 第 178b 步：按早期样本选出的带（雪球，同一口径），加上事先定的 LMKW η1000；WW γ1000、Zakamouline γ30 本报告主表里已有
_jb = P3 / "final_intraday178b" / "judge_sb.csv"
if _jb.exists():
    J_ = pd.read_csv(_jb)
    J_ = J_[((J_.selected == True) | J_.rule.str.startswith("LMKW η1000｜")) & ~J_.rule.isin([BASE, D30, WWC, WWI])]
    J_ = J_.assign(_o=-J_.d_score_711).sort_values("_o")
    OTHER.append(("第 178b 步（公式带，盘中版按 2016–2020 早期样本选参数；LMKW η1000 是事先定的）",
                  [[r.rule, _reorder(r.d_score), f"{r.d_score_711:+.1f}", "过" if r.crit1_score in (True, "True") else "不过",
                    "过" if r.crit2_direction in (True, "True") else "不过", _reorder(r.vs_close) if isinstance(r.vs_close, str) else "—"] for r in J_.itertuples()]))
else:
    OTHER.append(("第 178b 步（公式带）", None))
for step, d in (("第 178c 步（最小方差 delta：Hull–White 2017、放宽的 Hull–White）", P3 / "final_mv178c"), ("第 181 步（雪球另外 3 个回归）", P3 / "final_mv181")):
    f = d / "judge.csv"
    if not f.exists():
        OTHER.append((step, None))
        continue
    J_ = pd.read_csv(f)
    J_ = J_[~J_.rule.isin([BASE, D30, WWC, WWI])]
    OTHER.append((step, [[r.rule, _reorder(r.d_score), f"{r.d_score_711:+.1f}", "过" if r.crit1 in (True, "True") else "不过", "过" if r.crit2 in (True, "True") else "不过",
                          _reorder(str(r.vs_own_close)) if isinstance(r.vs_own_close, str) else "—"] for r in J_.itertuples()]))

# ───────────────────────── 排版小工具（同 build_four_report.py） ─────────────────────────
CSS = """
@font-face {font-family: zh; src: url("FREG");}
@font-face {font-family: zh; font-weight: bold; src: url("FBOLD");}
* {font-family: zh;}
body {font-size: 10.2px; color: #1b2a3a; line-height: 1.62;}
h1 {font-size: 19px; font-weight: bold; margin: 0 0 6px 0; color: #1b2a3a;}
h2 {font-size: 14.5px; font-weight: bold; margin: 10px 0 5px 0; color: #1b2a3a;}
h3 {font-size: 11.5px; font-weight: bold; margin: 8px 0 3px 0; color: #24435e;}
p {margin: 0 0 6px 0;}
.sub {color: #52514e; font-size: 9.5px; margin-bottom: 8px;}
.note {color: #52514e; font-size: 8.8px; line-height: 1.5;}
.cap {color: #52514e; font-size: 8.8px; margin: 2px 0 10px 0; line-height: 1.5;}
.lead {background-color: #eef3f6; padding: 7px 10px; margin: 4px 0 8px 0;}
.key {background-color: #fdf1ea; padding: 7px 10px; margin: 6px 0 8px 0;}
.eg {background-color: #f2f7ee; padding: 7px 10px; margin: 6px 0 8px 0;}
ul {margin: 0 0 6px 0; padding-left: 15px;}
li {margin-bottom: 3px;}
table {border-collapse: collapse; margin: 4px 0 8px 0;}
th {background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 9px; padding: 3px 6px;}
td {font-size: 9px; padding: 2px 6px; border-bottom: 0.5px solid #d5dce3; vertical-align: top;}
td.n {text-align: right;}
tr.hl td {background-color: #fde8dd;}
table.small th, table.small td {font-size: 8px; padding: 1px 4px; line-height: 1.25;}
table.wide {width: 100%;}
code {font-size: 9px;}
"""


def table(head, body, cls="", text_cols=1, hl=None):
    h = "".join(f"<th>{c}</th>" for c in head)
    out = []
    for i, r in enumerate(body):
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        c_ = hl(i, r) if hl else ""
        out.append(f'<tr class="{c_}">{tds}</tr>' if c_ else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def fig(name, width, cap):
    return f'<div><img src="{name}" style="width: {width}px"/><p class="cap">{cap}</p></div>'


def ul(items):
    return "<ul>" + "".join(f"<li>{x}</li>" for x in items) + "</ul>"


better = lambda v: "高" if v > 0 else "低"
sections = []
best = max(MAIN, key=dc)
second = max([h for h in MAIN if h != best], key=dc)
# 11-13 00:04 独立核对：网络的数是 5 个成员的集成，结论里写成员的范围；第 178b 步盈亏平衡按它的敏感性表算，不再写死＂约 1–5bp＂
MEM_I = [f"ntb_cao_s{k}_{NETFAM}｜盘中" for k in range(5)]
MEM_D = [rv(m, GC, 'd_score') for m in MEM_I if ((R.rule == m) & (R.group == GC)).any()]
def be178():
    f_ = P3 / 'final_intraday178b' / 'sens_sb.csv'
    if not f_.exists():
        return None
    s_ = pd.read_csv(f_); s_['g'] = s_['sample'].astype(str) + '|' + s_.kind
    b_ = s_[(s_.rule == '每日 delta｜收盘') & (s_.variant == '主口径')].set_index('g').score
    out = []
    for r_ in s_.rule.unique():
        if not r_.endswith('盘中') or r_.startswith('每 30'):
            continue
        d0 = s_[(s_.rule == r_) & (s_.variant == '主口径')].set_index('g').score - b_
        d1 = s_[(s_.rule == r_) & (s_.variant == '滑点 +10bp')].set_index('g').score - b_
        out.append(min(0.0 if d0[g] <= 0 else 10 * d0[g] / (d0[g] - d1[g]) for g in b_.index))
    return (min(out), max(out), len(out))
BE178 = be178()
BE178_TXT = f"{BE178[0]:.1f}–{BE178[1]:.1f}bp" if BE178 else "1–5bp"
def mcs_txt():  # 11-12 23:52：三个都在 MCS 里时原来会排成＂没有：没有＂
    i_ = [SHOW[h] for h in (WWI, ZAKI, NETI) if mt_flag(h, 'mcs') == '是']
    o_ = [SHOW[h] for h in (WWI, ZAKI, NETI) if mt_flag(h, 'mcs') != '是']
    if not o_:
        return '块长 12 的 MCS 里三种都在'
    return '块长 12 的 MCS 里有：' + ('、'.join(i_) or '没有') + '，不在的：' + '、'.join(o_)

# ───────────────────────── 封面 + 一页结论 ─────────────────────────
draft_box = ('<div class="key"><b>草稿</b>：网络这一列现在是原来的 _v2（_v10 还在训），数字都是每个数据集抽约 300 份算的，只为试排版，不能引用。</div>'
             if DRAFT else "")
prov_box = ('<div class="key"><b>临时版（11 月 12 日晚）</b>：11-12 下午独立核对查出，网络在合约结束那天（敲出或到期当天）的盘中输入 ln(S/S0) 被错清成 0，'
            '实际输入成了 ln(盘中价 / 当天收盘价)，等于提前用到了当天收盘价。评价引擎已改正，本版的数字都按改正后的引擎重算；'
            'WW 带、Zakamouline 带、local vol delta 和网络的收盘版不受影响，变的只有网络的每 30 分钟版（_v10，以及对照用的原网络 _v2：三组合起来 +10.0 → +9.9bp）。'
            f'网络 {NL} 这一列用的仍是改正前训出来的 5 个检查点（训练时也带着这个错误）；5 个种子正按改正后的引擎从头重训，'
            '训完（预计 11-13 凌晨）会自动重排正式版，网络的数字还会变。第 5.5 节的多重检验这一版没有重跑（见那一节）。</div>'
            if PROV else "")
sections.append(f"""
<h1>卖出雪球的对冲，每 30 分钟可以调一次：local vol 神经网络、local vol delta、WW 带、Zakamouline 带，四种方法对比</h1>
<p class="sub">研究日志第 179 步（11 月 12 日）· 只描述，不改判定、不改推荐 · 711 只深市个股 + 另外 249 只检验 · 主口径 = 开盘 + 7 根 30 分钟线收盘 + 收盘可以调仓；成本 = 手续费（买万 2 / 卖万 7）+ 冲击（Y = 0.2，按全天成交额），盘中不加半个价差；涨跌停价不能交易 · 推荐由带教定</p>
{draft_box}{prov_box}
<div class="lead"><b>一句话</b>：同一批 2021 年以后的真实合约、同一个损益函数，四种方法都允许每 30 分钟调一次。711 只三组合起来，比"local vol delta 只在收盘调"的得分差：WW 带 {sg(dc(WWI))}bp，Zakamouline 带 {sg(dc(ZAKI))}bp，神经网络 {NL} {sg(dc(NETI))}bp（5 个成员的集成；成员单独 {min(MEM_D):+.1f} 到 {max(MEM_D):+.1f}），local vol delta 每 30 分钟都调 {sg(dc(D30))}bp。四组都赢的（判定 1）：{"、".join(SHOW[h] + (f"（5 个成员的集成；单个成员只有 {mem_c1} 个过）" if h == NETI else "") for h in MAIN if JD.loc[h, "crit1"] in (True, "True")) or "没有"}。合理性：WW 按构造围着 δ；Zakamouline {"按判据合理" if ZAK_OK else "按判据不合理"}；神经网络 5 个成员里 {crit_net["ok"]} 个过全部判据。</div>
<h2>要点</h2>
{ul([
 f"<b>口径</b>：最终方案 11-11 19:48（每 30 分钟可以对冲一次）、23:48（盘中只算手续费 + 冲击，不加半个价差，冲击按全天成交额）两条。四种方法、基准都用这个口径；逐份损益跟第 178b、178c、181 步存下来的一模一样（第 10 章，{N_CON} 项核对都差 0）。",
 f"<b>四种方法</b>：local vol delta = 调到局部波动表里的 delta；WW 带 = 围着它画 Whalley–Wilmott 带，出带才调；Zakamouline 带 = 中心、宽度按 Zakamouline 2005 的公式；local vol 神经网络 = Imaki 等 2021 的不交易带网络，在局部波动模拟器上、按同样的 30 分钟规则重训（{NL}，5 个种子）。每 30 分钟检查一次，盘中查表只用昨天收盘的状态加盘中价格。",
 f"<b>成绩</b>（四组 = 711 只 1 月 / 7 月 / 其余月份 / 另外 249 只，比 local vol delta 只在收盘）：WW {d4(WWI)}；Zakamouline {d4(ZAKI)}；网络 {d4(NETI)}；每 30 分钟调到 delta {d4(D30)}（第 5 章）。",
 f"<b>每 30 分钟有没有用</b>（同一条规则，每 30 分钟版减只在收盘版，711 只三组合起来）：WW {sg(vscc(WWI, WWC))}、Zakamouline {sg(vscc(ZAKI, ZAKC))}、网络 {sg(vscc(NETI, NETC))}、delta {sg(vscc(D30, BASE))}bp（第 5.3 节）。",
 f"<b>网络 vs WW 带</b>（都每 30 分钟）：网络四组比 WW {JD.loc[NETI, 'd_vs_wwi'].replace(' ', ' / ')}bp，合起来 {sg(dc(NETI) - dc(WWI))}bp。",
 f"<b>好处从哪来</b>（三组合起来，第 5.2 节）：WW 带的 {sg(dc(WWI))}bp 里，标准差降低贡献 {sg(rv(WWI, GC, 'vol'))}；网络的 {sg(dc(NETI))}bp 里，不含成本的均值差贡献 {sg(rv(NETI, GC, 'gross'))}，标准差降低只贡献 {sg(rv(NETI, GC, 'vol'))}。均值差是持仓偏离 δ 在这段行情里多赚的，按＂不押方向＂不算对冲变好。",
 (f"<b>模拟和真实</b>（第 8 章）：在网络训练用的局部波动模拟检验集上，网络（每 30 分钟）比 WW 带（每 30 分钟）高 {sg(sim_net_ww)}bp（711 只 1 月 + 7 月）；同一批窗口的真实合约上是 {sg(REAL17)}bp（711 只三组合起来是 {sg(dc(NETI) - dc(WWI))}bp）。网络在模拟里的优势没有搬到真实行情。" if SIM is not None else "<b>模拟和真实</b>：模拟检验集还没有结果。"),
 f"<b>敏感性</b>：盘中每笔加 10bp 时，过判定 1 的：{'、'.join(SHOW[h] for h in MAIN if SN[(SN.rule == h) & (SN.sens == '+10bp')].crit1.iloc[0] in (True, 'True')) or '没有'}（第 6 章）。第 178b 步的 7 条盘中带按 0 和 +10bp 两点插值：盘中每笔只要多付约 {BE178_TXT}（看规则，四组里最紧的一组），就不再四组都赢；本报告同样插值：WW {be(WWI):.1f}、Zakamouline {be(ZAKI):.1f}、网络 {be(NETI):.1f}bp。",
 (f"<b>多重检验</b>（第 152c 步，254 个方法，第 5.5 节）：每 30 分钟的 WW 带、Zakamouline 带、网络在 StepM 下都不显著好于基准（块长 12 的 t {min(MTT.loc[h, 't12'] for h in (WWI, ZAKI, NETI)):.2f}–{max(MTT.loc[h, 't12'] for h in (WWI, ZAKI, NETI)):.2f}，临界值约 {MT_CRIT:.2f}）；{mcs_txt()}；只在收盘的 WW 带在块长 12、24 下显著（t {MTT.loc[WWC, 't12']:.2f}）。{'临时版：StepM、MCS 是上午（改正前）那次算的，这一版没有重跑。' if PROV else ''}" if MT_OK else "<b>多重检验</b>：第 152c 步还没有结果。"),
 f"<b>第 178b 步（另一个会话，同一口径）</b>：按早期样本选参数时，WW 带的盘中版选的是 γ100，711 只三组合起来 +16.4bp，比本报告事先定的 γ1000（+14.5）略高；判定的 7 条盘中带都过判定 1、其中 6 条也过判定 2（第 10 章）。雪球推荐要不要换成盘中版，待用户、带教定。",
])}
<p class="note">数字出处：研究日志第 146、149、151b、152c、170、176、178b、178c、179 步；本报告新算的部分在 src/final_four179.py（输出 p3/final_four179/）。
AI 协助：代码、图和文字由 Claude（Anthropic）在用户指导下完成，另起子任务独立核对。</p>
""")

# ───────────────────────── 1 规则 ─────────────────────────
sections.append(f"""
<h1>1 四种方法，每 30 分钟怎么调</h1>
<p>卖方卖出 1 年期雪球（敲入 75% 每日观察，敲出 100% 每月观察），用标的股票对冲。δ 都指局部波动表（Stutzer 倾斜曲面，第 146 步）在当前状态下查出来的 delta；持仓单位 = 名义本金的倍数。</p>
{table(["", "local vol delta", "WW 带", "Zakamouline 带", "local vol 神经网络"], [
 ["每个检查点做什么", "调到 δ（基准只在收盘调；另报每个检查点都调）", "持仓在 [δ − h, δ + h] 里不动，出带调到带边", "持仓在 [δ̃ − H, δ̃ + H] 里不动，出带调到带边", "持仓 = 把上一个检查点的持仓夹到网络给的 [下沿, 上沿] 里"],
 ["中心", "δ", "δ", "δ̃ = 波动调成 σ√(1 ± K) 后查表的 delta", "δ（下沿 δ − a、上沿 δ + b，a、b 由网络算）"],
 ["宽度", "0", "h = (1.5 × λ × S × Γ² / γ)^(1/3)，λ = 平均费率万 4.5", "H = 1.08 λ^0.31 σ^(−0.25) (|Γ|/γ)^0.5 + λ / (γ S σ² τ)", "网络学出来的（4 层 × 32 节点）"],
 ["参数", "—", "γ = 1000（事先定的对照）", f"γ：收盘版 {GZC}、每 30 分钟版 {GZI}（第 178b 步在 2016–2020 早期样本上按得分选的）", f"在模拟器上按 30 分钟规则训练（第 3 章）"],
 ["出处", "局部波动模型（Dupire 1994 的思路）", "Whalley &amp; Wilmott 1997（公式据 Zakamouline 2005 式 (12)、Luoma 2010 式 (19)）", "Zakamouline 2005 式 (20)–(22)（搬到雪球的最小改动见第 151b 步）", "Imaki 等 2021 官方代码；训练目标 Cao 等 2021"],
], cls="small wide", text_cols=5)}
<h2>1.1 每 30 分钟的规则（四种方法一样）</h2>
{table(["", "设定", "出处"], [
 ["检查点", "开盘价，10:00、10:30、11:00、11:30、13:30、14:00、14:30 这 7 根 30 分钟线的收盘价，再加收盘，一天 9 次", "最终方案 11-11 19:48（带教 11-11＂盘中就可以去提前对冲＂；用户＂以后的规则就是每30分钟可以对冲一次＂）"],
 ["盘中用的状态", "价格用盘中价；其余（剩余期限、vol、是否敲入、gamma 等）用昨天收盘的。网络的输入 = 盘中的 ln(S/S0) + 昨天收盘的其余 4 个", "第 176、178 步"],
 ["盘中成本", "手续费 + 冲击，不加半个价差；冲击公式同收盘那一笔（全天 20 日平均成交额、当天日波动率）", "最终方案 11-11 23:48（用户＂你不要考虑什么价差了＂，冲击选＂Whole day＂）；冲击形式 Bucci 等 2019"],
 ["涨跌停", "盘中价在涨停价买不进、在跌停价卖不出；收盘涨停不能买、跌停不能卖", "带教 11-01"],
 ["其他", "持仓上限 2 倍名义本金；最多 7 天不调（检查点上有成交就算调过）；敲出或到期当天平掉", "带教；第 73 步"],
], cls="small wide", text_cols=3)}
<h2>1.2 怎么比</h2>
{ul([
 f"样本：2021 年以后起息、没参与任何训练和选参数的真实合约，共 {N_ALL:,} 份，四组：711 只 1 月起息、7 月起息、其余月份，另外 249 只 1 月起息（这 249 只股票从不参与训练、拟合）。＂三组合起来＂= 711 只的前三组，共 {N_GC:,} 份。",
 "得分 = 每份合约损益的均值 − 1.5 × 标准差（bp / 份，Cao 等 2021 的 c = 1.5）；＂得分差＂= 方法 − local vol delta 只在收盘调，正的更好。基准仍用只在收盘调的 delta，方便跟以前的结果对照。",
 "判定 1：四组得分都比基准高；判定 2：四组的方向斜率（每份合约损益对股价自身涨跌的回归斜率）绝对值都不比基准大（第 147 步登记）。",
 "合理性：第 170 步登记的判据（带里有 δ 的天 ≥ 50%、带宽跟 WW 半宽的秩相关 ≥ 0.3、带中点偏离 δ ≤ 半宽的 25%、种子分歧大的天 ≤ 20%、已敲入深跌区持仓偏离 δ ≤ 0.03）。",
])}
""")

# ───────────────────────── 2 基准 ─────────────────────────
b0, b1 = R[(R.rule == BASE) & (R.group == GC)].iloc[0], R[(R.rule == D30) & (R.group == GC)].iloc[0]
sections.append(f"""
<h1>2 基准：local vol delta</h1>
<p>local vol delta 是 WW 带和网络的中心、Zakamouline 带的出发点。只在收盘调是基准；每个检查点都调到 δ 是另一个极端：对冲误差最小，成本最高。</p>
{table(["711 只三组合起来", "只在收盘调（基准）", "每 30 分钟都调"], [
 ["份数", f"{int(b0.n):,}", f"{int(b1.n):,}"], ["每份损益的均值", f"{b0['mean']:.1f}bp", f"{b1['mean']:.1f}bp"], ["标准差", f"{b0.sd:.0f}bp", f"{b1.sd:.0f}bp"],
 ["得分（均值 − 1.5 × 标准差）", f"{b0.score:.1f}bp", f"{b1.score:.1f}bp"], ["成本（手续费 + 冲击）", f"{b0.cost:.1f}bp（{b0.cost_fee:.1f} + {b0.cost_imp:.1f}）", f"{b1.cost:.1f}bp（{b1.cost_fee:.1f} + {b1.cost_imp:.1f}）"],
 ["有成交的天", f"{b0.trade_days:.1f} 天 / 份", f"{b1.trade_days:.1f} 天 / 份（盘中有成交 {b1.intra_days:.1f} 天）"], ["成交额", f"{b0.turnover:.2f} 倍名义本金", f"{b1.turnover:.2f} 倍名义本金"],
 ["最差 5% 的平均", f"{b0.cvar5:.0f}bp", f"{b1.cvar5:.0f}bp"],
], cls="small")}
<p class="note">标准差远大于均值：卖雪球的风险主要来自敲入，对冲只能减一部分。每 30 分钟都调，标准差降了 {b0.sd - b1.sd:.0f}bp，但成本多了 {b1.cost - b0.cost:.0f}bp，得分差 {sg(dc(D30))}bp。带的作用就是在这两头之间取舍。</p>
""")

# ───────────────────────── 3 网络 ─────────────────────────
if len(TR):
    trs = TR.sort_values("net")
    tr_tab = table(["成员", "选中的轮次", "验证集损失（bp）", "验证集均值", "验证集标准差", "用时（小时）", "峰值内存"],
                   [[r.net, str(int(r.chosen)), f"{r.val_loss_bp:.1f}", f"{r.val_mean_bp:.1f}", f"{r.val_sd_bp:.1f}", f"{r.sec / 3600:.1f}", f"{r.peak_mb / 1024:.1f}GB"] for r in trs.itertuples()], cls="small")
    tr_note = f"5 个成员的验证集损失相差 {trs.val_loss_bp.max() - trs.val_loss_bp.min():.1f}bp。"
else:
    tr_tab, tr_note = "<p>（草稿：_v10 还在训，这张表训完后填。）</p>", ""
NOTE_TRAIN = (f"上表是 11-12 02:27–02:31 起训的那一版 {NL}（改正结束日输入之前训的）；改正后的 5 个种子 11-12 17:31 起从头重训，训完换成新的一版。" if PROV else
              f"{NL} 是 11-12 下午第 183 步核对时查出结束日盘中输入有误（研究日志 17:23 记）、改正引擎以后，按用户 17:29 定的重训，5 个种子 17:31–17:35 起从头重训、23:27 训完的一版（研究日志第 179 步再改登记）。")
vw = VW.iloc[:, -1].values if VW.shape[1] > 1 else VW.values.ravel()
sections.append(f"""
<h1>3 local vol 神经网络 {NL} 是怎么训出来的</h1>
<p>跟第 177 步报告里的 _v2 只差一处：训练时也按＂每 30 分钟可以调一次＂算损益，所以模拟器要多出一天里的 8 个盘中价格。其余（结构、输入、目标函数、训练数据的收盘价、种子、轮数、怎么挑检查点）都跟 _v2 一样。</p>
{table(["", "设定", "出处 / 理由"], [
 ["结构", "Imaki 等 2021 的不交易带网络：5 个输入 → 4 个隐藏层 × 32 节点 → 2 个数 w₀、w₁；下沿 = δ − leaky_relu(w₀)，上沿 = δ + leaky_relu(w₁)；新持仓 = 把上一个检查点的持仓夹到 [下沿, 上沿] 里。δ 是带的中心，不是输入；gamma 没给网络", "官方代码 github.com/pfnet-research/NoTransactionBandNetwork"],
 ["输入", "ln(S/S0)、剩余期限、vol（blended HV）、是否已敲入、离下一个敲出观察日；盘中检查点上 ln(S/S0) 用盘中价，其余用昨天收盘的", "第 149 步；盘中的规则同第 178 步"],
 ["目标函数", "成本均值 + 1.5 × 成本标准差（成本 = −每份合约的对冲损益），跟评价的得分是同一个目标", "Cao 等 2021 式 (5)"],
 ["损益", "同评价：每 30 分钟检查、手续费 + 冲击（盘中不加价差）、涨跌停、2 倍上限、7 天规则，全程可微；按天做梯度检查点省内存（数值不变）", "第 179 步（final_nn179.pnl；跟第 176、178 步的引擎逐份一样）"],
 ["训练数据", "16,449 份模拟合约（711 只 × 2016–2020 年 1 月、2018–2020 年 7 月起息的窗口 × 3 个随机种子）；收盘价 = _v2 的模拟路径（局部波动、风险中性）；成交额、涨跌幅限制用这只股票真实的", "第 149 步"],
 ["盘中价格", f"收盘之间用布朗桥按＂方差时间＂插 8 个点：一天的方差按 9 段（隔夜 + 8 段）分，份额用 {VS['stocks']} 只股票 2016–2020 年的 30 分钟线估（{VS['stock_days']:,} 个股票日，去掉除权日）；盘中价碰到涨跌停价就截住", "Glasserman 2004 第 3.1 节；Andersen &amp; Bollerslev 1997 的日内周期做法"],
 ["验证集 / 检验集", "验证集：同样的窗口、随机种子 3（5,483 份）；模拟检验集：2021 年以后的窗口、随机种子 4（8,352 份，第 8 章）", "—"],
 ["训练", "每轮随机抽 1 万份，Adam、学习率 1e-3，1000 轮；第 200 / 500 / 1000 轮存检查点，按验证集损失挑", "同 _v2（第 147 步）"],
 ["种子", "5 个（初始化 42 + k、抽样 1000 + k）；集成 = 5 个成员在同一状态、同一上一个持仓下的输出取平均", "同 _v2"],
], cls="small wide", text_cols=3)}
{fig("varshare.png", 640, "图 3.1 布朗桥用的日内方差份额：一天（上一个收盘到这个收盘）的平方收益里，每段占多少。开盘那一跳（隔夜）和第一个半小时最大。")}
{fig("train.png", 760, "图 3.2 左：训练损失（每轮 1 万份，20 轮滑动平均）；右：验证集上 3 个检查点的损失。")}
{tr_tab}
<p class="note">{tr_note}{NOTE_TRAIN}</p>
<h2>3.1 模拟器跟真实行情差在哪</h2>
{ul([
 "模拟器里涨跌停天数约是真实的十分之一，没有跳空、没有波动聚集（第 149 步研究前反思）；盘中价格是布朗桥插的，日内方差份额对，但没有日内的跳和成交量。",
 "模拟器里对冲者的 vol 整条路径不变；真实回测里 vol 每天更新。",
 "模拟器是风险中性的：股价没有漂移，网络学到的偏离在模拟里不会因为押方向赚钱。",
])}
""")

# ───────────────────────── 4 合理性 ─────────────────────────
sections.append(f"""
<h1>4 合理性（第一步）：三种带围不围着 δ</h1>
<p>先看带的形状讲不讲得通，再看成绩。理论参照（Whalley–Wilmott 1997、Imaki 等 2021 图 3）：带应围着无成本的 delta，宽窄跟 gamma 一起变，种子之间一致。带只跟状态有关，收盘和盘中检查点用的是同一个函数（盘中只是价格换成盘中价）。</p>
{fig("grid_abs.png", 760, f"图 4.1 人造网格（只改 S/S0；第 157 天、剩余 0.38 年，vol、票息取 2021 年以后真实状态的中位数）：δ 和三种带的绝对位置。点线 = 敲入线 0.75、敲出线 1.0。")}
{fig("grid_rel.png", 760, f"图 4.2 同一个人造网格，减去 δ 以后看带本身：浅蓝底 = WW 带，橙线 = Zakamouline 带（γ{GZC}），紫细线 = 神经网络 {NL} 每个种子的上下沿。")}
{fig("real_binned.png", 760, f"图 4.3 2021 年以后真实合约日，按状态（没敲入 / 已敲入 × 剩余期限）和价格分箱的中位数，都相对 δ：浅蓝底 = WW 带，橙线 = Zakamouline 带，紫虚线 = 网络带（5 个种子的中位数），点 = 收盘持仓（当天盘中调过以后）。")}
<h2>4.1 判据</h2>
{table(["判据（第 170 步）", "WW 带", f"Zakamouline 带（γ{GZC}）", f"神经网络 {NL}（5 个成员）", "门槛"], [
 ["δ 在带里的天（收盘状态）", "100%（按构造）", pc(cz.inband), crit_net["inband"] + f"（集成的交集带 {pc(ens_row.inband)}）", "≥ 50%"],
 ["带宽跟 WW 半宽的秩相关", "1（按构造）", f"{cz.rho:.2f}", crit_net["rho"], "≥ 0.3"],
 ["带中点偏离 δ ÷ 半宽", "0（按构造）", f"{cz.offset:.2f}", crit_net["off"], "≤ 0.25"],
 ["种子分歧超过一个 WW 半宽的天", "—（公式）", "—（公式）", crit_net["sp"], "≤ 20%"],
 ["已敲入深跌区持仓偏离 δ", "—", "—", crit_net["lin"], "|·| ≤ 0.03"],
 ["盘中检查点上：δ 在带里 / 秩相关 / 中点偏离", "100% / 1 / 0", "—", f"{crit_net['iin']} / {crit_net['irho']} / {crit_net['ioff']}", "（描述）"],
 ["半宽中位数", f"{CS.loc[WWC].half_med:.3f}", f"{cz.half_med:.3f}", crit_net["half"], "—"],
 ["合理？", "是", "是" if ZAK_OK else "否", f"{crit_net['ok']} / 5 个成员过全部判据", ""],
], cls="small wide", text_cols=5)}
<p class="note">2021 年以后真实合约日（存续日，不含第 0 天和结束日）。网络的持仓按它自己的规则（每 30 分钟）算；判据算法同第 170 步（src/final_nn179.py criteria）。集成实际的不交易区是 5 个成员带的交集：δ 在交集里的天 {pc(ens_row.inband)}，交集为空的天 {pc(ens_row["empty"])}（这时集成每个检查点都会有一点成交）。盘中检查点上的判据每个数据集抽 10 万个合约日，只作描述。</p>
""")

# ───────────────────────── 5 成绩 ─────────────────────────
rows = []
for g in G4 + [GC]:
    for h in [BASE] + MAIN:
        r = R[(R.rule == h) & (R.group == g)].iloc[0]
        rows.append([g if h == BASE else "", SHOW[h], f"{r.score:.1f}", "—" if h == BASE else sg(r.d_score), f"{r['mean']:.1f}", f"{r.sd:.1f}", f"{r.cost:.1f}", f"{r.trade_days:.1f}",
                     f"{r.intra_days:.1f}", "—" if h == BASE else sg(r.d_cvar5)])
sections.append(f"""
<h1>5 成绩：2021 年以后的真实合约</h1>
{fig("scores.png", 760, "图 5.1 左：比 local vol delta 只在收盘调的得分差（bp / 份），四组和 711 只三组合起来；斜线 = 原网络 _v2 不重训直接放到 30 分钟（对照）。右：三组合起来的得分差拆成三块：省下的成本 + 不含成本的均值差 − 1.5 × 标准差差（恒等式；菱形 = 合计）。")}
{table(["组", "方法", "得分", "得分差", "均值", "标准差", "成本", "有成交的天", "盘中有成交的天", "最差 5% 差"], rows, cls="small", text_cols=2)}
<p class="note">bp / 份；得分差、最差 5% 差都是方法 − local vol delta 只在收盘调（正 = 好）。原网络 _v2 不重训、直接放到 30 分钟：四组 {d4(NET2I)}，合起来 {sg(dc(NET2I))}。</p>
<h2>5.1 判定（第 147 步登记）</h2>
{table(["", "四组得分差", "判定 1（四组都赢）", "四组方向斜率", "判定 2", f"比 WW 带（每 30 分钟）"], [
 [SHOW[h], JD.loc[h, "d_score"].replace(" ", " / "), jflag(h, "crit1"), JD.loc[h, "slope"].replace(" ", " / "), jflag(h, "crit2"), "—" if h == WWI else JD.loc[h, "d_vs_wwi"].replace(" ", " / ")]
 for h in [BASE] + MAIN + [NET2I]], cls="small wide", text_cols=6)}
<p class="note">四组顺序：711 只 1 月 / 7 月 / 其余月份 / 另外 249 只。方向斜率 = 每份合约损益（bp）对股价自身对数涨跌的回归斜率；绝对值比基准（第一行）大，就是多押了方向。网络 5 个成员各自判定（判定按成员，集成只描述）：判定 1 过 {mem_c1} 个，两条都过 {mem_pass} 个。网络集成过判定 1 最薄的一组是 {min(G4, key=lambda g: rv(NETI, g, 'd_score'))}：{sg(min(rv(NETI, g, 'd_score') for g in G4))}bp。</p>
<h2>5.2 好处从哪来（三组合起来）</h2>
{table(["", "得分差", "省下的成本", "不含成本的均值差", "− 1.5 × 标准差差", "有成交的天比基准"], [
 [SHOW[h], sg(rv(h, GC, 'd_score')), sg(rv(h, GC, 'sav')), sg(rv(h, GC, 'gross')), sg(rv(h, GC, 'vol')), sg(rv(h, GC, 'trade_days') - rv(BASE, GC, 'trade_days'))] for h in MAIN],
 cls="small")}
<p class="note">＂不含成本的均值差＂是持仓偏离 δ（或调得更勤）在这段行情里多赚的钱，跟路径有关，是暴露，不是对冲变好；按＂不押方向＂不当好处。＂− 1.5 × 标准差差＂为正 = 风险降了。</p>
<h2>5.3 每 30 分钟有没有用：同一条规则，每 30 分钟版减只在收盘版</h2>
{fig("intra.png", 700, "图 5.2 每 30 分钟版的得分 − 只在收盘版的得分（bp / 份）。delta 那一组 = 每个检查点都调到 δ − 只在收盘调到 δ。")}
{table(["", "四组", "三组合起来", "四组都更好？"], [
 [f"{SHOW[hi]} − {SHOW[hc]}", vsc(hi, hc), sg(vscc(hi, hc)), "是" if all(rv(hi, g, 'score') > rv(hc, g, 'score') for g in G4) else "否"]
 for hi, hc in ((D30, BASE), (WWI, WWC), (ZAKI, ZAKC), (NETI, NETC))], cls="small")}
<h2>5.4 成本拆开：手续费、冲击，有没有＂拆单＂</h2>
{fig("cost.png", 760, "图 5.3 左：每份合约的成本 = 手续费 + 冲击（711 只三组合起来），括号里是盘中成交额占总成交额的比例。右：每 1 元成交额付的冲击。")}
{table(["", "手续费", "冲击", "成交额（倍名义本金）", "每元成交的冲击（bp）", "盘中成交额占比"], [
 [SHOW[h], f"{rv(h, GC, 'cost_fee'):.1f}", f"{rv(h, GC, 'cost_imp'):.1f}", f"{rv(h, GC, 'turnover'):.2f}", f"{rv(h, GC, 'imp_per_turn'):.2f}", pc(rv(h, GC, 'intra_share'))]
 for h in [BASE, D30, WWC, WWI, ZAKC, ZAKI, NETC, NETI]], cls="small")}
{ul([
 "冲击对一笔的大小是凸的（Bucci 等 2019：小单按成交额的平方涨，大单按 1.5 次方涨），而每一笔盘中成交都按全天成交额算冲击。所以把一天的调仓拆成几笔，冲击会被少算。这是用户选的口径（＂Whole day＂），但它让＂拆得碎＂的规则占便宜。",
 f"看每元成交额的冲击：只在收盘的规则 {rv(BASE, GC, 'imp_per_turn'):.2f}–{max(rv(h, GC, 'imp_per_turn') for h in (WWC, ZAKC, NETC)):.2f}bp，每 30 分钟的规则 {min(rv(h, GC, 'imp_per_turn') for h in MAIN):.2f}–{max(rv(h, GC, 'imp_per_turn') for h in MAIN):.2f}bp。网络 {NL} 每 30 分钟版 {rv(NETI, GC, 'imp_per_turn'):.2f}bp，WW 每 30 分钟版 {rv(WWI, GC, 'imp_per_turn'):.2f}bp：网络没有比 WW 拆得更碎。所有每 30 分钟的规则都因为每笔按全天成交额算冲击而少付一些，这对四种方法是同一个方向的偏差。",
 f"冲击约占基准成本的 {rv(BASE, GC, 'cost_imp') / rv(BASE, GC, 'cost'):.0%}（{rv(BASE, GC, 'cost_imp'):.1f} / {rv(BASE, GC, 'cost'):.1f}bp），网络比 WW 少付的冲击是 {rv(WWI, GC, 'cost_imp') - rv(NETI, GC, 'cost_imp'):+.1f}bp。",
])}
<h2>5.5 t 和多重检验（第 152c 步）</h2>
{table(["", "三组合起来的得分差", "t（块长 6）", "t（块长 12）", "t（块长 24）", "StepM 显著（块长 6 / 12 / 24）", "MCS T_R 里（块长 12）"], [
 [SHOW[h], sg(MTT.loc[h, 'd_score']), f"{MTT.loc[h, 't6']:.2f}", f"{MTT.loc[h, 't12']:.2f}", f"{MTT.loc[h, 't24']:.2f}", mt_flag(h, "stepm"), mt_flag(h, "mcs")] for h in MAIN + [WWC, ZAKC, NETC]], cls="small")}
<p class="note">t 同第 152 步的做法：把每份合约的损益按起息月份线性化，用 Hansen 2005 的 studentized t、平稳自助法的块长 6 / 12 / 24 个月（只用 711 只，不含另外 249 只）。多重检验 = 第 152c 步：第 152b 步的 190 个方法加上每 30 分钟的 64 个（第 178b、178c、181 步的盘中版和 _v10），共 254 个；StepM（Romano–Wolf 2005，5%）块长 12 的临界值约 {MT_CRIT:.2f}；MCS（Hansen–Lunde–Nason 2011，10%）。{MT_NOTE}</p>
""")

# ───────────────────────── 6 敏感性 ─────────────────────────
srows = []
for h in MAIN:
    for s_, lab in (("+10bp", "盘中每笔另加 10bp"),):
        a, c1, dcm = sens_row(h, s_)
        srows.append([SHOW[h], lab, a, c1, sg(dcm)])
lots_html = ""
if LOTS is not None:
    M = LOTS[LOTS["sample"] != "按期初价"]
    P_ = M.pivot_table(index="rule", columns="conv", values="score", aggfunc="mean")
    D_ = M.pivot_table(index="rule", columns=["conv", "sample", "kind"], values="score")
    dd = (D_["按手"] - D_["连续"]).abs().max(axis=1)
    lots_html = f"<p>按手取整（每份合约的一手 = 100 股 × 起息时不复权价 ÷ 300 万；每个检查点截完 2 倍上限后四舍五入到整手）：算过的 {len(dd)} 条规则（local vol delta 只在收盘 / 每 30 分钟、WW 带只在收盘 / 每 30 分钟、网络集成只在收盘 / 每 30 分钟；Zakamouline 带没算）四组的得分变化最多 {dd.max():.2f}bp，方法之间的差几乎不变（{_lf.name}）。</p>"
sections.append(f"""
<h1>6 敏感性：盘中成本再贵一点会怎样</h1>
<p>主口径里盘中每笔只算手续费 + 冲击（冲击按全天成交额）。下面把盘中每笔的成本另加 10bp（只加在盘中成交上，收盘那一笔不变），看判定 1 还过不过。第 178b 步对公式带用 0 和 +10bp 两点插值估了盈亏平衡：WW γ100｜盘中约 5.1bp、Zakamouline γ30 约 3.9bp、WW γ1000 约 2.7bp（四组里最紧的一组）。</p>
{table(["", "盘中成本", "四组得分差（比基准）", "判定 1", "三组合起来"], srows, cls="small wide", text_cols=2)}
{lots_html}
""")

# ───────────────────────── 7 年份、上涨 / 下跌 ─────────────────────────
sections.append(f"""
<h1>7 按起息年份、上涨 / 下跌看</h1>
{fig("years.png", 700, "图 7.1 711 只三组合起来，按起息年份分开，每年单独算得分差（比 local vol delta 只在收盘调）。＂近 1 年＂是最后一批。")}
{ul([f"<b>{SHOW[h]}</b>：每年 {yr(h).min():+.1f} 到 {yr(h).max():+.1f}，为负的年份：{'、'.join(yr(h)[yr(h) < 0].index) or '没有'}。" for h in MAIN])}
{table(["", "上涨的合约（均值差）", "下跌的合约（均值差）"], [
 [SHOW[h], " / ".join(sg(ud(h, g, "上涨")) for g in G4), " / ".join(sg(ud(h, g, "下跌")) for g in G4)] for h in MAIN], cls="small")}
<p class="note">每组按合约存续期内股价自己涨了还是跌了分成两部分，比基准的均值差（bp / 份），四组顺序同上。只作诊断：看好处是不是集中在某一个方向上，不是在找方向信号。</p>
""")

# ───────────────────────── 8 模拟器里 ─────────────────────────
sections.append(f"""
<h1>8 网络自己的世界：局部波动模拟检验集</h1>
{fig("sim.png", 600, "图 8.1 局部波动模拟检验集（随机种子 4，网络没见过；8,352 份；盘中价格同样用布朗桥插）上比 local vol delta 只在收盘调的得分差。Zakamouline 带只给真实合约算过，模拟里没有。")}
{(table(["比 local vol delta 只在收盘调"] + [g.replace("711 711 只三组合起来", "711 只 1 月 + 7 月").replace("另外249", "另外 249 只") for g in SIM_G],
           [[lab] + [sg(v) for v in SIM[r].values] for r, lab in SIM_LAB.items() if r in SIM], cls="small") if SIM is not None else "")}
<p>在网络训练用的那个世界里比，再搬到真实行情（第 5 章）比：两边的差就是模拟器和真实行情之间的距离（第 3.1 节）。{(f"模拟里网络（每 30 分钟）比 WW 带（每 30 分钟）高 {sg(sim_net_ww)}bp（711 只 1 月 + 7 月）；同一批窗口的真实合约上（711 只 1 月 + 7 月，{int(_m.sum()):,} 份）是 {sg(REAL17)}bp，711 只三组合起来是 {sg(dc(NETI) - dc(WWI))}bp。" if SIM is not None else "")}</p>
<p class="note">模拟检验集只有三组（711 只 1 月、7 月起息，另外 249 只 1 月起息），＂711 只 1 月 + 7 月＂是前两组合起来；跟真实合约的＂三组合起来＂不是同一批窗口。</p>
""")

# ───────────────────────── 9 逐日示例 ─────────────────────────
EX = json.load(open(P3 / "final_nnreport" / "examples.json"))
for i, e in enumerate(EX):
    sections.append(f"""
<h1>9.{i + 1} 逐日示例：{e['cat']}（{e['code']}）</h1>
<p>挑法是事先定的（第 175 步登记）：711 只、2021 年 1 月起息，按结局分三类，每类取自身涨跌幅是中位数的那份（这一类 {e['n_cat']} 份，这份涨跌 {np.expm1(e['own_ret']):+.1%}）。图里画的是每天收盘时的持仓（当天盘中调过以后）。</p>
{fig(f"example_{i}.png", 610, "图 9." + str(i + 1) + f" 上：股价（点线 = 敲入线、敲出线；红虚线 = 敲入那天）。中：δ 和两种每 30 分钟规则的收盘持仓。下：三种带相对 δ 的带（色块，收盘状态）和收盘持仓（线）；Zakamouline 只画带。网络的带画的是 5 个成员带的中位数。")}
""")

# ───────────────────────── 10 其他会话、口径核对 ─────────────────────────
oth = []
for step, rows_ in OTHER:
    if rows_ is None:
        oth.append(f"<h3>{step}</h3><p>（还没有结果；出来后重排这份报告时会自动加进来。）</p>")
    else:
        oth.append(f"<h3>{step}</h3>" + table(["规则", "四组得分差（比基准）", "三组合起来", "判定 1", "判定 2", "每 30 分钟版 − 收盘版"], rows_, cls="small wide", text_cols=6))
# 网络本身：final_nn179 eval 存的逐份损益 vs 本报告 run 的（成员 + 集成，收盘 / 盘中）
NET_X = None
_ev = [FN / f"pnl_real_v2_{NETFAM}_ns_{nm_}.npz" for nm_ in ("sb_final_real", "sb_final_fresh")]
if not DRAFT and all(f.exists() for f in _ev):
    _mx, _nk = 0.0, 0
    for f, nm_ in zip(_ev, ("sb_final_real", "sb_final_fresh")):
        a_ = np.load(f, allow_pickle=True); b_ = np.load(O / f"pnl_{nm_}.npz", allow_pickle=True)
        for k in [k for k in a_.files if NETFAM in k]:
            x_, y_ = a_[k].astype(float), b_["p|" + k].astype(float)
            sx, sy = (1e4 if np.nanmax(np.abs(x_)) < 10 else 1.0), (1e4 if np.nanmax(np.abs(y_)) < 10 else 1.0)
            _mx = max(_mx, float(np.nanmax(np.abs(x_ * sx - y_ * sy)))); _nk += 1
    NET_X = (_nk, _mx)
    assert _mx == 0.0, NET_X
_cg = CON[CON.max_diff_bp.notna()].groupby("source", sort=False)
con_rows = [[src, "、".join(dict.fromkeys(g.rule)), " + ".join(f"{int(n):,}" for n in g.drop_duplicates("set").n), str(len(g)),
             "0（逐份一样）" if g.max_diff_bp.max() == 0 else f"{g.max_diff_bp.max():.4f}"] for src, g in _cg]
sections.append(f"""
<h1>10 同一口径下的其他方法（另外两个会话的最新结果）和口径核对</h1>
<p>11-12 同时有另外两个会话在跑：一个做第 178b（公式带）、178c（最小方差 delta）步，一个做第 180（call）、181（雪球另外 3 个回归）步。跟雪球有关的结果放在这里，都比同一个基准（每日 delta｜收盘）、同一批合约，四组顺序同本报告；第 180 步是 call，不放。数字直接读各步存下的判定表（judge*.csv）。</p>
<p class="note">第 178b 步的读法（研究日志）：选出的 WW γ100｜盘中三组合起来最高；判定的 7 条盘中带都过判定 1，固定带宽 H0.05｜盘中判定 2 不过（方向斜率比基准大）。盘中每笔多付约 1–5bp 就都不过（按它的敏感性表 sens_sb.csv 同样两点插值，7 条各取四组里最紧的一组是 {BE178_TXT}）；只算手续费、不加涨跌停时仍都过判定 1，所以雪球上的好处不靠涨跌停。</p>
{"".join(oth)}
<h2>10.1 口径核对：各来源存下的逐份损益</h2>
<p>办法：每个来源都存了几条同样的规则（每日 delta、每 30 分钟调到 delta、WW γ1000 收盘 / 盘中），逐份跟第 178b 步比。逐份一样就说明检查点、成本（冲击按全天成交额）、涨跌停、7 天规则都一样。</p>
{table(["来源", "比的规则", "份数（711 只 1 月、7 月 + 另外 249 只那套；711 只其余月份那套）", "比了几项", "跟第 178b 步的最大差（bp）"], con_rows, cls="small wide", text_cols=2)}
<p class="note">{"还没有输出的：" + "、".join(SRC_NA) + "。" if SRC_NA else ""}本报告的数据自己也核对过：网络用的引擎（final_nn179.pnl）跟公式带用的引擎（final_intraday178.pnl）在每日 delta、WW（收盘 / 盘中）、每 30 分钟调到 delta 上，损益、手续费、冲击、成交天数逐份一样（check_run.csv）。{f"网络自己：final_nn179 eval 存的逐份损益跟本报告的网络（{NET_X[0] // 2} 条规则 × 两套数据）逐份一样（最大差 {NET_X[1]:.1f}bp）。" if NET_X else ""}</p>
""")

# ───────────────────────── 11 结论 ─────────────────────────
crow = []
for h in MAIN:
    reas = {D30: "按定义", WWI: "是（按构造）", ZAKI: "是" if ZAK_OK else "否", NETI: f"{crit_net['ok']} / 5 个成员过"}[h]
    crow.append([SHOW[h], reas, jflag(h, "crit1"), jflag(h, "crit2"), sg(dc(h)), sg(vscc(h, {D30: BASE, WWI: WWC, ZAKI: ZAKC, NETI: NETC}[h])), sens_row(h, "+10bp")[1]])
sections.append(f"""
<h1>11 结论和局限</h1>
{table(["", "合理（第一步）", "判定 1", "判定 2", "三组合起来", "每 30 分钟 − 收盘", "盘中 +10bp 仍过判定 1"], crow, cls="small wide", text_cols=7)}
{ul([
 f"三组合起来得分差最高的是 {SHOW[best]}（{sg(dc(best))}bp），只比第二的 {SHOW[second]}（{sg(dc(second))}bp）高 {dc(best) - dc(second):.1f}bp。" + (f"网络的数是 5 个成员的集成；成员单独 {min(MEM_D):+.1f} 到 {max(MEM_D):+.1f}bp，{sum(d < dc(WWI) for d in MEM_D)} 个低于 WW 带，成员之间就差 {max(MEM_D) - min(MEM_D):.1f}bp。比基准的得分差在 StepM 下都不显著（第 5.5 节）。" if NETI in (best, second) and MEM_D else ""),
 f"网络 {NL} 比 WW 带（都每 30 分钟）四组 {JD.loc[NETI, 'd_vs_wwi'].replace(' ', ' / ')}bp；合理性 {crit_net['ok']} / 5 个成员过。按＂合理性第一＂，网络只有同时过判据和判定才进推荐；推荐由带教定。",
 f"网络的得分差 {sg(dc(NETI))}bp 里 {sg(rv(NETI, GC, 'gross'))} 来自不含成本的均值差（暴露），风险只降了 {sg(rv(NETI, GC, 'vol'))}；WW 带主要靠降风险（{sg(rv(WWI, GC, 'vol'))}）。",
 (f"网络在模拟检验集上比 WW 带高 {sg(sim_net_ww)}bp，同一批窗口的真实合约上是 {sg(REAL17)}bp。" if SIM is not None else ""),
 f"每 30 分钟版的好处对盘中成本很敏感：按 0 和 +10bp 两点插值（同第 178b 步），盘中每笔多付约 {be(WWI):.1f}bp（WW 带）、{be(ZAKI):.1f}bp（Zakamouline 带）、{be(NETI):.1f}bp（网络）就不再四组都赢（四组里最紧的一组；第 6 章）。",
])}
<h2>局限</h2>
{ul([
 "盘中每笔的冲击按全天成交额算（一根 30 分钟线面对的流动性更小），这是用户 11-11 23:48 定的口径；冲击是凸的，同一天拆成几笔按全天成交额算会比一笔少付（第 5.4 节看了网络有没有因此多拆单）。",
 "只有存续的股票；冲击模型没用 A 股数据校准（Y = 0.2 取文献下端）；估值都是模型估值，没有期权市场价。",
 "模拟器的盘中价格是布朗桥插的：日内方差份额对，但没有日内的跳、成交量和流动性变化。",
 "局部波动表的期限形状（p3_lv.SHAPE）用了 2021 年以后的 HAR 中位数，是轻微的前视（11-11 23:59 查数据泄露时发现，所有用局部波动的方法都一样受影响，没有改）。",
 "Zakamouline 的公式搬到雪球是最小改动，费率、vol 都在他拟合的范围以外，属于外推；γ 在早期样本上选，WW 的 γ = 1000 是事先定的。",
 "多重检验（第 152c 步）只用 711 只；每 30 分钟的四种方法在 StepM 下都不显著好于基准。判据的门槛（50%、0.3、25%、20%、0.03）是第 165、170 步定的。",
 "示例合约只有三份，按规则挑的，不代表所有合约。",
])}
<h1>附录 数据、代码在哪</h1>
{table(["内容", "位置"], [
 ["四种方法的逐份损益、成本拆分、合约日上的带、示例、口径核对", "src/final_four179.py（run / grid / tables / consistency）→ p3/final_four179/"],
 ["本报告的图", "src/final_four179_figs.py → p3/final_four179/figs/"],
 ["30 分钟网格上的网络：盘中价格、引擎、训练、判据、按手取整", "src/final_nn179.py → p3/final_nn179/"],
 ["公式带的 30 分钟引擎、选参数", "src/final_intraday178.py（S178_SPREAD=0）→ p3/final_intraday178b/"],
 ["盘中价格（真实）", "src/final_intraday176.py → p3/final_intraday176/"],
 ["研究日志", "docs/第三阶段_研究日志.md 第 146、149、151b、152c、170、176、178b、178c、179 步"],
], cls="small")}
<h2>参考文献</h2>
{ul([
 "Whalley, A. E., Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. <i>Mathematical Finance</i> 7(3): 307–324（没读到原文，公式据 Zakamouline 2005、Luoma 2010）。",
 "Zakamouline, V. (2005). Optimal hedging of options with transaction costs. EFMA 2005 会议论文。",
 "Imaki, S., Imajo, K., Ito, K., Minami, K., Nakagawa, K. (2021). No-transaction band network: a neural network architecture for efficient deep hedging. arXiv:2103.01775.",
 "Cao, J., Chen, J., Hull, J., Poulos, Z. (2021). Deep hedging of derivatives using reinforcement learning. <i>Journal of Financial Data Science</i> 3(1): 10–27.",
 "Glasserman, P. (2004). <i>Monte Carlo Methods in Financial Engineering</i>. Springer，第 3.1 节（布朗桥）。",
 "Andersen, T. G., Bollerslev, T. (1997). Intraday periodicity and volatility persistence in financial markets. <i>Journal of Empirical Finance</i> 4(2–3): 115–158.",
 "Bucci, F., Benzaquen, M., Lillo, F., Bouchaud, J.-P. (2019). Crossover from linear to square-root market impact. <i>Physical Review Letters</i> 122: 108302.",
 "Dupire, B. (1994). Pricing with a smile. <i>Risk</i> 7(1): 18–20.",
 "Hansen, P. R. (2005). A test for superior predictive ability. <i>Journal of Business &amp; Economic Statistics</i> 23(4): 365–380.",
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


SUBDIR = Path(tempfile.gettempdir()) / "four30_report_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT_TXT = ("卖出雪球的对冲：四种方法对比，每 30 分钟可以调一次（第 179 步）· 盘中只算手续费 + 冲击，不加价差 · 只描述、推荐由带教定" + ("（草稿）" if DRAFT else "") + ("（临时版：_v10 待重训）" if PROV else ""))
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


tmp = Path(tempfile.gettempdir()) / "four30_report_tmp.pdf"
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
final_tmp = Path(tempfile.gettempdir()) / "four30_report_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "section start pages:", starts, f"{OUTFILE.stat().st_size / 1e6:.1f} MB",
      "blocks longer than a page:", tall, f"{time.time() - T_START:.0f}s")
