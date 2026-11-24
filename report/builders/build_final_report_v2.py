"""卖出雪球的对冲方法比较：详细版报告 PDF（给第一次读的人；不限页数）。

数字全部读 outputs/stocks/grid711/final/（主表、各判定、多重检验、稳健性、第 165 步的形状检查），图读 final/figs/、final/figs_v2/（src/final_figs_v2.py）、final/shape/。
方法的说明按 docs/最终报告_草稿.md 第二、三节（已核对过）改写成入门的写法。只放不押方向的方法（方案第六节第 5 条）。

S122_MODEL=lv S122_CAP=1 python -m src.final_figs_v2                     # 先画图（Anaconda Python 3.9）
<venv311>/bin/python -m report.build_final_report_v2                     # 排版（PyMuPDF；Python 3.11 venv，见 memory 的 call-report-build-env）
"""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "outputs" / "stocks" / "grid711" / "final"
FIG, FIG2, SH = F / "figs", F / "figs_v2", F / "shape"
DH = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_dh"
OUTFILE = ROOT / "report" / "exports" / "雪球对冲方法比较_详细报告.pdf"
BASE, WW, LMKW = "每日 delta", "对称 WW 带", "LMKW 带 + 有限速度"
ENS_N, ENS_F = "ntb_cao_ens5_v5", "ffn_cao_ens5_v5"
CAND = [ENS_N, WW, LMKW]
SHOW = {ENS_N: "不交易带网络，5 种子集成", ENS_F: "前馈网络，5 种子集成", WW: "对称 WW 带（γ = 1000）", LMKW: "LMKW 带 + 有限速度（η = 1000）",
        "每日 BS delta": "每日 BS delta", "WW γ300": "WW γ300（早期样本选出）", "ntb_cao_s1_ft": "不交易带（预训练 + 微调，种子 1）",
        "ntb_cao_s2_v5": "不交易带（种子 2）", "HAR 波动 delta": "HAR 波动 delta", "HAR 波动 delta + WW 带": "HAR 波动 delta + WW 带"}
VER = {"": "第 147 步·模拟器", "_v2": "第 149 步·模拟器", "_v3": "第 150 步·去漂移真实", "_v4": "第 157 步·D* 测度", "_v5": "第 158 步",
       "_v5a": "第 158 步·学习率 3e-4", "_v5b": "第 158 步·学习率 3e-3", "_v5c": "第 158 步·宽度 64", "_ft": "预训练 + 微调", "_v6": "第 166 步·重抽样真实"}

if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"


# ───────────────────────── 数据 ─────────────────────────
PIN = F / "_backup_166pre"          # 第 166 步（重抽样行情训练的 _v6 网络，11-10 晚）重跑前的结果：_v6 同样不合理、不进推荐，这份 PDF 的主表按重跑前的写（见第 1 章末尾的说明）


def rd(p):
    q = PIN / p
    return pd.read_csv(q if q.exists() else F / p)


T = rd("table_main.csv").set_index("method")
J = pd.concat([rd(f) for f in ("judge_late.csv", "lmkw/judge_lmkw.csv", "rules/judge_rules.csv", "macro/judge_har_late_main.csv",
                               "bs/judge_bs_late.csv", "b/judge_b.csv")], ignore_index=True).drop_duplicates("rule").set_index("rule")
MTD = F / "mt152b"                  # 第 152b 步（11-11）：多重检验换成 190 个方法的全集（主表之后试的 25 个也算进去）；主表、判定仍按第 166 步之前
STEP = pd.read_csv(MTD / "stepm_l12.csv").set_index("method")
STEPD = pd.read_csv(MTD / "stepm_direct_l12.csv").set_index("method")
MCS = pd.read_csv(MTD / "mcs_l12.csv").set_index("method")
SC = pd.read_csv(MTD / "scores.csv").set_index("method")
SPA = {b: pd.read_csv(MTD / f"spa_l{b}.csv").iloc[0] for b in (12, 6, 24)}
STEP6 = pd.read_csv(MTD / "stepm_l6.csv").set_index("method")
STEPD24 = pd.read_csv(MTD / "stepm_direct_l24.csv").set_index("method")
_CR = pd.read_csv(MTD / "stepm_crit.csv")
CRIT = {(int(r.block), r.kind): float(r.crit_t) for r in _CR[(_CR.universe == "new") & (_CR.n_new == 0)].itertuples()}
N_CFG = int(pd.read_csv(MTD / "check.csv").set_index("check").loc["跑过的配置 / 去重后的方法（都含每日 delta）", "value"].split("/")[0])
U = pd.concat([rd(f) for f in ("updown.csv", "lmkw/updown_lmkw.csv")]).drop_duplicates(["set", "sample", "kind", "half", "rule", "conv", "data"])
U = U[(U.conv == "主口径") & (U.data == "真实")]
U["sample"] = U["sample"].astype(str)
BK = rd("book/book_summary.csv").set_index("rule")
RB = rd("robust/judge_robust.csv")
CB = rd("c/breakeven_c.csv").set_index("rule")
CAP = rd("cap/compare_cap.csv")
B0 = T.loc[BASE]
G3 = [("711", "1 月起息"), ("711", "7 月起息"), ("711", "其余月份（2021 起）")]
NETS = [h for h in J.index if J.loc[h, "both"] and re.match(r"^(ffn|ntb|lstm)_", h) and h in T.index]
CFG = [h for h in NETS if J.loc[h, "config_passed"]]
FACTS = json.load(open(FIG2 / "facts.json"))
YR = pd.read_csv(FIG2 / "years.csv")
SVR = pd.read_csv(FIG2 / "sim_vs_real.csv")
RT = pd.read_csv(SH / "region_table.csv", index_col=0)
SSH = pd.read_csv(SH / "summary_shape.csv").set_index("subset")
SPR = pd.read_csv(SH / "smooth_path_ratio.csv", index_col=0)["ratio"]
HWT = pd.read_csv(SH / "vs_hullwhite.csv").set_index("subset")
GRR = pd.read_csv(SH / "grid_roughness.csv")
DEV = pd.read_parquet(SH / "dev_pnl.parquet")
_w = DEV.window
DEV = DEV[(DEV["sample"] == "711") & ((_w == "last1y") | ((_w.str[:4] >= "2021") & (_w.str[:4] <= "2025")))]
G4 = [("sb_final_real", "711", "1 月起息", "711 只 1 月起息"), ("sb_final_real", "711", "7 月起息", "711 只 7 月起息"),
      ("sb_final_real", "另外249", "1 月起息", "另外 249 只 1 月起息"), ("sb_final_fresh", "711", "其余月份（2021 起）", "711 只其余月份（2021 起）")]
_S = pd.concat([rd(f).assign(**{c: v for c, v in (("conv", "主口径"), ("data", "真实")) if c not in rd(f)})
                for f in ("summary.csv", "lmkw/summary_lmkw.csv", "bs/summary_bs.csv", "rules/summary_rules.csv", "macro/summary_har.csv", "b/summary_b.csv")],
               ignore_index=True)
_S["sample"] = _S["sample"].astype(str)
SUMM = _S.drop_duplicates(["set", "sample", "kind", "rule", "conv", "data"])
SUMM = SUMM[(SUMM.conv == "主口径") & (SUMM.data == "真实")]
# 第 167、168 步（第 8 章 波动率和手续费）
HWD, VFD = F / "hww", F / "volfee"
HWN, HWI = "HWW delta", "HWW delta（冲击折成比例）"
HWP = pd.read_csv(HWD / "table_hww.csv").set_index("method")
HWJ = pd.read_csv(HWD / "judge_late_main.csv").set_index("rule")
HWJ5 = pd.read_csv(HWD / "judge_five_main.csv").set_index("rule")
HWJY = pd.read_csv(HWD / "judge_late_Y05.csv").set_index("rule")
HWCK = pd.read_csv(HWD / "check.csv")
HWCK1 = pd.read_csv(HWD / "check_grid1.csv")
HWRATE = json.load(open(HWD / "rate.json"))
HWSC = pd.read_csv(MTD / "scores.csv").set_index("method")          # 第 152b 步的全集（含两个 HWW）
HWST = pd.read_csv(MTD / "stepm_l12.csv").set_index("method")
HWMC = pd.read_csv(MTD / "mcs_l12.csv").set_index("method")
HWSC2 = pd.read_csv(HWD / "mt" / "scores.csv").set_index("method")                # 方法全集加上第 166 步的网络（核对用）
HWMC2 = pd.read_csv(HWD / "mt" / "mcs_l12.csv").set_index("method")
HWLS = pd.read_csv(HWD / "vf_leland_snowball.csv")
HWLC = pd.read_csv(HWD / "vf_leland_call.csv")
_hs = pd.read_csv(HWD / "summary.csv")
_hs["sample"] = _hs["sample"].astype(str)
HWS = _hs[(_hs.conv == "主口径") & (_hs.data == "真实")]
HWSY = _hs[(_hs.conv != "主口径") & (_hs.data == "真实")]
VFU = pd.read_csv(VFD / "volupd.csv")
VFU = VFU[VFU.days == "全部（不含敲入当天）"].set_index("group")
VFL = pd.read_csv(VFD / "leland.csv").set_index("group")
VFF = pd.read_csv(VFD / "fee_by_vol.csv")
HWTS = pd.read_csv(HWD / "trade_split.csv").set_index("subset")
HWCT = pd.read_csv(HWD / "check_targets.csv")
HWAQ = pd.read_csv(HWD / "adj_abd.csv").iloc[0]
_hu = pd.read_csv(HWD / "updown.csv")
_hu["sample"] = _hu["sample"].astype(str)
HWU = _hu[(_hu.conv == "主口径") & (_hu.data == "真实")]
RBS = pd.read_csv(F / "robust" / "summary_robust.csv")
RBS["sample"] = RBS["sample"].astype(str)


def g4row(rule, col):
    """"2021 年以后"四组里，某个方法某一列的值（同 final/summary.csv）。"""
    out = []
    for st, smp, knd, _ in G4:
        g = SUMM[(SUMM.set == st) & (SUMM["sample"] == smp) & (SUMM.kind == knd) & (SUMM.rule == rule)]
        out.append(float(g[col].iloc[0]) if len(g) else np.nan)
    return out


def g4d(rule):
    b = g4row(BASE, "score")
    return [x - y for x, y in zip(g4row(rule, "score"), b)]


def sg(v, nd=1):
    return f"{v:+.{nd}f}"


def f1(v, nd=1):
    return f"{v:,.{nd}f}"


def pc(v, nd=0):
    return f"{100 * v:.{nd}f}%"


def jt(h):
    if h not in J.index:
        return "—"
    j = J.loc[h]
    return f"{'过' if j.crit1_score else '不过'} / {'过' if j.crit2_direction else '不过'}"


def stepm(h):
    if h not in STEP.index:
        return "—"
    if not STEP.loc[h, "superior"]:
        return "否"
    return "是" if STEPD.loc[h, "superior"] else "是*"


def mcs(h):
    return f"{'是' if MCS.loc[h, 'in_R'] else '否'}（{MCS.loc[h, 'p_R']:.2f}）"


def updown(h):
    u = U[(U.rule == h).values & np.array([(a, b) in G3 for a, b in zip(U["sample"], U.kind)])]
    out = {}
    for half in ("上涨", "下跌"):
        x = u[u.half == half]
        out[half] = float((x.n * x.d_mean).sum() / x.n.sum())
        out[half + "_n"] = int(x.n.sum())
    return out


def split(h):
    r = T.loc[h]
    sav = B0.cost - r.cost
    return dict(sav=sav, gross=r.d_mean - sav, vol=-1.5 * r.d_sd, tot=r.d_score)


def c_need(h):
    lo, hi = 0.0, float("inf")
    for part in CB.loc[h, "breakeven"].split("|"):
        part = part.strip()
        m = re.match(r"c ([<>]) ([\d.]+) 赢", part)
        if part.startswith("任何 c"):
            continue
        if not m:
            return CB.loc[h, "breakeven"]
        v = float(m.group(2))
        lo, hi = (max(lo, v), hi) if m.group(1) == ">" else (lo, min(hi, v))
    if lo == 0 and hi == float("inf"):
        return "任何 c"
    return " 且 ".join(([f"c > {lo:g}"] if lo > 0 else []) + ([f"c < {hi:g}"] if hi < float("inf") else []))


def abcd(v):
    """＂+1.9 +6.7 -2.7 +3.1＂ → ＂A +1.9 / B +6.7 / C -2.7 / D +3.1＂（四组的顺序固定是 A、B、C、D）。"""
    parts = str(v).split()
    return " / ".join(f"{g} {x}" for g, x in zip("ABCD", parts)) if len(parts) == 4 else str(v)


def nm(m):
    if m in SHOW:
        return SHOW[m]
    r = re.match(r"^(ntb|ffn|lstm|ddpg6?)_(cao[\d.]*|ent[\d.]*)_(s\d|ens5)(_v\d[abc]?|_ft)?(（第 1000 轮）)?$", m)
    if not r:
        return m[2:] if m.startswith("B ") else m
    kind = {"ntb": "不交易带", "ffn": "前馈", "lstm": "LSTM", "ddpg": "DDPG", "ddpg6": "DDPG（6 输入）"}[r.group(1)]
    seed = "5 种子集成" if r.group(3) == "ens5" else f"种子 {r.group(3)[1]}"
    return f"{kind}（{seed}，{VER.get(r.group(4) or '', r.group(4) or '')}{'，第 1000 轮' if r.group(5) else ''}）"


def rl_val():
    rows = []
    for k in ("ddpg", "ddpg6"):
        for d in ("v2", "v5"):
            v = json.load(open(DH / f"{k}_cao_s0_{d}_rl.json"))["vals"]
            b = min(v, key=lambda e: v[e]["loss"])
            rows.append((k, d, int(b), v[b]["loss"]))
    return rows


# 第 165c 步：偏离每日 delta 的持仓在各区域赚的钱
APPR, HUMP, DEEPX = ["没敲入 · S/S0 0.78–0.9", "没敲入 · S/S0 0.78–0.9（< 0.25 年）"], ["已敲入 · S/S0 0.7–1.0", "已敲入 · S/S0 0.7–1.0（< 0.25 年）"], ["已敲入 · S/S0 < 0.7（< 0.25 年）"]
_dn = DEV.own <= 0
DEVN = {ENS_N: "不交易带集成", ENS_F: "前馈集成", WW: "对称 WW 带"}           # dev_pnl.parquet 里的名字


def _dr(h):
    return DEV.rule == DEVN.get(h, h)


def dv(h, cols):
    g = DEV[_dr(h)]
    assert len(g), h
    return float(g[cols].sum(axis=1).mean())


def gap(h, cols=None):
    g, d = DEV[_dr(h)], _dn[_dr(h)]
    assert len(g), h
    x = g.total if cols is None else g[cols].sum(axis=1)
    return float(x[d].mean() - x[~d].mean())


def share_2023m(h):
    g = DEV[_dr(h)]
    return float(g[g.window.str[:4] == "2023"][APPR].sum(axis=1).sum() / len(g) / g.total.mean())


def yr(rule, y):
    return float(YR[(YR.rule == rule) & (YR.year == y)].d.iloc[0])


# ───────────────────────── 排版小工具 ─────────────────────────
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
tr.hb td {background-color: #e3f1ef;}
tr.fam td {background-color: #f2f4f6; font-weight: bold;}
table.small th, table.small td {font-size: 8px; padding: 1px 4px; line-height: 1.25;}
table.wide {width: 100%;}
td.lay {border-bottom: none; vertical-align: top; padding: 0;}
td.refs {font-size: 7.8px; line-height: 1.3;}
td.refs h3 {font-size: 9px; margin: 4px 0 1px 0;}
td.refs li {margin-bottom: 0.8px;}
ul.refs li {font-size: 8.6px; line-height: 1.4; margin-bottom: 1px;}
"""


def table(head, body, cls="", hl=None, text_cols=1, widths=None):
    h = "".join(f'<th style="width: {w}px">{c}</th>' if w else f"<th>{c}</th>" for c, w in zip(head, widths or [None] * len(head)))
    out = []
    for i, r in enumerate(body):
        if isinstance(r, str):
            out.append(f'<tr class="fam"><td colspan="{len(head)}">{r}</td></tr>')
            continue
        tds = "".join(f'<td class="n">{c}</td>' if j >= text_cols else f"<td>{c}</td>" for j, c in enumerate(r))
        cls_r = hl(i, r) if hl else ""
        out.append(f'<tr class="{cls_r}">{tds}</tr>' if cls_r else f"<tr>{tds}</tr>")
    return f'<table class="{cls}"><tr>{h}</tr>{"".join(out)}</table>'


def img(name, width):
    return f'<img src="{name}" style="width: {width}px"/>'


def fig(name, width, cap):
    return f'<div>{img(name, width)}<p class="cap">{cap}</p></div>'


def hl_cand(i, r):
    return "hl" if r[0] in (SHOW[ENS_N],) else ("hb" if r[0] in (SHOW[WW], SHOW[LMKW]) else "")


def row_main(h, name=None):
    r = T.loc[h]
    return [name or nm(h), sg(r.d_score), sg(r.d_mean), sg(r.d_sd), sg(r.d_cvar5), f1(r.cost), f1(r.trade_days), sg(100 * r.gain), jt(h), stepm(h), mcs(h)]


MAIN_HEAD = ["方法", "得分差", "均值差", "标准差差（负 = 好）", "最差 5% 差", "成本", "成交天数", "Gain %", "判定 1 / 2", "StepM", "MCS（p）"]
sections = []

# 常用的数
_SA = pd.read_csv(DH.parent / "final_nnreport" / "screen_all.csv")
_v5m = _SA[(_SA.family == "v5") & ~_SA.method.str.contains("_ens_")]
NNR = dict(inband=f"{100 * _v5m.delta_in_band.min():.0f}%–{100 * _v5m.delta_in_band.max():.0f}%", rho=f"{_v5m.rho_half_ww.max():.2f}",
           spread=f"{100 * _v5m.seed_spread_gt1.iloc[0]:.0f}%")     # 第 175 步（神经网络详细报告）：_v5 不交易带 5 个成员

e, w, l = (T.loc[h] for h in CAND)
fE = T.loc[ENS_F]
ud = updown(ENS_N)
t_ens = SC.loc[ENS_N, "t_l12"]
crit_last = CRIT[(12, "arch")]            # 块长 12 StepM 最后一步的临界值（第 152b 步，独立核对的重算：mt152b/stepm_crit.csv）
n_sig = int(STEP.superior.sum())
n_mcs = int(MCS.in_R.sum())
N_MT = len(SC)                             # 多重检验的方法数（含每日 delta）
N_LATER = N_MT - len(T)                    # 主表之后试、只进多重检验的
_sig = [h for h in STEP.index[STEP.superior]]
_isnet = lambda h: bool(re.match(r"^(ntb|ffn|lstm|ddpg)", h)) or h.startswith("不交易带 _v")
_isens = lambda h: "ens5" in h or h.endswith("集成")
SIG_BAND = [h for h in _sig if not _isnet(h) and not h.startswith(("期限结构", "HAR"))]
SIG_SEED = [h for h in _sig if _isnet(h) and not _isens(h)]
SIG_ENS = [h for h in _sig if _isnet(h) and _isens(h)]
SIG_TS = [h for h in _sig if h.startswith("期限结构")]
assert len(SIG_BAND) + len(SIG_SEED) + len(SIG_ENS) + len(SIG_TS) == n_sig
band_lo, band_hi = min(SC.loc[h, "d_score"] for h in SIG_BAND), max(SC.loc[h, "d_score"] for h in SIG_BAND)
n_seed_mcs = sum(bool(MCS.loc[h, "in_R"]) for h in SIG_SEED)
H = FACTS["hist"]
EX = FACTS["example"]
GN = [int(x) for x in g4row(BASE, "n")]
dn_share = ud["下跌_n"] / (ud["下跌_n"] + ud["上涨_n"])
ue = updown(ENS_N)
dn_gain_share = ue["下跌"] * ue["下跌_n"] / (ue["下跌"] * ue["下跌_n"] + ue["上涨"] * ue["上涨_n"])
A0 = RT.loc["全部"]
rk, ki5 = "敲入线 ±3%", "已敲入 · 剩余 > 0.5 年"
rho_m = [float(SSH.loc["全部", f"rho_half_ww{k}"]) for k in range(5)]
pts = SSH.loc["全部", [f"point{k}" for k in range(5)]]
svr = lambda r, d: SVR[(SVR.rule == r) & (SVR.data == d)].d
yrs_all = ["2021", "2022", "2023", "2024", "2025", "近 1 年"]

# ───────────────────────── 封面 ─────────────────────────
sections.append(f"""
<h1>卖出雪球的对冲方法比较（详细版）</h1>
<p class="sub">1 年期雪球（敲入 75% 每日观察，敲出 100% 每月观察），卖方用标的股票对冲；711 只深市个股，另外 249 只只用来检验；2026-11-10（多重检验 11-11 更新）。研究日志 docs/第三阶段_研究日志.md 第 147–168 步、第 152b 步；数据 outputs/stocks/grid711/final/。</p>
<div class="lead"><b>这份报告回答什么问题</b>：卖出一份雪球以后，每天收盘要买卖股票来对冲。每天都调到"刚好对冲"的位置最安全，但手续费和冲击成本会一点点吃掉收益；少调能省钱，但要承担股价波动的风险。我们想知道：<b>有没有一种调仓的办法，能在"付出的成本"和"承担的风险"之间取得比"每天调到 delta"更好的平衡</b>。
<br/><br/>为此我们比较了 {len(T)} 个方法（按时间调仓、各种"不交易带"、回归修正、神经网络、强化学习、宏观预测），全部在同一批真实合约上、用同一个评价脚本比较：711 只深市股票、2021–2025 年起息的 {int(B0.n):,} 份合约（另有另外 249 只股票的 {GN[2]:,} 份做样本外检验）。</div>
<h2>怎么读这份报告</h2>
<ul>
<li><b>第一次读</b>：先看第 1 章（一页看懂），再按顺序读第 2–4 章：雪球是什么、为什么要对冲、我们怎么比较好坏。这三章不需要任何金融工程或机器学习的背景。</li>
<li><b>想知道每个方法在做什么</b>：第 5 章逐个介绍，每个方法都写了它在做什么、出自哪篇文献、参数从哪来、我们改了什么。</li>
<li><b>只关心结果</b>：第 6 章（主表、按年份、多重检验）和第 10 章（推荐）。</li>
<li><b>关心波动率和手续费的关系</b>（带教说的课题重点）：第 8 章。手续费跟波动率怎样挂钩、在我们的数据里有多大、把手续费直接放进 delta 的 Hoggard–Whalley–Wilmott 方法做出来怎样。</li>
<li><b>关心深度学习靠不靠谱</b>：第 7 章用图逐项检查：训练有没有收敛、换种子会不会变、换数据会不会变、学出来的策略长什么样、好处从哪来。</li>
<li>每章开头一段"这一章讲什么"，结论放在每节末尾的框里。专门的词第一次出现时解释，附录 A 有术语表。</li>
</ul>
<h2>目录</h2>
<table class="wide"><tr><td class="lay" style="width: 380px"><ul>
<li>第 1 章 一页看懂</li>
<li>第 2 章 雪球、delta 和对冲的代价（入门）</li>
<li>第 3 章 数据、样本和估值</li>
<li>第 4 章 怎么比较好坏</li>
<li>第 5 章 比了哪些方法（逐个介绍）</li>
</ul></td><td class="lay"><ul>
<li>第 6 章 结果</li>
<li>第 7 章 深度学习靠不靠谱（用图来看）</li>
<li>第 8 章 波动率和手续费（带教说的课题重点）</li>
<li>第 9 章 稳健性、c 取多少、2 倍上限、整本账</li>
<li>第 10 章 推荐（初稿，最后由带教定）</li>
<li>第 11 章 局限；附录 A 术语表；附录 B 参考文献</li>
</ul></td></tr></table>

""")

# ───────────────────────── 第 1 章 ─────────────────────────
yN = {y: yr(ENS_N, y) for y in yrs_all}
yF = {y: yr(ENS_F, y) for y in yrs_all}
yW = {y: yr(WW, y) for y in yrs_all}
sections.append(f"""
<h1>第 1 章 一页看懂</h1>
<p class="note">单位：除非另写，损益、成本都是＂每份合约、占名义本金的 bp＂（1bp = 0.01%，名义本金 300 万时 1bp = 300 元）。这份报告是在 AI 助手（Claude）帮助下完成的：代码、计算和文字由 AI 生成，研究方向和取舍由作者和带教定；按项目要求说明。</p>
<div class="lead">基准是＂每天收盘调到局部波动 delta＂（下面叫每日 delta，第 2 章解释）。它每份合约平均损益 {B0['mean']:.1f}bp、标准差 {B0.sd:.0f}bp、成本 {B0.cost:.1f}bp，最差 5% 的合约平均亏 {-B0.cvar5:.0f}bp。下面的＂得分＂= 均值 - 1.5 × 标准差（第 4 章解释为什么这样定）。</div>
<div class="eg"><b>先认识几个词</b>（附录 A 有完整的术语表）
<ul>
<li><b>得分差</b>：方法的得分减每日 delta 的得分，正的更好；单位 bp / 份。</li>
<li><b>c</b>：得分里给标准差的权重，主口径 c = 1.5（第 4.2 节）。</li>
<li><b>四组</b>：都是 2021 年以后起息的合约。A = 711 只 1 月起息，B = 711 只 7 月起息，C = 另外 249 只 1 月起息（这些股票从不参与训练、拟合，专门用来检验），D = 711 只其余月份。<b>＂A + B + D 合起来＂</b>= 711 只的全部 {int(B0.n):,} 份，主表、多重检验都用它（第 3.2 节）。并列四个数时都按 A / B / C / D 的顺序。</li>
<li><b>带</b>：在 delta 周围画一个范围，持仓在里面就不动；WW 带、LMKW 带是两种按文献公式算出来的带（第 5.2 节）。</li>
<li><b>种子、集成</b>：神经网络的初始参数是随机的，＂种子＂决定这组随机数，换种子会训出不同的网络；＂集成＂= 5 个种子的网络输出取平均（第 5.4 节）。</li>
<li><b>波动率和手续费</b>（带教说的课题重点，第 8 章）：每天对冲的手续费 ∝ 波动 × gamma，而 gamma 又随波动变小，所以一份合约一年的手续费几乎不随波动水平变（{VFF.fee_act_bp.min():.0f}–{VFF.fee_act_bp.max():.0f}bp）；按 Leland，这笔手续费相当于对冲用的波动率调 ±{HWLC.adj_up_pt.median():.2f} 个百分点。vol 每天更新多付的手续费只有 {VFU.loc[list('ABD'), 'fee_vol_bp'].min():.2f}–{VFU.loc[list('ABD'), 'fee_vol_bp'].max():.2f}bp / 份，固定 vol 省不了钱。把手续费直接放进 delta 的 Hoggard–Whalley–Wilmott 方法：A + B + D 得分差 {sg(HWP.loc[HWN, 'd_score'])}bp，判定 {'1 过' if HWJ.loc[HWN, 'crit1_score'] else '1 不过'}、{'2 过' if HWJ.loc[HWN, 'crit2_direction'] else '2 不过'}。</li>
<li><b>多重检验、t 值</b>：把＂试了 {N_MT} 个方法＂算进去以后，t 值要大于 {crit_last:.2f} 才算确实比每日 delta 好（第 4.5、6.4 节）。</li>
<li><b>漂移</b>：样本期里股价普遍上涨或下跌的趋势；网络学到它，就等于在押方向（第 5.4 节）。</li>
</ul></div>
<ul>
<li><b>公式的带（WW 带、LMKW 带）：好处小，但确定</b>。A + B + D 合起来，得分比每日 delta 高 {sg(w.d_score)}、{sg(l.d_score)}bp，主要来自少调省下的成本（省下的成本 {sg(split(WW)['sav'])}、{sg(split(LMKW)['sav'])} 比得分差还多，风险略大抵掉一部分）。把试过的 {N_MT} 个方法都算进去做多重检验，它们仍然显著好于每日 delta（WW 带在块长 6 的敏感性里刚好不显著，见第 6.4 节）；按起息年份看，WW 带每一年都为正（{min(yW.values()):+.1f} 到 {max(yW.values()):+.1f}）。代价：WW 带在 C 组输、两个事先定的判定都没过；LMKW 四组都赢，只差判定 2（方向斜率比每日 delta 大一点点）。第 10 章解释为什么仍然推荐。</li>
<li><b>神经网络：点估计最大，但学出来的策略不合理，所以不推荐</b>。不交易带网络集成得分高 {sg(e.d_score)}bp，前馈网络集成 {sg(fE.d_score)}bp。但是：
<ul>
<li><b>合理性不过（第一条，也是决定性的一条）</b>：按事先定的判据，没有一个不交易带网络学出来的带算合理——5 个成员 δ 在带里只有 {NNR['inband']} 的天、带宽跟 WW 半宽的秩相关 ≤ {NNR['rho']}、种子分歧超过一个 WW 半宽的天 {NNR['spread']}（神经网络详细报告、研究日志第 170、175、175b 步）。按判据合理的只有 4 个模拟器训的网络，它们在真实回测里不赢每日 delta。没有合理性，得分再高也不能当方法用；</li>
<li>多重检验下没有显著好于每日 delta（t = {t_ens:.2f}，临界值 {crit_last:.2f}）；</li>
<li>年份之间大起大落：不交易带集成 2023 年起息的合约 {yN['2023']:+.1f}，2022、2024 年只有 {yN['2022']:+.1f}、{yN['2024']:+.1f}；前馈集成 2022、2024 年是负的（{yF['2022']:+.1f}、{yF['2024']:+.1f}）；</li>
<li>在没有漂移的模拟行情里反而输（不交易带集成在 A、B、C 三组 {svr(ENS_N, '模拟检验集').min():+.1f} 到 {svr(ENS_N, '模拟检验集').max():+.1f}）；</li>
<li>学出来的策略不是文献里那种＂围着 delta 的带＂，5 个种子学得很不一样；</li>
<li>好处偏向下跌的合约，来源是敲入线附近、敲入后比 delta 少拿股票：股价接着跌就赚，反弹就亏，是方向暴露。</li>
</ul></li>
<li><b>回归修正 delta：每天的对冲误差小了，得分没赢</b>。5 个回归的 Gain（每天对冲误差的平方和降了多少）是正的，但得分都比每日 delta 低。</li>
<li><b>强化学习：没学会</b>。照 Cao 等 2021 的官方代码搬到雪球，4 个配置 A + B + D 合起来都比每日 delta 差 1,300bp 以上（单看各组是 1,264–4,598bp）。</li>
</ul>
<div class="key"><b>推荐（初稿，最后由带教定）</b>：用 WW 带或 LMKW 带（一个公式，不用训练，形状按构造合理，好处小但在多重检验下显著）。不交易带网络集成按 c = 1.5 的得分在三个比较对象里最高，但学出来的带不合理，按＂合理性是第一步＂不推荐，只作对照（11-11 改）。第 10 章有完整的对比。</div>
<p class="note">这份 PDF 的结果到研究日志第 165 步为止，另加第 167、168 步（第 8 章）。11-10 晚的第 166 步用重抽样的真实行情重训了网络（_v6）；_v6 学出来的带同样不合理、不进推荐，所以主表、判定、各章的数仍按第 166 步之前的结果（没有重排）。<b>多重检验例外</b>：11-11 按研究日志第 152b 步重跑，把主表之后试的 {N_LATER} 个方法（第 166、167、173、173b、174 步）全部算进去，共 {N_MT} 个方法；第 4.5、6.4 节和各表的 StepM / MCS 列都按这一次。</p>
{fig("main.png", 600, "图 1-1 主要方法的得分差。条 = A + B + D 合起来；圆、方、三角、菱形 = A、B、C、D 四组各自（第 3.2 节解释分组）。右边比每日 delta 好；每 2 天在 B 组的 -74 在图外。")}
""")

# ───────────────────────── 第 2 章 ─────────────────────────
sections.append(f"""
<h1>第 2 章 雪球、delta 和对冲的代价（入门）</h1>
<div class="lead"><b>这一章讲什么</b>：雪球是什么、三种结局；卖方为什么要买股票对冲、"delta"是什么意思；每天对冲要付哪些成本；我们的执行约束。最后用一份真实合约，看三种对冲方法每天怎么买卖。</div>
<h2>2.1 雪球是什么</h2>
<p>雪球是一种场外产品。买方（一般是投资者）先交一笔本金，约定一年期限；只要股价没有跌得太深，就按约定的票息拿收益。卖方（券商）收下本金，承担另一边的风险。我们站在<b>卖方</b>这一边。</p>
{table(["条款", "这份报告里的设定"], [
    ["期限", "252 个交易日（约 1 年）"],
    ["敲出", "每月观察一次（每 21 个交易日，没有锁定期）：观察日收盘价 ≥ 期初价，合约提前结束，买方拿到按持有时间算的票息"],
    ["敲入", "每天观察：任何一天收盘价 ≤ 期初价的 75%，就算＂敲入＂。敲入以后，如果没有再敲出、到期时股价低于期初价，买方要承担跌幅"],
    ["票息", "起息那天按当天的波动水平定一个＂公允票息＂，使起息时卖方的合约价值为 0；存续期不变"],
    ["名义本金", "每份 300 万"],
    ["敲出或到期以后", "合约结束，对冲的股票平掉，不再续作"],
], cls="wide", text_cols=2)}
{fig("paths.png", 760, "图 2-1 三份真实合约的三种结局。左：第 3 个观察日股价回到期初价以上，提前敲出。中：一年里没碰到敲入线、也没在观察日回到期初价，到期拿全年票息。右：第 190 天左右跌破 75% 敲入，到期仍低于期初价，买方承担跌幅。")}
<p><b>卖方怕什么</b>：雪球对买方的价值随股价上涨而变大（越可能敲出、越不可能敲入）。所以卖方的"欠款"也随股价上涨而变大：股价涨，卖方亏；股价跌，卖方赚。卖方不想赌方向，就<b>买入一些股票</b>：股价涨时，股票赚的钱抵掉欠款变大的部分；跌时反过来。</p>
<h2>2.2 delta：该拿多少股票</h2>
<p><b>delta</b>（下面也写成 δ）就是＂股价变一点，合约价值变多少＂。我们把持仓也按 delta 的单位记：持仓 1.0 = 持有 300 万 ÷ 期初价 那么多股股票（股价在期初价时市值正好是名义本金）。</p>
<div class=＂eg＂><b>例子</b>（股价在期初价附近时）：某天 delta = 0.8。股价涨 1%，卖方欠买方的价值约多 0.8% × 300 万 = 2.4 万元。卖方如果拿着 0.8 份（约 240 万元的股票），股票正好也赚 2.4 万，两边抵掉。这就叫 delta 中性。股价在别的位置时金额不同，但抵掉的道理一样。</div>
<p>delta 每天都在变：股价变了、离到期近了、波动估计变了，delta 都会变（delta 变化的快慢叫 gamma）。雪球的 delta 在敲入线附近变得特别快，有时一天就要大量买卖；所以带教定了<b>持仓不超过 2 倍名义本金的 delta</b>（2 倍上限）。delta 从哪来见第 3 章（局部波动模型）。</p>
<p><b>每日 delta</b>：每天收盘把持仓调到当天的 delta。这是文献里最基本的离散 delta 对冲（Boyle–Emanuel 1980），我们用它做基准。</p>
<h2>2.3 对冲的代价</h2>
<ul>
<li><b>手续费</b>：买入万 2、卖出万 7（卖出含印花税），按成交金额收（带教定）。</li>
<li><b>冲击成本</b>：我们的买卖会把价格推开一点。一笔成交占这只股票平均每天成交额的比例 φ 越大，推得越多：每元成交的冲击 = Y × 日波动 × √φ × min(1, √(φ ÷ 0.001))，小单按比例、大单按平方根（Bucci 等 2019）。系数 Y = 0.2，取文献的下端；Y = 0.5 作敏感性。<br/><b>算例</b>：日波动 2% 的股票，一笔占日成交额 1% 的单子，冲击 = 0.2 × 2% × 0.1 × 1 = 成交额的 0.04%（4bp）；占 0.01% 的小单只有约 0.13bp。</li>
<li>每日 delta 平均每份合约的成本是 {B0.cost:.1f}bp，其中手续费约占 58%–64%（带教说"手续费是大头"，跟这个一致）。</li>
</ul>
<h2>2.4 执行约束（所有方法都一样）</h2>
<ul>
<li>只在收盘调仓；收盘是涨停价那天买不进、跌停价那天卖不出（带教 11-01）；停牌那天不动。</li>
<li>持仓的绝对值不超过 2 倍名义本金（带教"障碍点 cap 2 倍 delta"）。</li>
<li>最多 7 天不对冲：离上一次成交满 7 天，就调到目标（带教"最多能容忍 7 天"）。</li>
<li>起息、结束那天调到目标；结束以后最多再留 10 天把对冲平掉。</li>
</ul>
<h2>2.5 一份合约是怎么对冲的</h2>
{fig("example.png", 470, f"图 2-2 一份真实合约（{EX['code']}，{EX['start']} 起息，敲入后到期）。四格从上到下：股价（蓝点 = 每月敲出观察日）；持仓（黑线 = 局部波动 delta，浅蓝 = WW 带的不交易范围，蓝、橙阶梯线 = WW 带、不交易带网络实际拿的股票，红点线 = 2 倍上限）；累计买卖了多少；累计损益（期权 + 股票 - 成本）。")}
<p>怎么看这张图：2023 年 12 月股价虽然高过期初价，但正好不在观察日，所以没有敲出。2023 年 11 月股价从约 0.72 很快涨到 0.93，delta 跟着从约 1.1 跳到 2 倍上限，收盘对冲跟不上（持仓也不能超过 2 倍），所以三种方法的累计损益都先大跌；之后股价回落，又收回大部分。</p>
<p>这份合约里：每日 delta 有成交的天数 {EX['trades'][BASE]} 天、成本 {EX['cost'][BASE]:.1f}bp；对称 WW 带 {EX['trades']['对称 WW 带']} 天、{EX['cost']['对称 WW 带']:.1f}bp；不交易带网络 {EX['trades']['不交易带网络（集成）']} 天、{EX['cost']['不交易带网络（集成）']:.1f}bp。最后的损益分别是 {EX['end_pnl'][BASE]:+.1f}、{EX['end_pnl']['对称 WW 带']:+.1f}、{EX['end_pnl']['不交易带网络（集成）']:+.1f}bp。一份合约说明不了什么（运气占大头），所以下面都在几万份合约上比。</p>
<div class=＂key＂><b>核心的取舍</b>：每天调满，持仓一直贴着 delta，但成本最高；少调能省成本，但持仓会偏离 delta，股价一动就有盈亏。＂方法＂就是一套规则：每天收盘，根据当天的情况决定拿多少股票。（贴着 delta 不等于风险最小：delta 本身来自模型，第 5 章的回归和网络都在试着改它。）</div>
""")

# ───────────────────────── 第 3 章 ─────────────────────────
gt = [["A 组：711 只 1 月起息", f"{GN[0]:,}", "2021–2025 每年 1 月 + 最近一批（2025-10-30 起息，下面叫＂近 1 年＂），6 批"],
      ["B 组：711 只 7 月起息", f"{GN[1]:,}", "2021–2024，4 批（2025-07 没有合约）"],
      ["C 组：另外 249 只 1 月起息", f"{GN[2]:,}", "6 批，每批 144–249 份（不是每只股票每批都有完整数据）；这 249 只股票从来不进任何拟合、训练"],
      ["D 组：711 只其余月份（2021 起）", f"{GN[3]:,}", "50 批，每批约 711 份"]]
sections.append(f"""
<h1>第 3 章 数据、样本和估值</h1>
<div class="lead"><b>这一章讲什么</b>：用了哪些股票和日期；为什么判定只看 2021 年以后起息的合约；没有市场价的雪球怎么估值、delta 从哪来。</div>
<h2>3.1 股票和行情</h2>
<ul>
<li>标的清单里 963 只深市个股，960 只数据够用。<b>711 只</b>是 2018–2025 每年都有完整窗口的平衡面板，所有拟合、训练都在这 711 只上；<b>另外 249 只</b>不进任何拟合，只用来检验（样本外）。</li>
<li>行情：新浪后复权日线，最早 2016-01-04，到 2026-10-29。跟腾讯、巨潮核对过（三份行情无重复缺值；复权因子跟分红公告 99.5% 一致）。涨跌停价按不复权价逐日算（主板 10%、创业板 2020-08-24 起 20%、ST 5%）。</li>
<li>只用存续的股票（跌到退市的不在样本里），所以尾部风险偏乐观，见第 11 章。</li>
</ul>
<h2>3.2 起息时间和分组</h2>
{fig("timeline.png", 740, "图 3-1 每个起息月有多少份合约（堆起来画）。橙色 = 网络训练用、红色 = 网络验证用的历史合约（去掉了漂移，见第 5.4 节）；深蓝、浅蓝、灰 = 评价用的合约。2016–2019 年起息的合约既用来训练网络、也在评价里算过，所以不进判定；所有判定、推荐只看 2021 年以后起息的（绿底）。2018–2020 年的 1 月、7 月起息不在这几套评价数据里，所以有空档。")}
{table(["组（＂2021 年以后＂四组）", "合约份数", "起息批次"], gt, cls="wide", text_cols=3)}
<p>下面凡是并列四个数，都按 A / B / C / D 的顺序。<b>＂A + B + D 合起来＂</b>就是 711 只股票 2021 年以后起息的全部 {int(B0.n):,} 份合约，主表、前沿、多重检验都用它；C 组只用来检验，看在没参与过任何拟合的股票上还成不成立。</p>
<p><b>为什么只看 2021 年以后</b>：网络用 2016–2019 年的行情训练，规则族用 2016–2020 年起息的合约选参数，波动曲面、HAR 用 2016–2020 年的数据估；回归用滚动窗口，每段只用之前的数据。只看 2021 年以后起息的合约，所有方法都是在＂没见过＂的数据上比，公平。</p>
<h2>3.3 没有市场价，怎么估值、delta 从哪来</h2>
<p>雪球是场外产品，没有市场价，只能用模型算价值和 delta。我们用的模型叫<b>局部波动模型</b>，用白话说就是三件事：</p>
<ol>
<li><b>波动率不是一个固定的数</b>：A 股跌得深的时候，波动往往更大。我们从 711 只股票 2016–2020 年的历史涨跌里，估出＂波动怎么随股价、时间变＂。</li>
<li><b>去掉历史上＂平均会涨＂的部分</b>：历史上股票平均是涨的，直接拿来定价，等于定价里带着看涨。我们只改每段历史的权重、让平均的到期价格等于无风险利率增长的结果（Stutzer 1996 的最大熵倾斜，对历史分布改动最小）。</li>
<li><b>波动的水平每天更新</b>：用 blended HV，即 20、60、120、250 日历史波动按 0.15 / 0.25 / 0.30 / 0.30 加权平均。</li>
</ol>
<p>按这个模型算出雪球的价值表（敲入前、敲入后各一张），每天查表得到当天的价值和 delta。无风险利率 2%、分红率 0。起息那天的票息定成＂卖方的合约价值为 0＂（公允票息），所以按模型算，卖方不赚不亏，每日 delta 对冲后的平均损益接近 0（实际 {B0['mean']:.1f}bp）。</p>
<p class="note">技术细节（给想核对的人）：6 个期限上把未来收益除以 HAR 的波动预测得到标准化收益的分布，做风险中性化后给不同执行价定价、反推隐含波动率，用 SVI 拟合每个期限、按总方差插值，Dupire 公式得到局部波动，有限差分建价值表；vol 12 档（10%–100%）。见报告草稿第二节第 3 条。</p>
<p class=＂note＂>已经结束的合约，总损益（期权收付 + 股票 + 成本）不依赖逐日估值；逐日估值只影响＂每天的对冲误差＂这类指标（如 Gain）。A + B + D 里有 394 份（2025-10 以后起息）到数据结尾还没结束，按最后一天的模型估值记；所有方法都一样，配对比较时影响抵掉。</p>
""")

# ───────────────────────── 第 4 章 ─────────────────────────
b4 = {c: g4row(BASE, c) for c in ("mean", "sd", "cvar5", "score", "cost", "trade_days", "slope")}
sections.append(f"""
<h1>第 4 章 怎么比较好坏</h1>
<div class="lead"><b>这一章讲什么</b>：每份合约的损益怎么算；为什么用＂均值 - 1.5 × 标准差＂打分；另外看哪些指标；＂两个判定＂和＂多重检验＂是在防什么。</div>
<h2>4.1 每份合约的损益</h2>
<p>每份合约从起息到结束：期权一边的收付（按模型估值逐日变化） + 股票持仓的盈亏 - 手续费和冲击。正的是卖方赚。所有方法都用同一个损益函数（src/final_core.py 的 pnl），网络训练和评价也用它。</p>
{fig("hist.png", 720, f"图 4-1 每日 delta 对冲以后，A + B + D 合起来 {H['n']:,} 份合约的损益分布。大多数合约在 ±500bp 以内，但左边有一条长尾巴。最差 5% 的合约里只有约三分之一敲入过；另外三分之二没敲入，其中多数最后敲出（路径最低点在 75%–85%、离敲入线很近的，占最差 5% 的约四成）。另一方面，全部合约里敲入过的约 22%，卖方在这些合约上平均反而赚约 170bp。")}
<p>每日 delta 对冲以后：均值 {H['mean']:.1f}bp，标准差 {H['sd']:.0f}bp，{pc(H['share_neg'])} 的合约是亏的；最差 5% 的合约平均亏 {-H['cvar5']:.0f}bp（叫 CVaR5）。<b>对冲不能消灭风险</b>：每天只调一次，股价跳空、涨跌停、波动估错，都会留下损益；在敲入线附近 delta 变得很快，最容易对不准。</p>
<h2>4.2 打分：均值 - 1.5 × 标准差</h2>
<p>一个方法好不好，要同时看＂平均赚多少＂（均值）和＂每份合约之间差多少＂（标准差，风险）。我们用 Cao 等 2021 的标准：<b>得分 = 均值 - 1.5 × 标准差</b>，越大越好。c = 1.5 表示＂标准差多 1bp，要均值多 1.5bp 才划算＂。</p>
<div class="eg"><b>例子</b>：方法甲均值 0、标准差 600，得分 -900。方法乙均值 +10、标准差 610，得分 -905。乙平均多赚 10bp，但风险多 10bp，按 c = 1.5 反而更差。c 取多少是交易台的偏好，要带教定；第 9 章给出 c 从 0 到 3 的结果。</div>
<h2>4.3 另外看的指标</h2>
{table(["指标", "意思", "每日 delta（A / B / C / D）"], [
    ["成本", "手续费 + 冲击，bp / 份", " / ".join(f"{x:.1f}" for x in b4["cost"])],
    ["成交天数", "一份合约里有买卖的天数", " / ".join(f"{x:.1f}" for x in b4["trade_days"])],
    ["最差 5%（CVaR5）", "最差的 5% 合约的平均损益", " / ".join(f"{x:.0f}" for x in b4["cvar5"])],
    ["Gain", "每天不含成本的对冲误差，平方加起来，比每日 delta 少多少（Hull–White 2017）。正 = 每天对得更准", "0（基准）"],
    ["方向斜率", "把每份合约的损益对＂合约期间股价自己涨跌了多少＂（对数）做回归的斜率。越大，结果越跟着股价涨跌走", " / ".join(f"{x:+.0f}" for x in b4["slope"])],
    ["上涨 / 下跌两类", "按合约期间股价涨跌把合约分成两类（下跌合约约占 16%），各比一次：好处如果只在一类里，就要怀疑是押方向", "—"],
], cls="wide", text_cols=3)}
<p class="note">方向斜率的读法：每日 delta 在 A 组是 {b4['slope'][0]:+.0f}，意思是股价在合约期间多涨 10%（对数 0.1），对冲以后的损益平均多约 {b4['slope'][0] / 10:.0f}bp。每日 delta 对冲完还留着正的斜率，原因没有单独验证（可能跟真实行情里跳空多、跌停卖不出有关；在没有漂移的模拟行情里这个斜率是负的）。</p>
<h2>4.4 两个判定（事先定，不看结果）</h2>
<ul>
<li><b>判定 1</b>：得分在 A、B、C、D 四组都比每日 delta 高。</li>
<li><b>判定 2</b>：四组的方向斜率（绝对值）都不比每日 delta 大，即不押方向。</li>
<li>网络有随机性（初始参数不同），要两个种子都过（或者 5 个种子平均的＂集成＂过）才算这个配置过。</li>
</ul>
<p><b>判定 2 的局限</b>：方向斜率只量＂整段涨跌＂的直线关系。像＂只在敲入线附近少拿股票＂这种有条件的押注，在直线斜率里量不出来，甚至会让斜率变小。所以另外看上涨 / 下跌两类（第 6.5 节），并在第 7.6 节把损益按区域拆开。</p>
<h2>4.5 多重检验：防＂碰巧＂</h2>
<p>我们试了 {N_MT} 个方法（主表的 {len(T)} 个，加上主表之后又试的 {N_LATER} 个，见第 5 章开头）。就算它们都跟每日 delta 一样好，也会有几个因为运气看起来更好。多重检验把＂试了多少次＂算进去：</p>
<ul>
<li><b>SPA</b>（Hansen 2005）：有没有任何一个方法真的比每日 delta 好？</li>
<li><b>StepM</b>（Romano–Wolf 2005）：如果有，是哪几个？（控制＂至少错一个＂的概率在 5%）</li>
<li><b>MCS</b>（Hansen–Lunde–Nason 2011）：哪些方法跟最好的那个分不出来？</li>
</ul>
<p>同一个月起息的合约走的是同一段大盘，不独立，所以按起息月整块重抽（平稳自助法，平均块长 12 个月，重抽 10,000 次）。A + B + D 在 2021–2025 只有 59 个起息月，大约相当于 5 段独立的行情，<b>检验力很低</b>：＂不显著＂只能读成＂分不出来＂，不能读成＂一样好＂。</p>
""")

# ───────────────────────── 第 5 章 ─────────────────────────
rl = rl_val()
v12 = lambda kind: [float(T.loc[f"{kind}_cao_s{k}{suf}", "d_score"]) for k in (0, 1) for suf in ("", "_v2") if f"{kind}_cao_s{k}{suf}" in T.index]
RLN = {("ddpg", "v2"): "官方原样 · 模拟器", ("ddpg", "v5"): "官方原样 · 真实行情", ("ddpg6", "v2"): "按论文式 (6) · 模拟器", ("ddpg6", "v5"): "按论文式 (6) · 真实行情"}
fam_n = T.family.value_counts()
BR = ["delta 容忍带 H0.05", "固定带宽 H0.03", "股价容忍带 h0.02", WW, "Zakamouline γ30", LMKW]
_bc = g4row(BASE, "cost")
_sav = [b - x for r in BR for b, x in zip(_bc, g4row(r, "cost"))]
sections.append(f"""
<h1>第 5 章 比了哪些方法（逐个介绍）</h1>
<div class="lead"><b>这一章讲什么</b>：五族方法各自在做什么、出自哪篇文献、参数从哪来、我们搬到雪球时改了什么，以及＂先复现原文＂做到了哪一步。原则是：方法都用文献的，只改必须改的地方，每一处改动都写下来。下面并列的四个数都是 A / B / C / D 四组的得分差。</div>
{table(["族", "一句话", "例子", "参数从哪来"], [
    ["A 按时间", "不管市场怎么动，按固定的日子调回 delta", "每日 delta（基准）、每 N 天、BS delta", "N 在 2016–2020 起息的合约上选"],
    ["B 条带", "在 delta 周围画一条带，持仓在带里就不动，越出带才调", "delta 容忍带、固定带宽、股价容忍带、WW 带、Zakamouline 带、LMKW 带", "公式来自文献；带参数的族在早期样本上选"],
    ["C 回归", "仍然每天调满，但调到用真实数据回归修正过的 delta", "Hull–White、Ruf–Wang 的 4 个回归、HedgeNet", "滚动窗口，每段只用之前的数据"],
    ["D 机器学习", "让神经网络决定每天拿多少股票，用历史合约训练", "前馈网络、不交易带网络、LSTM、集成、预训练 + 微调、DDPG", "训练出来：第 1、2 版用模拟器，第 3 版起用去漂移的 2016–2019 真实行情"],
    ["E 宏观", "用历史和市场变量猜未来波动，把更准的 vol 代进 delta", "HAR 波动 delta（± WW 带）", "711 只 2016–2020 年估一次"],
], cls="wide", text_cols=4)}
<h3>{len(T)} 个方法是怎么数出来的</h3>
{table(["族", "个数", "里面有什么"], [
    ["A 按时间", str(int(fam_n.get('A 按时间调仓', 0))), "每日 delta、每 N 天（N = 2–7）、BS delta"],
    ["B 条带", str(int(fam_n.get('B 按偏离调仓（条带）', 0))), "每一族扫一串参数（delta 容忍带、固定带宽各 9 档 H，股价容忍带 6 档 h，WW 带 7 档 γ，Zakamouline 6 档 γ，LMKW 7 档 η），加上 LMKW 直接调到带边、WW 带 + Moreau 等的速度、BS 版的 WW 带"],
    ["C 回归", str(int(fam_n.get('C 换对冲目标（回归、HedgeNet）', 0) + fam_n.get('C 换对冲目标 + WW 带（只描述）', 0))), "5 个回归、3 组特征的 HedgeNet，各自再加一个＂+ WW 带＂的版本（只描述）"],
    ["D 机器学习", str(int(fam_n.get('D 机器学习', 0))), "前馈、不交易带、LSTM × 两种损失 × 5 个训练版本 × 种子（多数另报第 1000 轮的检查点）；c = 0.5、1 的前沿；2 个集成；预训练 + 微调；学习率、宽度的敏感性；DDPG 4 个配置（各另报最后一回合）"],
    ["E 宏观", str(int(fam_n.get('E 宏观和市场状态', 0))), "HAR 波动 delta、HAR 波动 delta + WW 带"],
], cls="wide", text_cols=3)}
<p class="note">主表的 {len(T)} 个是跑过的 182 个配置里、逐份合约损益完全相同的去重后剩下的。多重检验（第 152b 步，11-11）还算进了主表之后试的 {N_LATER} 个：重抽样行情训练的网络（_v6，第 166 步，14 个）、HWW delta（第 167 步，2 个）、期限结构 delta 和它 + WW 带（第 173 步，4 个）、期限结构中心的不交易带网络集成（_v7、_v8r / _v8p / _v8g / _v8pg，第 173b、174 步，5 个），共 {N_CFG} 个配置、去重后 {N_MT} 个方法。这 {N_LATER} 个不在主表里，结果见研究日志和神经网络详细报告。</p>
<h2>5.1 A 按时间调仓</h2>
<ul>
<li><b>每日 delta</b>（基准）：每天收盘调到局部波动 delta（离散 delta 对冲，Boyle–Emanuel 1980，据 Ruf–Wang 2022 转述）。</li>
<li><b>每 N 天调一次</b>（Martellini–Priaulet 2002，据 Luoma 2010 转述）：在早期样本上 N = 2–7 里选出 N = 2，四组得分差 {abcd(J.loc['每 2 天', 'd_score'])}：雪球每天都要调，隔一天调一次就差 60–74bp。</li>
<li><b>BS delta</b>：同样每天调，但 delta 用常数波动的 Black–Scholes 模型。四组得分差 {abcd(J.loc['每日 BS delta', 'd_score'])}，最差 5% 差 45–63bp：局部波动 delta 更好。</li>
<li><b>复现</b>：在 Luoma 2010 附录 B 的设定下（几何布朗运动、平值看涨、成本 1%），BS 定期对冲 50 个点全对上论文（均值在 ± 3 个标准误内、标准差差不到 10%）。</li>
</ul>
<h2>5.2 B 条带（不交易带）</h2>
<p><b>思路</b>：持仓离 delta 差一点，风险不大，不值得付成本去调；差得多了再调。带越宽，交易越少、省成本，但偏离 delta 越多、风险越大。文献给了几种画带的办法：</p>
{table(["规则", "怎么调", "出处（读到什么程度）", "选出的参数；四组得分差"], [
    ["delta 容忍带", "持仓偏离 delta 超过 ±H 就调回 delta", "Whalley–Wilmott 1993（据 Luoma 2010 转述）", f"H = 0.05；{abcd(J.loc['delta 容忍带 H0.05', 'd_score'])}"],
    ["固定带宽", "偏离超过 ±H 就调到带边（只调回刚好在带里）", "Martellini–Priaulet 2002（据 Luoma 2010 转述）", f"H = 0.03；{abcd(J.loc['固定带宽 H0.03', 'd_score'])}"],
    ["股价容忍带", "股价离上次调仓累计变动超过 ±h 才调回 delta", "Henrotte 1993 等（据 Luoma 2010 转述）", f"h = 2%；{abcd(J.loc['股价容忍带 h0.02', 'd_score'])}"],
    ["WW 带", "半宽 = (1.5 × 费率 × S × Γ² ÷ γ)^(1/3)，越出带就调到带边。Γ 就是 gamma：gamma 大的地方 delta 变得快，带就宽；γ 是风险厌恶系数，越大越怕风险、带越窄", "Whalley–Wilmott 1997（公式据 Zakamouline 2005 式 (12)、Luoma 2010 式 (19)）", f"γ = 1000（事先定的对照）；{abcd(J.loc[WW, 'd_score'])}"],
    ["Zakamouline 带", "中心不是 delta 本身，而是用调整过的波动 σ√(1 ∓ K) 算出的 delta（K 跟成本、gamma 有关）；宽度也有一个近似公式。这些是他拟合效用最优解得到的", "Zakamouline 2005（全文）", f"γ = 30；{abcd(J.loc['Zakamouline γ30', 'd_score'])}"],
    ["LMKW 带 + 有限速度", "同时考虑手续费和冲击：带内不动；越出带以后，每天只往带边调回一部分，离带边越远调得越多（＂有限速度＂）。η 是风险厌恶系数，作用同 γ", "Liu–Muhle-Karbe–Weber 2017（全文）", f"η = 1000；{abcd(J.loc[LMKW, 'd_score'])}"],
], cls="wide", text_cols=4)}
<ul>
<li><b>搬到雪球改了什么</b>：目标都是局部波动 delta；WW、LMKW、delta 容忍带、固定带宽都以 delta 为中心、上下一样宽（＂对称＂；以前试过上下不一样宽的带，会变成押方向，已经去掉），Zakamouline 的中心按他的公式挪一点；公式里只有一个费率，代买卖平均万 4.5（实际仍按万 2 / 万 7 扣）；参数网格按雪球 delta 的尺度定。Zakamouline 的 gamma 取绝对值、按 gamma 符号调波动，是我们的最小改动，且费率低于他的校准范围（外推）。</li>
<li><b>复现</b>：Luoma 2010 附录 B 的 BS 定期、delta 容忍带、固定带宽、WW 带各 50 个点全对上；LMKW 2017 图 2 的精确解、渐近解跟原文叠图重合（边界差 ≤ 0.001）。Zakamouline 带没有对原文的数字做复现。</li>
<li><b>读法</b>：表里这几个带每份省 {min(_sav):.1f}–{max(_sav):.1f}bp 成本（四组），但多出来的风险乘 1.5 后几乎抵掉，多数跟每日 delta 只差几 bp（Zakamouline 在 C 组差 14bp）。LMKW 的带宽中位数只有 WW 的 40%，＂有限速度＂那一半在每日收盘调仓下几乎不起作用（当天就补齐 90% 以上）。</li>
</ul>
<h2>5.3 C 回归：修正 delta</h2>
<p><b>思路</b>：仍然每天调满，但不调到模型的 delta，而是调到＂用真实数据回归修正过的 delta＂，让一天的对冲误差的方差最小。Hull–White 2017 发现，股价跌的时候波动往往上升，所以模型 delta 系统性地偏大；他们的最小方差 delta = δ + vega ÷ (S√τ) × (a + b·δ + d·δ²)。其中 vega 是价值对波动的敏感度，τ 是剩余期限，a、b、d 用历史数据回归出来。Ruf–Wang 2022 把它推广成几种线性回归和一个小网络：</p>
<ul>
<li><b>Delta-only</b>：对冲比例 = 回归系数 × δ；</li>
<li><b>Delta-Vega-Vanna</b>、<b>Delta-Vega-Gamma-Vanna（DVGV）</b>：用 δ、vega、vanna（delta 对波动的敏感度）、gamma 这些敏感度做线性回归；</li>
<li><b>Relaxed Hull–White</b>：Hull–White 的式子，系数放开不约束；</li>
<li><b>HedgeNet</b>：一个小网络，输入当天几个特征，直接输出当天的对冲比例；三组特征：(1) S/S0、σ√τ、是否敲入；(2) δ、vega、1/√τ、是否敲入；(3) δ、vega、vanna、1/√τ、是否敲入。</li>
</ul>
{fig("regression.png", 700, "图 5-1 三个回归给出的对冲比例减局部波动 delta（按股价分箱的中位数）。DVGV、Relaxed Hull-White 在敲入线附近（还没敲入）和敲入后的高点（0.85–1.05）比 delta 少拿 0.02–0.07；Hull-White 在敲入后跌得深时反而略多拿。另外 2 个回归没画。")}
<ul>
<li><b>改了什么</b>：论文看涨、看跌分开估，我们没敲入、已敲入分开估；敏感度从局部波动表查；回归加截距但不进对冲比例（不拟合均值）；滚动窗口照论文（样本内 900 天、样本外 180 天）。</li>
<li><b>复现</b>：用官方代码原样跑论文在线附录 A 的 BS 模拟，样本内完全复现，样本外差 1%–15%（在随机误差以内）；＂网络不比回归好＂的结论也复现了。没复现的：μ = 0 时论文的 2 天回归好约 0.5%，我们差 0.3%–1.2%；2 天回归的好处只有论文的 1/5 到 1/8。</li>
<li><b>结果</b>：5 个回归的 Gain 正（+1.4% 到 +2.7%），其中 4 个 Ruf–Wang 回归的方向斜率降到 +59 到 +151（Hull–White 仍有 +231 到 +276），但得分都没赢；没进拟合的 C 组上，5 个回归都比每日 delta 差 4.8–13.2bp。HedgeNet：{abcd(J.loc['B HedgeNet-1', 'd_score'])}（HedgeNet-1，学不准雪球的 delta）、{abcd(J.loc['B HedgeNet-2', 'd_score'])}（HedgeNet-2）、{abcd(J.loc['B HedgeNet-3', 'd_score'])}（HedgeNet-3，合起来 {sg(T.loc['B HedgeNet-3', 'd_score'])}，比 5 个回归都高，但 C 组输）。按 Gain 看，跟 Ruf–Wang 的结论一致：网络不比线性回归更好。</li>
<li><b>为什么修正的效果比论文小</b>：论文的好处靠＂隐含波动跟股价强负相关＂；我们的 vol 是历史波动，跟股价联动弱，而且局部波动 delta 已经包含了一部分这个修正。</li>
</ul>
""")

sections.append(f"""
<h2>5.4 D 机器学习：深度对冲</h2>
<h3>神经网络在这里做什么</h3>
<p>神经网络就是一个有很多可调参数的函数：输入几个数，输出一个数。＂深度对冲＂（Buehler 等 2019）把＂今天拿多少股票＂交给这个函数决定：每天输入当天的状态（股价、剩余期限、波动、是否已敲入、离下一个敲出观察日几天），输出今天的持仓。训练时，在约 2.1 万份历史合约上（每一轮随机抽 1 万份）把整段对冲模拟一遍，算出每份合约最后的损益，再按＂损益均值 - 1.5 × 标准差＂往更好的方向一点点调参数，反复 1,000 轮。好处是不用事先假设什么规则最好；坏处是学到了什么要靠事后检查（第 7 章）。</p>
{fig("arch.png", 760, "图 5-2 两种网络（Imaki 等 2021 的官方结构）。左：前馈网络直接学＂在 delta 上加多少＂（tanh 把修正限制在 ±1 以内）。右：不交易带网络学一个＂不交易的范围＂，把昨天的持仓夹到这个范围里；w0、w1 可以是负数，所以带可以整个偏到 delta 的一侧。Imaki 等的命题 4.1 证明：效用二阶可导、收益足够平滑时，有比例成本的最优策略就是这种形式（雪球有障碍，收益不平滑，所以对雪球不一定成立）。")}
<h3>训练数据：为什么要＂去漂移＂</h3>
<ul>
<li><b>第 1、2 版在模拟器上训</b>：在风险中性的局部波动模拟器里生成路径。结果在真实行情上都没过判定 1（A + B + D 合起来：不交易带 {min(v12('ntb')):+.1f} 到 {max(v12('ntb')):+.1f}，前馈 {min(v12('ffn')):+.1f} 到 {max(v12('ffn')):+.1f}，熵风险的更差）：模拟器的涨停天数只有真实的约 1/10、跌停约 1/8，每日 delta 的损益标准差只有真实的一半，网络学到的东西搬不到真实市场。</li>
<li><b>第 3 版起用真实行情训</b>：用 711 只 2016-05 到 2018-12 起息的真实合约训练、2019 年起息的验证。但真实行情有<b>漂移</b>：某段时间股票普遍涨，网络就会学到＂多拿股票＂，这是押方向，不是对冲。</li>
<li><b>去漂移</b>：给每份历史合约一个权重，让加权以后股票扣掉无风险利率的超额收益为 0（Stutzer 最大熵）。然后照 Buehler 等 2022 做一个检查：再训练一个只买卖股票、不管雪球的策略，如果它在加权后的历史上还能稳定赚钱，说明数据里还有可利用的趋势，就再调一次权重（第 4、5 版，各再加权一次）。最后训练样本里的这种＂套利＂<b>仍没去干净</b>，这一条写进局限。</li>
</ul>
<h3>一版版改了什么</h3>
{table(["版本（日志步号）", "训练数据", "改了什么、为什么", "结果"], [
    ["第 1 版（第 147 步）", "风险中性模拟器", "照 Imaki 原样；输入 3 个（股价、剩余期限、vol）", "10 个网络全不过判定 1"],
    ["第 2 版（第 149 步）", "同上", "改第 1 版查出的两个问题：输入加＂是否敲入＂（另加＂离观察日几天＂）；熵风险的系数按损益尺度重定；按验证集选检查点", "10 个全不过判定 1"],
    ["第 3 版（第 150 步）", "去漂移的真实行情", "改第三个问题：模拟器跟真实差太多", "前馈、不交易带两个种子都过；但好处集中在下跌合约"],
    ["第 4、5 版（第 156–158 步）", "按 Buehler 等 2022 再加权两次", "查、去训练数据里的套利", "第 5 版不交易带两个种子都过；套利没去干净"],
    ["第 5 版的补充（M2）", "同第 5 版", "5 种子集成；模拟器预训练 + 真实微调；学习率、宽度的敏感性", "都过判定；好处大小依赖种子"],
], cls="wide", text_cols=4)}
{fig("versions.png", 720, "图 5-3 每一版的得分差（A + B + D 合起来，每个点一个种子；横线 = 5 种子集成）。只在模拟器上训的两版没过判定；换成去漂移的真实行情以后多数为正；种子之间差得很多（第 5 版不交易带 5 个种子 +4.8 到 +20.4）。集成的得分高于 5 个成员的平均；换一批种子它是不是还这么高，没有检验。")}
<ul>
<li><b>损失函数</b>：Cao 等 2021 的＂成本均值 + 1.5 × 标准差＂（就是负的得分）。也试过 Imaki 官方的熵风险（另一种风险度量，越大的亏损扣得越重，按指数加权），15 个熵风险网络四组都比每日 delta 差 38–756bp。</li>
<li><b>LSTM</b>（Zhang–Huang 2021，只读到摘要）：把网络换成有记忆的 LSTM，只训了一个种子。第 3 版四组 {abcd(J.loc['lstm_cao_s0_v3', 'd_score']) if 'lstm_cao_s0_v3' in J.index else '-1.3 -7.1 +5.6 -6.7'}，第 4 版 {abcd(J.loc['lstm_cao_s0_v4', 'd_score']) if 'lstm_cao_s0_v4' in J.index else '+3.6 -1.1 +8.4 -4.1'}，都没过判定 1，所以没补种子。</li>
<li><b>复现</b>：Imaki 官方 notebook 原样跑，价格跟官方差 ±0.5%。Buehler 2019 第 5.2 节（Heston）：风险中性价格 1.692（论文 1.69），50% CVaR 价格 2.007（论文 1.94，+3.4%），99% CVaR 价格 3.061（论文 3.49，-12.3%，在事先定的 ±10% 以外）。LSTM 只读到摘要，没有可对照的数字。</li>
<li><b>集成</b>：5 个种子在同一状态下输出的持仓取平均（Lakshminarayanan 等 2017 的做法，据通行做法）。训练过程（损失曲线）见第 7.1 节。</li>
</ul>
<h3>强化学习（Cao 等 2021 的 DDPG）</h3>
<p>强化学习的网络不知道损益怎么算，只能一步步＂试＂，从得到的奖励里学；Cao 等用两个网络分别估＂剩下的成本＂的一阶、二阶矩，合成＂均值 + 1.5 × 标准差＂，这也是我们评价标准的出处。</p>
<ul>
<li><b>复现</b>：用官方训好的权重，论文 8 个场景的成本均值、标准差都在四舍五入以内；同一个环境里，监督式网络 8 个场景都比强化学习好。</li>
<li><b>搬到雪球</b>：两种写法（官方原样、按论文式 (6)）× 两种训练数据（模拟器、真实行情），共 4 个配置，照官方超参数训 50,001 回合。验证集损失是每日 delta 的 3–6 倍（{"、".join(f"{RLN[(k, d)]} {v:.3f}" for k, d, _, v in rl)}；每日 delta 0.048 / 0.091）；持仓跟 delta 只有部分相关，后期多数顶在 ±2；A + B + D 合起来比每日 delta 低 1,300bp 以上，各组 1,264–4,598bp。这是照原样、只训一轮、不调参的结果。</li>
</ul>
<h2>5.5 E 宏观：猜未来的波动</h2>
<ul>
<li>宏观不用来猜涨跌（那是押方向），只用来猜＂剩下的期限里波动多大＂。如果猜得准，就把更准的 vol 代进 delta。</li>
<li><b>上限检查</b>（用了未来信息，只作诊断）：用事后真实的波动查 delta，四组得分高 137–215bp。说明波动猜得准非常值钱。</li>
<li><b>HAR</b>（Corsi 2009）：用过去 1 天、1 周、1 个月的实现波动线性地预测未来的波动。四组得分差 {abcd(J.loc['HAR 波动 delta', 'd_score']) if 'HAR 波动 delta' in J.index else 'A -13.4 / B +3.3 / C +0.2 / D +12.4'}，判定都不过。再加 6 个宏观和市场变量（沪深 300 波动、成交、融资余额、QVIX、EPU、行业波动），样本外都不能让预测显著更准，所以继续用 blended HV。</li>
</ul>
""")

# ───────────────────────── 第 6 章 ─────────────────────────
rows = []
groups = [("A 按时间调仓", [BASE, "每日 BS delta", "每 2 天"]),
          ("B 条带（前 5 个是每族在早期样本上选出的参数）", ["delta 容忍带 H0.05", "固定带宽 H0.03", "股价容忍带 h0.02", "WW γ300", "Zakamouline γ30", WW, LMKW]),
          ("C 换对冲目标（回归、HedgeNet）", ["B Delta-only", "B Hull-White", "B Relaxed Hull-White", "B Delta-Vega-Vanna", "B Delta-Vega-Gamma-Vanna",
                                              "B HedgeNet-1", "B HedgeNet-2", "B HedgeNet-3"]),
          ("D 机器学习（判定都过的网络里的两个集成和两个单种子）", [ENS_N, ENS_F, "ntb_cao_s1_ft", "ntb_cao_s2_v5"]),
          ("E 宏观", ["HAR 波动 delta", "HAR 波动 delta + WW 带"])]
for g, hs in groups:
    rows.append(g)
    for h in hs:
        rows.append(row_main(h) if h != BASE else
                    [BASE + "（绝对值）", f"{B0.score:.1f}", f"{B0['mean']:.1f}", f"{B0.sd:.1f}", f"{B0.cvar5:.1f}", f1(B0.cost), f1(B0.trade_days), "0", "—", "—", mcs(BASE)])
d_ens = T.loc[NETS, "d_score"]
st = STEP[STEP.superior].join(SC[["d_score"]]).sort_values("t", ascending=False)
mc_in = MCS[MCS.in_R].join(SC[["d_score"]]).sort_values("d_score", ascending=False)
mc_cfg = [h for h in mc_in.index if h in CFG]
SPL = [WW, LMKW, "WW γ300", ENS_N, ENS_F, "ntb_cao_s1_ft", "ntb_cao_s2_v5", "B Delta-Vega-Gamma-Vanna", "每日 BS delta"]
sp_rows = []
for h in SPL:
    s_, u_ = split(h), updown(h)
    sp_rows.append([nm(h), sg(s_["tot"]), sg(s_["sav"]), sg(s_["gross"]), sg(s_["vol"]), sg(100 * T.loc[h, "gain"]), J.loc[h, "slope"] if h in J.index else "—",
                    sg(u_["上涨"]), sg(u_["下跌"])])
sections.append(f"""
<h1>第 6 章 结果</h1>
<div class="lead"><b>这一章讲什么</b>：所有方法放在一张表里比；均值和标准差的前沿；按起息年份看稳不稳；多重检验下哪些"确定"更好；好处是省成本、降波动，还是押方向。</div>
<h2>6.1 主表（A + B + D 合起来，{int(B0.n):,} 份；主口径）</h2>
<p class="note">怎么读：得分差、均值差、最差 5% 差都是正 = 比每日 delta 好；标准差差是负 = 风险比每日 delta 小；Gain 正 = 每天的对冲误差比每日 delta 小。</p>
{table(MAIN_HEAD, rows, cls="small wide", hl=hl_cand)}
<p class="note sep">＂差＂= 方法 − 每日 delta，bp / 份；成本、成交天数是每份合约的平均；Gain 不含成本。判定 1 = 四组得分都赢，判定 2 = 四组的方向斜率绝对值都不比每日 delta 大。StepM（族错误率 5%，块长 12）：是 = 显著好于每日 delta（是* = 块长 12 显著、块长 12 改用直接自助法时不显著）。MCS：α = 10%，统计量 T_R，括号里是 p 值。判定都过的网络共 {len(NETS)} 个（{len(NETS) - 2} 个单个、2 个集成），得分差 {sg(d_ens.min())} 到 {sg(d_ens.max())}。DDPG 4 个配置比每日 delta 低 1,300bp 以上，不列。全部 {len(T)} 个见 final/table_main.csv。</p>
<ul>
<li><b>A</b>：少调就差，每 2 天已经差 {-T.loc['每 2 天', 'd_score']:.0f}bp；BS delta 比局部波动 delta 差，主要差在尾部。</li>
<li><b>B</b>：都省成本，标准差反而变大；早期样本选出的参数在 2021 年以后都没赢满四组。</li>
<li><b>C</b>：5 个回归 Gain 正，但均值低，得分都没赢；HedgeNet-1 学不准雪球的 delta（Gain {sg(100 * T.loc['B HedgeNet-1', 'gain'])}%）；HedgeNet-3 合起来 {sg(T.loc['B HedgeNet-3', 'd_score'])}，但另外 249 只那组输，判定 1 不过。</li>
<li><b>D</b>：不交易带网络靠均值（省成本 + 不含成本的均值高）；前馈集成靠标准差小（{fE.d_sd:.1f}bp）。Gain 都是负的。</li>
<li><b>E</b>：得分高，但方向斜率四组都比每日 delta 大，最差 5% 也差，判定都不过。</li>
</ul>
<h2>6.2 均值和标准差的前沿</h2>
{fig("frontier.png", 740, "图 6-1 横轴是标准差、纵轴是均值。同一条斜线（斜率 1.5）上的点得分一样，越往左上越好；虚线是每日 delta 的得分。每个条带族按参数（γ、η、H、h）连成一条线，网络、回归是点。带族都从每日 delta 附近出发，带变宽时往右上走：窄到中等宽度时在等值线上方一点，再宽就落到下面；Zakamouline 族的参数都在下面。判定都过的网络都在等值线左上方；回归多数在每日 delta 左下方。")}
<h2>6.3 按起息年份看：稳不稳</h2>
{fig("years.png", 760, "图 6-2 A + B + D 按起息年份分开，每年单独算得分差（左）和均值差（右）。＂近 1 年＂是 2025-10-30 起息的那一批，只有 711 份，波动大。")}
<p>对称 WW 带、LMKW 带每年都是小幅为正（WW {min(yW.values()):+.1f} 到 {max(yW.values()):+.1f}）。两个网络集成大起大落：不交易带集成 2023 年 {yN['2023']:+.1f}、2022 年 {yN['2022']:+.1f}、2024 年 {yN['2024']:+.1f}；前馈集成 2022、2024 年为负（{yF['2022']:+.1f}、{yF['2024']:+.1f}），2023 年 {yF['2023']:+.1f}。网络的合计优势很大一块来自个别年份。</p>
<h2>6.4 多重检验</h2>
{fig("stepm.png", 620, f"图 6-3 t 值最大的 25 个方法。t 值 = 得分差 ÷ 它的不确定性（按起息月重抽估出来）；虚线是 StepM 最后一步的临界值 {crit_last:.2f}，越过它（深色）才算考虑了试验次数以后仍显著好于每日 delta。蓝 = 条带，橙 = 网络，灰 = 换对冲用的 vol（HAR、第 173 步的期限结构）；右边标了得分差和是否在 MCS 里。方法全集是第 152b 步的 {N_MT} 个。带的变体（不同 γ、η、直接调到带边、加 Moreau 等的速度）见第 5 章。")}
<ul>
<li><b>SPA</b>：三个块长（12 / 6 / 24）p 值都是 {SPA[12].p_consistent:.3f}，拒绝＂没有方法比每日 delta 好＂（块长 24 的线性化检查没过登记的 10%，那个块长的 StepM 改用直接对分数自助法）。</li>
<li><b>StepM</b>：显著的 {n_sig} 个里 {len(SIG_BAND)} 个是带，每份只好 {band_lo:+.1f} 到 {band_hi:+.1f}bp，但月度之间波动小，所以显著；{len(SIG_SEED)} 个是单种子的不交易带网络；{len(SIG_ENS)} 个是主表之后训练的网络集成（{'、'.join(nm(h) for h in SIG_ENS)}）；{len(SIG_TS)} 个是期限结构 delta + WW 带（第 173 步：多出来的均值是趋势暴露，按＂不押方向＂不推荐）。主表里的两个 5 种子集成（_v5）不显著：不交易带集成 t = {t_ens:.2f}，前馈集成 t = {SC.loc[ENS_F, 't_l12']:.2f}。</li>
<li><b>敏感性</b>：块长 6 时 WW 带刚好不显著（t = {SC.loc[WW, 't_l6']:.2f}，最后一步临界值 {CRIT[(6, 'arch')]:.2f}；第 166 步那次 179 个方法时临界值是 2.74，WW 带刚好过；方法多了，临界值升了约 0.03）；块长 24（直接自助法）显著。LMKW 三个块长都显著（块长 6 / 12 / 24：t = {SC.loc[LMKW, 't_l6']:.1f} / {SC.loc[LMKW, 't_l12']:.1f} / {SC.loc[LMKW, 't_l24']:.1f}；块长 24 正式用直接自助法，也显著）。</li>
<li><b>MCS</b>：跟最好的分不出来的一组留下 {n_mcs} 个，以网络为主，WW 带也在（p = {MCS.loc[WW, 'p_R']:.3f}）。StepM 问的是＂比每日 delta 好吗＂，MCS 问的是＂跟最好的那个分得开吗＂。主表里的网络集成（_v5）结果噪声大，所以既分不出比每日 delta 好，也分不出比最好的差，留在 MCS 里；主表之后训练的 {len(SIG_ENS)} 个集成 StepM 显著、也在 MCS 里，{len(SIG_SEED)} 个 StepM 显著的单种子网络里 {n_seed_mcs} 个在 MCS 里；LMKW 很稳，但被一个几乎一样、59 个月里多数月份都略好一点的带变体稳定地比下去，所以不在 MCS 里。每日 delta 也是这样被去掉的（对手是 LMKW 带（η = 10000），59 个月里 57 个月平均损益更好，按每个月对得分的贡献算是 47 个月）。这不等于它们比留下的每个方法都显著差。</li>
</ul>
<div class="key">能在多重检验下确定的、又讲得通的，主要是带的小好处（{band_lo:+.1f} 到 {band_hi:+.1f}bp）。主表里的网络集成点估计大得多，但跟每日 delta 分不出来；主表之后训练的几个网络集成在多重检验下显著，但学出来的带不合理（研究日志第 170、175、175b 步），期限结构 + WW 带的好处是趋势暴露，都不进推荐。</div>
<h2>6.5 好处从哪来：省成本、降波动、方向</h2>
<p>得分差可以拆成三块（恒等式）：<b>得分差 = 省下的成本 + 不含成本的均值差 − 1.5 × 标准差差</b>。方向另看方向斜率和上涨 / 下跌两半。</p>
<table class="wide"><tr><td class="lay" style="width: 430px">{img("gain_split.png", 420)}<p class="cap">图 6-4 每个方法一根横条，三段分别是省下的成本、不含成本的均值差、-1.5 × 标准差差（颜色见图例），菱形 = 合计的得分差。往右是好处，往左是代价。</p></td>
<td class="lay" style="padding-left: 10px"><ul>
<li><b>带</b>：好处一半左右是省成本，其余是对冲损益；标准差变大；方向斜率跟每日 delta 差不多，上涨、下跌两边都赢。</li>
<li><b>不交易带网络</b>：省成本跟带差不多，不含成本的均值也高 7–12bp，标准差略小；方向斜率比每日 delta 小。均值差偏向下跌的合约：集成的均值差 {pc(dn_gain_share)} 来自只占 {pc(dn_share)} 份数的下跌合约。第 7.6 节把这部分按区域拆开。</li>
<li><b>前馈集成</b>：不省成本，好处几乎全来自标准差小（标准差的减少主要在上涨的合约）；均值上，上涨合约少约 18bp、下跌合约多约 96bp。</li>
<li><b>回归</b>：Gain 正、方向斜率小得多，但不含成本的均值低，得分没赢。</li>
</ul></td></tr></table>
{table(["方法", "得分差", "省下的成本", "不含成本的均值差", "-1.5 × 标准差差", "Gain %", "方向斜率（四组；每日 delta " + " ".join(f"{x:+.0f}" for x in b4["slope"]) + "）", "上涨合约 均值差", "下跌合约 均值差"], sp_rows, cls="small wide", hl=hl_cand)}
""")

# ───────────────────────── 第 7 章 ─────────────────────────
nt = [(k, float(T.loc[f"ntb_cao_s{k}_v5", "d_score"])) for k in range(5)]
ft = [(k, float(T.loc[f"ffn_cao_s{k}_v5", "d_score"])) for k in range(5)]
mem = lambda kind, col: [float(T.loc[f"{kind}_cao_s{k}_v5", col]) for k in range(5)]
sections.append(f"""
<h1>第 7 章 深度学习靠不靠谱（用图来看）</h1>
<div class="lead"><b>这一章讲什么</b>：网络的得分高，但只看得分说不清它学到的是不是一个像样的对冲。这一章逐项检查：(1) 训练有没有收敛；(2) 换随机种子会不会变；(3) 换数据会不会变；(4) 学出来的策略长什么样，跟文献的理论解像不像；(5) 种子之间学的一不一样；(6) 好处从哪来；(7) 按年份稳不稳；(8) 换设定还过不过。做法照我们复现过的两篇原文：Imaki 等 2021 图 3 把学出来的带画出来跟 Whalley–Wilmott 带比，Buehler 等 2019 图 3 把学出来的持仓跟模型 delta 比。这一章说的网络都是最终版（第 5 版）。</div>
<h2>7.1 训练有没有收敛</h2>
{fig("training.png", 720, "图 7-1 5 个种子的训练过程。损失 = 成本均值 + 1.5 × 标准差 = 负的得分，越小越好。细线 = 训练损失（20 轮滑动平均）；圆点 = 验证集损失（只存了第 200、500、1000 轮）；星 = 评价时用的检查点（验证集损失最小的，即＂提前停止＂）；红点线 = 每日 delta 在同一验证集上的损失。")}
<p>两种网络的训练损失都在前 50 轮降得最快，之后缓慢下降。验证集损失：前馈 5 个种子在第 200–500 轮最好，之后不再下降；不交易带 5 个种子里有 4 个到第 1000 轮还在缓慢下降（评价用的就是第 1000 轮），1 个第 200 轮最好。训练没有发散，但不交易带不能说已经完全收敛，多训可能还会变。验证集上网络的损失比每日 delta 低约 40–60bp，说明在没参与训练的 2019 年起息合约上也比每日 delta 好。训练损失从第一轮起就低于验证集，主要是两批合约不一样（训练是 2016–2018 起息、按去漂移的权重抽），不能当成过拟合的证据；但训练样本里的套利没去干净，网络有可能学到了只在训练样本里成立的规律。</p>
<h2>7.2 换随机种子会不会变</h2>
{fig("seeds.png", 740, "图 7-2 5 个种子各自（圆点）和 5 种子集成（菱形），在 A、B、C、D 四组和 A + B + D 合起来的得分差。")}
<p>同样的数据、同样的设定，只换初始参数（种子），结果差得很多：不交易带 5 个种子合起来的得分差 {min(x for _, x in nt):+.1f} 到 {max(x for _, x in nt):+.1f}，前馈 {min(x for _, x in ft):+.1f} 到 {max(x for _, x in ft):+.1f}。单个网络不能直接用。</p>
<p>集成跟最好的成员比：图 7-2 的 10 格（两种网络 × 五列）里有 5 格不比最好的成员差；不交易带集成在 A 组和合起来都低于最好的成员。集成的标准差比成员小一些：不交易带集成标准差差 {sg(e.d_sd)}（成员 {min(mem('ntb', 'd_sd')):+.1f} 到 {max(mem('ntb', 'd_sd')):+.1f}），前馈集成 {sg(fE.d_sd)}（成员 {min(mem('ffn', 'd_sd')):+.1f} 到 {max(mem('ffn', 'd_sd')):+.1f}），符合＂平均以后互相抵掉一部分误差＂的直觉。但不交易带集成的成本在成员范围内（{e.cost:.1f}bp，成员 {min(mem('ntb', 'cost')):.1f}–{max(mem('ntb', 'cost')):.1f}），成交天数反而更多（{e.trade_days:.1f} 天，成员 {min(mem('ntb', 'trade_days')):.1f}–{max(mem('ntb', 'trade_days')):.1f}）：5 个成员的带各不相同，平均以后几乎每天都有一点成交。换一批种子，集成是不是还这么高，没有检验。</p>
<h2>7.3 换数据会不会变：没有漂移的模拟行情</h2>
{fig("sim_vs_real.png", 720, "图 7-3 同一批网络（不重训）在真实行情（蓝）和没有漂移的模拟检验集（橙红）上的得分差，每个点是 A、B、C 三组里的一组。")}
<p>模拟检验集是风险中性的局部波动路径：没有漂移，按定义没有方向上的便宜可占。WW 带、LMKW 带在模拟里照样小幅为正；网络在真实行情上赢、在模拟里全输（不交易带集成 {svr(ENS_N, '模拟检验集').min():+.1f} 到 {svr(ENS_N, '模拟检验集').max():+.1f}，前馈集成 {svr(ENS_F, '模拟检验集').min():+.1f} 到 {svr(ENS_F, '模拟检验集').max():+.1f}）。</p>
<p>这有两种解释：(1) 网络押的是真实行情里的趋势或规律（比如敲入线附近接着跌），模拟里没有，所以输（坏）；(2) 模拟器本身不像真实市场（跳空少、涨跌停少），网络学的是真实市场里正当的风险特征，搬到模拟里就不适用（中性）。带在两边都小幅为正，说明带不依赖这些特征。第 7.6 节把真实行情里的好处拆开以后，看到的是方向暴露，更支持第 (1) 种。</p>
<h2>7.4 学出来的策略长什么样</h2>
{fig("shape.png", 760, "图 7-4 已敲入、剩余 0.25–0.5 年这一档（两个网络偏离 delta 最明显的地方之一）。左：不交易带 5 个种子学出来的下沿（浅蓝）、上沿（橙），和集成的实际持仓（粗线）；中：5 个种子的＂上沿 - δ＂和＂下沿 - δ＂（人造网格，只改股价），正常的带应该下沿 < 0 < 上沿；右：前馈学出来的 delta（昨天持仓 = δ 时的输出）。")}
<p><b>平滑不是问题</b>：两个网络的输出都是平滑函数；沿真实路径，上下沿每天的变动是 WW 带上下沿的 {SPR['ntb_lo_vs_ww']:.2f} / {SPR['ntb_up_vs_ww']:.2f} 倍，前馈学出来的 delta 每天的变动是 δ 的 {SPR['ffn_vs_delta']:.2f} 倍；人造网格上 {len(GRR)} 条曲线只有 {int((GRR.tv_over_range > 2).sum())} 条有点抖。</p>
<p><b>前馈网络学出来的是一个＂压平了的 delta＂</b>：敲入线附近（中位数 {RT.loc[rk, '前馈学出的δ−δ 中位数']:+.3f}）和敲入后剩余 > 0.5 年（{RT.loc[ki5, '前馈学出的δ−δ 中位数']:+.3f}）少拿，快到期、跌得很深时多拿。快到期、S/S0 ≤ 0.6 时收益基本是线性的，δ 和只拟合方差的回归都约等于 1，前馈学出来的 delta 约 1.06（实际持仓约 1.05），比该拿的多拿，等于额外押股价涨。</p>
<p><b>不交易带网络学出来的不是围着 delta 的带</b>：5 个成员平均只有 {pc(A0['成员带含δ'], 1)} 的合约日 δ 在带里；其余的天带整个在 δ 的一侧，{pc(pts.min())}–{pc(pts.max())} 的天带缩成一个点（等于直接调到一个偏离 δ 的目标）。带宽跟 WW 带几乎无关（5 个成员的秩相关 {min(rho_m):.2f}–{max(rho_m):.2f}）；WW 带的宽窄由 gamma 定，gamma 大的地方带宽。训练没见过的状态只占 {pc(SSH.loc['全部', 'share_uncovered'], 2)}，所以这不是外推的问题。</p>
{fig("fig_halfwidth_grid.png", 760, "图 7-5 不交易带 5 个种子的＂上下沿 - δ＂在人造网格上的样子（只改股价，其余输入固定：vol 取中位数、离观察日取 0.5）。正常的带应该蓝线 < 0 < 橙线。敲入后（下排）多数价格区间橙线贴着 0（略低）、只有蓝线往下，是一条只允许少拿的单边带；S/S0 低于约 0.7（剩余 0.125 年时到约 0.8）有的种子橙线升到 0 以上，反过来允许多拿。上排的灰底是不可能出现的状态（没敲入时股价不会低于 75%）。")}
{fig("fig_band.png", 760, "图 7-6 不交易带网络，六个区域（是否敲入 × 剩余期限），真实合约日按价格分箱取中位数：浅蓝细线 = 5 个种子的下沿，橙色细线 = 上沿，粗线 = 集成的实际持仓，黑线 = δ，蓝虚线 = WW 带，红点线 = 2 倍上限（没敲入、快到敲入线时 δ 顶在上限上）；灰底 = 训练没见过（< 100 个合约日）。")}
{fig("fig_ffn.png", 760, "图 7-7 前馈网络，同样六个区域：细线 = 5 个种子学出来的 delta（昨天持仓 = δ 时），粗线 = 集成。")}
<p class="note">为什么理论上的带没学出来，没查清。可能的原因：Imaki 的最优性（他们的命题 4.1）要求收益平滑，雪球有障碍；训练目标是均值 + 1.5 × 标准差，不是他们用的熵风险；局部波动 delta 本身也不是真实行情下的最优中心（回归也要往下修）。</p>
<h2>7.5 种子之间学的一不一样</h2>
{fig("spread.png", 740, "图 7-8 5 个种子之间的分歧（标准差），按股价分箱的中位数，跟 WW 带的半宽比。不交易带取上下沿中较大的那个。")}
<p>不交易带 5 个种子上下沿的分歧中位数 {A0['成员上下沿分歧中位数']:.3f}（delta 单位），是 WW 半宽中位数（{A0['WW半宽中位数']:.3f}）的 3 倍多，{pc(SSH.loc['全部', 'spread_ntb_gt1'])} 的合约日超过一个 WW 半宽；5 个带有 {pc(A0['5个带无交集'])} 的天连交集都没有。前馈分歧小一些（{A0['前馈成员分歧中位数']:.3f}），但 {pc(SSH.loc['全部', 'spread_ffn_gt1'])} 的合约日也超过一个 WW 半宽。已敲入、跌得很深时，不交易带的分歧最大。<b>集成是 5 个不同策略的平均，不是同一个策略学了 5 遍。</b></p>
<h2>7.6 好处从哪来：敲入线附近的方向暴露</h2>
<p>两个对冲者不含成本的损益差，正好等于＂每天的持仓差 × 当天的股价变动＂加起来（再减一点持股的资金成本）。按前一天所处的区域拆开，就能看到每个区域的偏离赚了还是亏了多少；加起来跟主表逐位相同。区域的名字：<b>快到敲入线</b> = 还没敲入、S/S0 约 0.77–0.9；<b>驼峰</b> = 已敲入、S/S0 0.7–1.0（敲入以后 delta 在 0.85 附近鼓起来的那一段，见图 7-4 左）；<b>深跌</b> = 已敲入、S/S0 &lt; 0.7。</p>
{fig("dev.png", 760, "图 7-9 左：全部合约平均，持仓偏离每日 delta 在各区域赚的钱；右：下跌合约减上涨合约，即＂偏向下跌＂从哪来（不含成本，bp / 份）。有的区域是负的，所以正的区域占比加起来会超过 100%。")}
<ul>
<li><b>为什么偏向下跌合约</b>：下跌合约减上涨合约的差，不交易带集成 {gap(ENS_N):.0f}bp / 份，其中快到敲入线占 {pc(gap(ENS_N, APPR) / gap(ENS_N))}，驼峰占 {pc(gap(ENS_N, HUMP) / gap(ENS_N))}（S/S0 0.9 以上的区域是负的，抵掉一部分）；前馈集成 {gap(ENS_F):.0f}bp，两段分别占 {pc(gap(ENS_F, APPR) / gap(ENS_F))}、{pc(gap(ENS_F, HUMP) / gap(ENS_F))}。少拿股票，在接着跌的合约里赚、在反弹的合约里亏：这是方向暴露。</li>
<li><b>全部合约平均</b>：驼峰区少拿平均是亏的（不交易带 {dv(ENS_N, HUMP):+.1f}、前馈 {dv(ENS_F, HUMP):+.1f}）；不交易带不含成本的均值差有 {pc(share_2023m(ENS_N))} 来自 2023 年起息合约快到敲入线的那一段（2024 年初的敲入潮）。没敲入、S/S0 ≥ 0.9 的那部分（不含成本的对冲损益）跟 WW 带同向、每年为正，像是不交易带本来该有的好处。</li>
<li><b>前馈在深跌、快到期时多拿</b>：平均 {dv(ENS_F, DEEPX):+.1f}bp / 份，是净多头（比该拿的多拿）带来的。</li>
<li><b>跟文献的回归比</b>：只拟合方差的 Hull–White 类回归在已敲入、剩余 > 0.5 年时也少拿（约 {HWT.loc[ki5, 'DVGV 修正 中位数']:+.3f}；已敲入合起来 DVGV 几乎不少拿（{HWT.loc['已敲入（全部）', 'DVGV 修正 中位数']:+.3f}），Relaxed Hull-White 少拿 {HWT.loc['已敲入（全部）', 'RHW 修正 中位数']:+.3f}），方向一致；但幅度不同（敲入线 ±3% 的合约日，没敲入、已敲入合起来取中位数：前馈 {RT.loc[rk, '前馈学出的δ−δ 中位数']:+.3f}，回归 {HWT.loc[rk, 'DVGV 修正 中位数']:+.3f} / {HWT.loc[rk, 'RHW 修正 中位数']:+.3f}；只看没敲入的那一侧，回归少拿得多一些，见图 5-1），逐日也对不上。交易台在障碍附近会＂平滑 delta＂或做 barrier shift（定价时把障碍挪一点，让 delta 在障碍附近不那么陡），方向跟网络一致，可以这样解释；但从损益看，它起的作用是押方向。</li>
</ul>
{fig("dev_years.png", 720, "图 7-10 快到敲入线（左）、驼峰（右）两段的偏离损益，按起息年份。左边 2023 年起息的那一批（2024 年初的敲入潮）占了很大一块；右边 2024 年起息的那一批亏得最多。")}
<h2>7.7 按年份稳不稳</h2>
{fig("years.png", 600, "图 7-11（同图 6-2）A + B + D 按起息年份的得分差（左）和均值差（右）。")}
<p>网络集成的年度得分差大起大落（不交易带集成 {min(yN.values()):+.1f} 到 {max(yN.values()):+.1f}），WW 带、LMKW 每年都是小幅为正。</p>
<h2>7.8 换设定还过不过</h2>
{fig("robust.png", 600, "图 7-12（同图 9-1）三个比较对象在五种设定下的得分差，每个点是四组里的一组。")}
<p>vol 估高或估低 10%、只算手续费、不加涨跌停，不交易带集成四组都还赢（网络不重训）；vol 估高 10% 时它的余量掉得比 5 个成员还多，靠的是主口径下的余量，不是对 vol 更稳。</p>
<h2>7.9 小结</h2>
{table(["检查", "看什么", "结果", "靠谱吗"], [
    ["训练收敛", "训练、验证损失曲线（图 7-1）", "前馈收敛；不交易带 4 个种子到第 1000 轮验证损失还在缓慢下降；验证集上都比每日 delta 好约 40–60bp", "基本是；不交易带没完全收敛"],
    ["换种子", "5 个种子的得分（图 7-2）", f"不交易带 {min(x for _, x in nt):+.1f} 到 {max(x for _, x in nt):+.1f}，前馈 {min(x for _, x in ft):+.1f} 到 {max(x for _, x in ft):+.1f}", "单个种子不可靠；集成高一些"],
    ["换数据", "无漂移的模拟检验集（图 7-3）", "网络全输，带照样小幅为正", "否：好处跟真实行情的特征绑在一起"],
    ["平滑", "上下沿 / delta 每天的变动", "跟 δ、WW 带差不多", "是"],
    ["形状", "跟 WW 带、δ 比（图 7-4 到 7-7）", "不交易带不是围着 δ 的带；前馈是压平的 δ", "跟文献的理论解不一样"],
    ["种子之间", "5 个种子的分歧（图 7-8）", "超过一个 WW 半宽的天：不交易带 " + pc(SSH.loc['全部', 'spread_ntb_gt1']) + "、前馈 " + pc(SSH.loc['全部', 'spread_ffn_gt1']), "否：集成是 5 个不同策略的平均"],
    ["好处的来源", "按区域拆损益（图 7-9、7-10）", "敲入线附近少拿（方向暴露）；不含成本的均值一半以上来自 2023 年起息的合约", "部分是押方向"],
    ["按年份", "每年的得分差（图 7-11）", f"不交易带集成 {min(yN.values()):+.1f} 到 {max(yN.values()):+.1f}", "不稳"],
    ["多重检验", "StepM（图 6-3）", f"集成 t = {t_ens:.2f} < {crit_last:.2f}", "分不出来"],
], cls="wide", text_cols=4)}
<div class="key"><b>结论</b>：网络学到的不是文献里那种＂更好的对冲规则＂。不交易带集成的 {sg(e.d_score)}bp = 省成本 {sg(split(ENS_N)['sav'])} + 不含成本的均值 {sg(split(ENS_N)['gross'])} + 标准差略小 {sg(split(ENS_N)['vol'])}；不含成本的均值里，没敲入、S/S0 ≥ 0.9 的部分跟 WW 带同向、每年为正，快到敲入线、敲入后少拿的部分是方向暴露，这几年赚到的钱很大一块靠 2023 年起息的那批合约。前馈集成不省成本，反而多花 {-split(ENS_F)['sav']:.1f}bp，{sg(fE.d_score)}bp 里 {sg(split(ENS_F)['vol'])} 来自标准差小，它在深跌处多拿是净多头。网络学出来的不是合理的带，还押了方向，所以不推荐；推荐 WW 带或 LMKW 带。</div>
""")

# ───────────────────────── 第 8 章 波动率和手续费（第 167、168 步） ─────────────────────────
def hw_g(rule, col, df=None):
    """四组（A–D）里某个方法某一列（final/hww/summary.csv）。"""
    df = HWS if df is None else df
    out = []
    for st, smp, knd, _ in G4:
        g = df[(df.set == st) & (df["sample"] == smp) & (df.kind == knd) & (df.rule == rule)]
        out.append(float(g[col].iloc[0]) if len(g) else np.nan)
    return out


def hw_d(rule, col, df=None):
    return [a - b for a, b in zip(hw_g(rule, col, df), hw_g(BASE, col, df))]


def hw_ck(key, df=None):
    df = HWCK if df is None else df
    r = df[df.check.str.startswith(key)]
    return r.iloc[0] if len(r) else None


def hw_ud(rule, half):
    """四组（A–D）里，上涨 / 下跌那一半合约的均值差（final/hww/updown.csv）。"""
    out = []
    for st, smp, knd, _ in G4:
        g = HWU[(HWU.set == st) & (HWU["sample"] == smp) & (HWU.kind == knd) & (HWU.rule == rule) & (HWU.half == half)]
        out.append(float(g.d_mean.iloc[0]))
    return out


def base_risk(variant, col):
    """每日 delta 在 vol 估错时（final/robust）相对主口径的变化，四组（A–D）。"""
    out = []
    for st, smp, knd, _ in G4:
        r = RBS[(RBS.set == st) & (RBS["sample"] == smp) & (RBS.kind == knd) & (RBS.rule == BASE) & (RBS.variant == variant)]
        b = SUMM[(SUMM.set == st) & (SUMM["sample"] == smp) & (SUMM.kind == knd) & (SUMM.rule == BASE)]
        out.append(float(r[col].iloc[0]) - float(b[col].iloc[0]))
    return out


def rng(v, nd=0):
    return f"{min(v):+.{nd}f} 到 {max(v):+.{nd}f}"


def hw_jt(h, Jx=None):
    Jx = HWJ if Jx is None else Jx
    j = Jx.loc[h]
    return f"{'过' if j.crit1_score else '不过'} / {'过' if j.crit2_direction else '不过'}"


def hw_mt(h):
    sup = bool(HWST.loc[h, "superior"])
    return f"t = {HWSC.loc[h, 't_l12']:.2f}，StepM {'显著' if sup else '不显著'}；MCS {'在' if HWMC.loc[h, 'in_R'] else '不在'}（p = {HWMC.loc[h, 'p_R']:.2f}）"


_G711 = [("711", "1 月起息"), ("711", "7 月起息"), ("711", "其余月份（2021 起）")]


def base_cost(variant=None):
    """每日 delta 的成本，711 只三组按份数加权（variant = None：主口径；否则 final/robust 的变体）。"""
    if variant is None:
        d = SUMM[(SUMM.rule == BASE)]
    else:
        d = RBS[(RBS.rule == BASE) & (RBS.variant == variant)]
    d = d[[(a, b) in _G711 for a, b in zip(d["sample"], d.kind)]].drop_duplicates(["set", "sample", "kind"])
    return float((d.cost * d.n).sum() / d.n.sum())


_sig = 0.41
_sL = _sig * (1 + (0.0002 + 0.0007) / _sig * (2 / (np.pi / 252)) ** 0.5) ** 0.5
_sM = _sig * (1 - (0.0002 + 0.0007) / _sig * (2 / (np.pi / 252)) ** 0.5) ** 0.5
_c41 = float(np.interp(0.41, HWLC.vol, HWLC.call_bp))
_sb40 = float(HWLS.snowball_bp.iloc[int((HWLS.vol - 0.40).abs().argmin())])
_vu = VFU.loc[list("ABCD")]
_lab = VFL.loc["A + B + D"]
c0, c9, c11 = base_cost(), base_cost("vol × 0.9"), base_cost("vol × 1.1")
hp, hi = HWP.loc[HWN], (HWP.loc[HWI] if HWI in HWP.index else None)
hw_rows = []
for k, (_, _, _, lab) in enumerate(G4):
    ds, dm, dsd, dcv = (hw_d(HWN, c)[k] for c in ("score", "mean", "sd", "cvar5"))
    hw_rows.append([f"{'ABCD'[k]}：{lab}", sg(ds), sg(dm), sg(dsd), f"{hw_g(HWN, 'cost')[k]:.1f} / {hw_g(BASE, 'cost')[k]:.1f}", sg(dcv, 0),
                    f"{hw_g(HWN, 'slope')[k]:+.1f} / {hw_g(BASE, 'slope')[k]:+.1f}"])
hw_rows.append(["A + B + D 合起来", sg(hp.d_score), sg(hp.d_mean), sg(hp.d_sd), f"{hp.cost:.1f} / {HWP.loc[BASE, 'cost']:.1f}", sg(hp.d_cvar5, 0), "—"])
cmp_rows = [
    ["每日 delta（基准）", "vol 每天按 blended HV 更新，查局部波动表", "—", "—", "—"],
    [SHOW[WW], "带宽由手续费和 gamma 定，gamma 由 vol 定", sg(T.loc[WW, "d_score"]), jt(WW), stepm(WW)],
    ["Zakamouline 带（γ = 30 到 10000）", "带宽里直接有 σ；带的中心按手续费调过的波动率算", f"{min(T.loc[h, 'd_score'] for h in T.index if h.startswith('Zakamouline')):+.1f} 到 {max(T.loc[h, 'd_score'] for h in T.index if h.startswith('Zakamouline')):+.1f}", jt("Zakamouline γ30"), stepm("Zakamouline γ30")],
    [SHOW[LMKW], "手续费、冲击、vol 一起定带宽和回调速度", sg(T.loc[LMKW, "d_score"]), jt(LMKW), stepm(LMKW)],
    ["HWW delta（手续费）", "按 gamma 的正负把 vol 调高或调低，每天调到这个 delta", sg(hp.d_score), hw_jt(HWN), hw_mt(HWN).split("；")[0].replace("t = ", "t ")],
] + ([["HWW delta（冲击折成比例）", f"同上，费率换成实际平均成本率 {2e4 * HWRATE['rate_mid']:.1f}bp（买卖合计）", sg(hi.d_score), hw_jt(HWI), hw_mt(HWI).split("；")[0].replace("t = ", "t ")]] if hi is not None else []) + [
    ["HAR 波动 delta", "对冲用的 vol 换成 HAR 预测的剩余期限波动", sg(T.loc["HAR 波动 delta", "d_score"]), jt("HAR 波动 delta"), stepm("HAR 波动 delta")],
    ["HAR 波动 delta + WW 带", "同上，再加 WW 带", sg(T.loc["HAR 波动 delta + WW 带", "d_score"]), jt("HAR 波动 delta + WW 带"), stepm("HAR 波动 delta + WW 带")],
    ["事后真实波动 delta（诊断）", "用了未来信息：对冲用的 vol = 之后真实的波动", "四组 +137 到 +215", "—（不是方法）", "—"],
]
ck1, ck1g = hw_ck("检查 1：κ = 0 vs snowball_lvtilt 表，价值"), hw_ck("检查 1：κ = 0 vs snowball_lvtilt 表，价值", HWCK1)
ck1d = hw_ck("检查 1：κ = 0 vs 表，delta")
ck4 = [hw_ck(f"检查 4：{t} 调整量，网格加密") for t in ("pre", "post")]
ck4m = hw_ck("检查 4：pre 调整量的大小")
ck5 = [hw_ck(f"检查 5：票息 {c}") for c in ("0.35", "0.65")]
ck2 = hw_ck("检查 2：σ = 0.41，卖出 call")
ck3a, ck3b = hw_ck("检查 3：价差合起来"), hw_ck("检查 3：两条腿分开")
sections.append(f"""
<h1>第 8 章 波动率和手续费（带教说的课题重点）</h1>
<div class="lead"><b>这一章讲什么</b>：带教 11-05 说＂波动率和手续费是有直接关系的，这也是这个课题需要重点讨论的地方，如果你固定了波动率那就失去了做这个项目本身的意义＂。这一章把这层关系讲清楚：文献里两者怎样挂钩（8.1）；在我们的数据里各有多大（8.2）；把手续费直接放进 delta 的 Hoggard–Whalley–Wilmott 方法（HWW）在雪球上做出来怎样（8.3）；跟其它同时考虑波动和手续费的方法比（8.4）。研究日志第 167、168 步。</div>
<h2>8.1 两者怎样挂钩</h2>
<p><b>第一条：每天的手续费 ∝ 波动 × gamma。</b>每天收盘调到 delta，要买卖的股票 = delta 一天变了多少 ≈ gamma × 股价一天的变动。股价一天平均变动约 σ × √(1/252) × √(2/π)（σ = 年化波动率），所以一天的手续费约为</p>
<div class="eg">手续费 ≈ 平均费率 × |gamma| × S² × σ × √(1/252) × √(2/π)　（Leland 1985；平均费率 = 买卖平均万 4.5）</div>
<p>波动越大，股价动得越多，要调的越多。但 gamma 本身也由波动决定：波动大的时候 delta 随股价变得慢，gamma 小。平值期权的 gamma 大致跟 1/σ 成正比，两者一乘差不多抵掉，所以<b>一年下来，每日对冲的手续费几乎不随波动水平变</b>（图 8-1 右：一年期平值 call 都在 {HWLC.call_bp.min():.0f}–{HWLC.call_bp.max():.0f}bp）。</p>
<p><b>第二条：手续费可以折成波动率。</b>Leland（1985）提出：按比例付手续费、每隔 δ 调一次的对冲，可以当成＂不付手续费、但用一个调过的波动率＂的对冲来算（Chen 2010 指出，严格说这样的组合不是自融资的，但调波动率的思路被后来的文献沿用）。卖方 short gamma 的地方（要追涨杀跌）把波动率调高，long gamma 的地方调低：</p>
<div class="eg">σ_调² = σ² ×（1 ±（买费率 + 卖费率）÷ σ × √(2 ÷ (π × δ))）　（Chen 2010 式 3.1 和第 49 页的 HWW 形式）<br/>例子：σ = 41%，买万 2、卖万 7，每天调一次（δ = 1/252）：调高后 {100 * _sL:.2f}%，调低后 {100 * _sM:.2f}%，只差 ±{100 * (_sL - _sig):.2f} 个百分点。</div>
<p>这个调整量几乎不随 σ 变（图 8-1 左），比＂对冲用的 vol 估错 10%＂（41% 时 ±4.1 个点）小一个数量级。反过来读：<b>每天对冲付的手续费，相当于让出约 {HWLC.adj_up_pt.median():.2f} 个波动率点</b>。按这个公式，一年期平值 call（σ = 41%）的手续费约 {_c41:.0f}bp，起息时的雪球（vol 40%、公允票息）约 {_sb40:.0f}bp（图 8-1 右）。Hoggard、Whalley、Wilmott（1994）把它推广到 gamma 会变号的组合：雪球就是，卖方在敲入线附近 long gamma，在敲出线附近、观察日前 gamma 变号。</p>
<p><b>第三条：少调的代价随波动变大。</b>不调仓的那几天，持仓跟 delta 之间的缺口会越拉越大；缺口带来的盈亏 ≈ 缺口 × 股价的变动，股价的变动又跟 σ 成正比，所以波动越大，同样宽的带风险越大。不交易带就是在＂手续费＂和＂这份风险＂之间找平衡（带教第 4 条：＂最关键的其实就是你对交易成本的付出和敞口风险的权衡＂）。WW 带的半宽 = (1.5 × 费率 × S × Γ² ÷ γ)^(1/3)，gamma 由 σ 定；Zakamouline 带的半宽里直接有 σ，带的中心也是按调过的波动率 σ√(1 ∓ K) 算的 delta，K 是 Zakamouline 拟合出来的，跟手续费、σ、gamma 有关（第 5.2 节），不是第二条那个 Leland 的调整量。</p>
<p>另外，<b>对冲用的 vol 估得准不准</b>决定 delta 准不准，主要影响在风险一侧（第 9.1 节的稳健性，每日 delta 自己跟主口径比，四组）：vol 低估 10% 时，标准差变 {rng(base_risk('vol × 0.9', 'sd'))}bp（更大）、得分变 {rng(base_risk('vol × 0.9', 'score'))}bp，最差 5% 反而变好 {rng(base_risk('vol × 0.9', 'cvar5'))}bp；高估 10% 时，得分变 {rng(base_risk('vol × 1.1', 'score'))}bp，但最差 5% 变 {rng(base_risk('vol × 1.1', 'cvar5'))}bp（更差）。成本也跟着变，但小得多：每日 delta 的成本从 {c0:.1f}bp 变成 {c9:.1f} / {c11:.1f}bp（711 只三组加权；vol 低 → gamma 大 → 调得多）。用事后真实的波动查 delta，四组得分能高 137–215bp，但现成的预测（HAR、宏观变量）都拿不到（第 5.5 节）。</p>
{fig("vf_leland.png", 720, f"图 8-1 左：手续费折成的波动率调整量（红 = 调高，蓝 = 调低），灰色是＂vol 估错 ±10%＂的范围。右：按公式，每天对冲一年要付的手续费：一年期平值 call（Leland 闭式解）和起息日的雪球（本章 8.3 的 HWW 求解器，公允票息）。")}
<h2>8.2 在我们的数据里有多大（第 168 步）</h2>
<p><b>vol 每天更新多付多少手续费</b>：把每天目标持仓的变化拆成两部分：vol 不变时股价和时间带来的变化，加上 vol 更新带来的变化。按每日 delta、只算手续费（图 8-2）：</p>
<ul>
<li>vol 更新只占目标变化的 {100 * _vu.share_vol.min():.0f}%–{100 * _vu.share_vol.max():.0f}%；</li>
<li>{('约 ' + format(100 * _vu.opp.mean(), '.0f') + '%') if round(100 * _vu.opp.min()) == round(100 * _vu.opp.max()) else (format(100 * _vu.opp.min(), '.0f') + '%–' + format(100 * _vu.opp.max(), '.0f') + '%')} 的天里，vol 更新跟股价带来的变化方向相反，互相抵掉一部分；</li>
<li>所以 vol 更新单独多付的手续费只有 {_vu.fee_vol_bp.min():.2f}–{_vu.fee_vol_bp.max():.2f}bp / 份（每日对冲的手续费合计 {_vu.fee_tot_bp.min():.1f}–{_vu.fee_tot_bp.max():.1f}bp）。</li>
</ul>
<div class="key"><b>固定波动率省不了手续费</b>：vol 每天更新多付的不到 0.2bp / 份。跟带教说的＂固定了波动率就失去了做这个项目本身的意义＂一致：波动率要每天更新，它影响的是 delta 准不准（风险），不是手续费。</div>
{fig("vf_volupd.png", 720, "图 8-2 左：目标持仓每天的变化 Σ|Δq| 里，股价和时间带来的、vol 更新带来的各占多少（两部分会互相抵，所以加起来超过 100%）。右：只算手续费、每天调到目标时的手续费，以及其中 vol 更新单独多付的。不含起息、结束、敲入当天。")}
<p><b>手续费跟第一条的公式对不对得上</b>：逐份合约把公式预测的手续费加起来，跟实际付的比（A + B + D，{int(_lab.n):,} 份；去掉起息、结束、敲入当天）：实际平均 {_lab.fee_act_bp:.1f}bp，公式 {_lab.fee_pred_bp:.1f}bp，实际是公式的 {_lab.ratio:.2f} 倍；逐份的对数相关 {_lab.corr_log:.2f}。公式偏高，可能是因为 σ 用的是 blended HV、2 倍上限在 gamma 最大的地方截住了持仓（没有拆开验证；这里的实际手续费没有加涨跌停不能交易的规则）。按起息时的波动分十档，实际手续费都在 {VFF.fee_act_bp.min():.1f}–{VFF.fee_act_bp.max():.1f}bp，<b>几乎不随波动水平变</b>，跟第一条说的一样（图 8-3）。</p>
{fig("vf_fee_vol.png", 720, "图 8-3 左：按起息时的波动分十档，每份合约每日对冲实际付的手续费（黑）和 Leland 公式的预测（红）。右：逐份合约，实际 vs 公式（对数坐标，颜色越深合约越多）。A + B + D，只算手续费、每天调到 delta。")}
<h2>8.3 把手续费放进 delta：HWW（第 167 步）</h2>
<p><b>做法</b>（按 Chen 2010 第 3.1 节对 Leland 1985、HWW 1994 的转述；两篇原文拿不到）：卖方的组合是＂负的雪球＂。按 HWW，含手续费的雪球价值 U 满足 Black–Scholes 型的方程，只是波动率换成 σ_调² = σ² + (买费率 + 卖费率) × σ × √(2/(πδ)) × sign(U 的 gamma)，对冲就每天调到这个 U 的 delta。只改了必须改的：</p>
<ol>
<li>σ 用最终设定的局部波动（同每日 delta 用的那张倾斜曲面，按当天的 blended HV 水平），这样跟每日 delta 的差只来自手续费那一项；</li>
<li>敲入前、敲入后两个状态一起解（非线性的方程不能像 op 那样四条腿分开解再相加），另写了一个求解器，观察日、障碍、记录日照 op 的约定；</li>
<li>δ = 1/252（每天调一次），买万 2、卖万 7（带教给的数）；</li>
<li>对冲目标 = 每日 delta + [求解器有手续费时的 delta − 求解器没有手续费时的 delta]，所以差别只来自手续费项，不来自两个求解器的网格误差；</li>
<li>主口径还有冲击，冲击不是固定比例，放不进公式。主版本只放手续费；另一个版本把费率换成每日 delta 实际的平均成本率（{1e4 * HWRATE['rate_mid']:.2f}bp，其中手续费 {1e4 * HWRATE['fee_rate_mid']:.2f}bp，买卖合计 {2e4 * HWRATE['rate_mid']:.1f}bp）。这个成本率不含起息、结束那两笔（HWW 那一项只管存续期内的逐日调仓）；这一条是登记以后、算之前补的，含那两笔是 {1e4 * HWRATE['rate_all']:.2f}bp。</li>
</ol>
<p><b>检查</b>（事先登记）：</p>
{table(["检查", "结果", "过没过"], [
    ["Leland 闭式解：平的波动、单个卖出 call，HWW 价格 vs BS(σ_调)", f"差 {abs(float(ck2.value)):.1e}", "过"],
    ["HWW 的主要结论：gamma 变号的组合（买 K = 0.9、卖 K = 1.1 的价差）合起来对冲更省", f"合起来 {float(ck3a.value):.1f}bp，分开 {float(ck3b.value):.1f}bp", "过"],
    ["没有手续费时，求解器 vs 现在的局部波动表：价值", f"最大差 {float(ck1.value):.4f}（第一版网格 {float(ck1g.value):.4f}，价格、时间步长各减半后降到现在这个数）", "差一点（登记的门槛 0.001）"],
    ["同上：delta", f"差的中位数 / 90% / 最大 {ck1d.value}", "过"],
    ["网格再加密一倍，调整量变多少", f"敲入前 {100 * float(ck4[0].value):.1f}%、敲入后 {100 * float(ck4[1].value):.1f}%", "过（门槛 10%）"],
    ["票息网格插值 vs 直接解", f"|delta 差| 最大 {max(float(c.value) for c in ck5):.4f}", "过（门槛 0.005）"],
], cls="small wide", text_cols=3)}
<p class="note">没有手续费时价值差最大的点在快到期（第 230 天）、敲入线和敲出线附近，那里价值几乎是跳的；求解器加密一倍差就减半，是网格误差，不是合约条款写错了。登记写的是＂检查不过就停＂；这一条没过、我们没有停，是偏离登记：对冲用的是调整量（有手续费 - 没有手续费，同一个网格），它在加密后只变 {100 * max(float(c.value) for c in ck4):.1f}%，价值差不影响对冲目标，所以往下做了。局部波动在 vol 10%、20% 两档的一些地方被 op 截在下限 0.5%，那里调低后的波动率会小于 0，截在 0；那些地方波动率本来就接近 0，影响可以忽略。</p>
<p><b>HWW 把 delta 改了多少</b>（图 8-4；A + B + D 的真实合约逐日，都截过 2 倍上限）：HWW 目标跟每日 delta 的差，绝对值中位数 {HWAQ['median']:.4f}、90% 分位 {HWAQ.q90:.3f}（名义本金），{pc(HWAQ.gt001)} 的合约日超过 0.01，超过 0.05 的 {pc(HWAQ.gt005, 1)}。改得多的地方在 gamma 大的地方：敲入线、敲出线附近，快到期。平均下来 HWW 比每日 delta 少拿 {-100 * HWTS.loc['全部', 'mean_adj']:.1f}% 名义本金，少拿的地方在没敲入、S/S0 在 0.9–1.05（敲出线下面一点）；在敲入线附近（0.75–0.85）和敲入以后，HWW 反而多拿（图 8-4 下排）。按 gamma 的正负分：卖方 long gamma 的天占 {100 * HWTS.loc['卖方 long gamma', 'share']:.0f}%，HWW 把波动率调低，平均少拿 {-100 * HWTS.loc['卖方 long gamma', 'mean_adj']:.2f}%；short gamma 的天调高，多拿 {100 * HWTS.loc['卖方 short gamma', 'mean_adj']:.2f}%。</p>
{fig("vf_hww_shape.png", 720, "图 8-4 vol 40%、公允票息时，局部波动 delta（实线）和 HWW delta（虚线），以及两者的差（下排）。左：没敲入；右：已敲入。虚线竖线是敲入线 75% 和敲出线 100%。")}
<p><b>结果</b>（主口径，四组和 A + B + D 合起来；单位 bp / 份；成本、方向斜率是＂HWW / 每日 delta＂）：</p>
{table(["组", "得分差", "均值差", "标准差差", "成本", "最差 5% 差", "方向斜率"], hw_rows, cls="small wide")}
{fig("vf_hww_result.png", 720, "图 8-5 HWW 相对每日 delta 的得分差（黑点），拆成省下的成本、不含成本的均值、标准差三块（三块相加 = 得分差）。左：只放手续费；右：冲击折成比例。")}
<ul>
<li><b>判定</b>（2021 年以后四组）：只放手续费 {hw_jt(HWN)}{('；冲击折成比例 ' + hw_jt(HWI)) if hi is not None else ''}；五组 {hw_jt(HWN, HWJ5)}；冲击 Y = 0.5 时 {hw_jt(HWN, HWJY)}。</li>
<li><b>多重检验</b>（第 152b 步的方法全集，共 {len(HWSC)} 个，块长 12）：{hw_mt(HWN)}{('；冲击折成比例 ' + hw_mt(HWI)) if hi is not None else ''}。t 为负、而且绝对值不小，说明 HWW 是逐月稳定地比每日 delta 差一点，不是碰巧。t 值只跟 HWW 和每日 delta 有关，方法全集是第 166 步之前（{len(T)} 个 + 2）还是现在（{len(HWSC)} 个）都一样；全集变大只会让 StepM 更难显著。</li>
<li><b>好处从哪来</b>（A + B + D）：省下的成本 {sg(hp.sav)}，不含成本的均值 {sg(hp.gross)}，标准差 {sg(hp.vol)}。</li>
</ul>
<p><b>读法</b>：HWW 没有省成本，反而多付 {-hp.sav:.1f}bp（手续费 + 冲击）：按目标算，它的成交额比每日 delta 多 {100 * (HWTS.loc['全部', 'turnover_ratio'] - 1):.1f}%。long gamma 的那一部分（成交额多 {100 * (HWTS.loc['卖方 long gamma', 'turnover_ratio'] - 1):.1f}%）跟文献说的一致：long gamma 的地方 HWW 把波动率调低，delta 随股价变得更陡，要调得更多（Zakamouline 2005 说这是＂反直觉＂的一面，据 Chen 2010 转述）；雪球的卖方大部分时候是 long gamma。short gamma 的天按文献应该调得更少，实际也多了 {100 * (HWTS.loc['卖方 short gamma', 'turnover_ratio'] - 1):.1f}%，原因没有拆。最差 5% 好 {sg(hp.d_cvar5, 0)}bp、方向斜率小，是<b>方向暴露</b>：下跌的那一半合约，HWW 比每日 delta 多赚 {rng(hw_ud(HWN, '下跌'), 1)}bp（A–D 四组），上涨的那一半少赚 {rng(hw_ud(HWN, '上涨'), 1)}bp；这是因为它在没敲入、S/S0 0.9–1.05 时少拿股票，跟省成本无关，代价是标准差、均值都略差。</p>
<div class="key"><b>HWW 的结论</b>：把手续费直接放进 delta，在雪球上不划算，成本也没省下来：四组得分都比每日 delta 低（{abcd(' '.join(sg(v) for v in hw_d(HWN, 'score')))}），多重检验下 t = {HWSC.loc[HWN, 't_l12']:.2f}，是稳定地差一点；冲击也折进去更差（{sg(hi.d_score) if hi is not None else '—'}）。HWW 是为＂按模型含成本复制＂推出来的，不是为＂少付成本、少担风险＂推出来的；在我们的打分下，处理手续费更有效的是不交易带（WW、LMKW），而不是改对冲用的波动率。</div>
<h2>8.4 跟其它把波动和手续费放在一起的方法比</h2>
{table(["方法", "怎样用到波动和手续费", "得分差（A + B + D）", "判定 1 / 2", "StepM 显著"], cmp_rows, cls="small wide", text_cols=2)}
<p class="note">HWW 两行的最后一列是它的 t 值（第 152b 步 {N_MT} 个方法的多重检验；t 值不随方法全集变）；其余行同第 6 章。Zakamouline 的判定、StepM 那两格是 γ = 30 那一个。事后真实波动用了未来信息，只说明＂vol 猜得准很值钱＂，不是能用的方法。</p>
<h2>8.5 小结</h2>
<div class="key"><b>结论</b>：波动率和手续费的关系有三层。一，每天的手续费 ∝ 波动 × gamma，但 gamma 随波动变小，所以一份合约一年的手续费几乎不随波动水平变（我们的数据里 {VFF.fee_act_bp.min():.0f}–{VFF.fee_act_bp.max():.0f}bp，跟 Leland 公式对数相关 {_lab.corr_log:.2f}）。二，手续费可以折成波动率：按带教给的费率每天调一次，只相当于 ±{HWLC.adj_up_pt.median():.2f} 个百分点，比 vol 估错 10% 小一个数量级；把它放进 delta（HWW），A + B + D 得分差 {sg(hp.d_score)}bp，成本反而多付 {-hp.sav:.1f}bp（卖方大多 long gamma，调低波动率让 delta 更陡），最差 5% 好一些（{sg(hp.d_cvar5, 0)}bp），但那是方向暴露。三，vol 每天更新几乎不多付手续费（{_vu.fee_vol_bp.max():.2f}bp 以内），固定 vol 省不了钱；vol 的作用在风险一侧：低估 10% 时每日 delta 的得分变 {rng(base_risk('vol × 0.9', 'score'))}bp，高估 10% 时最差 5% 变 {rng(base_risk('vol × 1.1', 'cvar5'))}bp（成本只变 {c9 - c0:+.1f} / {c11 - c0:+.1f}bp）；事后真实的波动能让得分高 137–215bp，但现成的预测拿不到。所以在这个课题里，＂波动和手续费的权衡＂主要通过 gamma 体现在带的宽度上（WW、LMKW），而不是通过调对冲用的波动率。</div>
""")

# ───────────────────────── 第 9 章 ─────────────────────────
VARS = ["vol × 0.9", "vol × 1.1", "只算手续费", "不加涨跌停"]
rb_rows = []
for h in CAND:
    r = RB[RB.rule == h].set_index("variant")
    rb_rows.append([nm(h)] + [f"{abcd(r.loc[v, 'd_score'])}（{'过' if r.loc[v, 'crit1_score'] else '不过'} / {'过' if r.loc[v, 'crit2_direction'] else '不过'}）" for v in VARS])
bk_rows = [[nm(h), abcd(BK.loc[h, "day_sd_rel"]), abcd(BK.loc[h, "total"]), c_need(h)] for h in CAND]
cp = CAP.set_index(["cap", "rule"])
cap_rows = [[f"{c:g} 倍" if c < 100 else "不设上限", abcd(cp.loc[(c, BASE), "d_score_vs_daily_cap2"]), abcd(cp.loc[(c, WW), "d_score_vs_daily_cap2"]), abcd(cp.loc[(c, LMKW), "d_score_vs_daily_cap2"])]
            for c in sorted(set(CAP.cap))]
sections.append(f"""
<h1>第 9 章 稳健性、c 取多少、2 倍上限、整本账</h1>
<div class="lead"><b>这一章讲什么</b>：换一些设定，结论还成不成立；c（看重标准差的程度）和 2 倍上限这两个要带教定的参数，换成别的会怎样；把所有合约合成一本账看。</div>
<h2>9.1 稳健性（网络不重训、规则不重选参数）</h2>
{fig("robust.png", 720, "图 9-1 三个比较对象在五种设定下的得分差，每个点是＂2021 年以后＂四组里的一组。")}
{table(["方法"] + VARS, rb_rows, cls="small wide", hl=hl_cand)}
<p class="note">括号里是判定 1 / 2。LMKW 在"只算手续费"时就是 WW 带，它的那点好处要靠冲击成本，也要靠涨跌停规则。前馈单个网络 8 个里只有 2 个在 vol × 1.1 时两个判定仍都过。</p>
<h2>9.2 c 取多少</h2>
{fig("c.png", 620, "图 9-2 得分 = 均值 - c × 标准差，c 从 0 到 3（只重算，不重训）。线 = 四组里最差的一组，阴影 = 最差到最好。")}
<p>对称 WW 带要 c &lt; 1.23、LMKW 要 c &lt; 1.51 才四组都赢；不交易带集成任何 c 都赢。看重标准差越多（c 大），带越不划算，因为带的风险比每日 delta 大。</p>
<h2>9.3 2 倍上限换成别的</h2>
{table(["上限", "每日 delta", nm(WW), nm(LMKW)], cap_rows, cls="small wide")}
<p class="note">四组得分差，都比 2 倍时的每日 delta。收紧到 1.5 倍四组都更差；放宽到 3 倍时 12 格里 10 格为正，不设上限时好坏参半。第 164 步的读法是：跟 2 倍的差多数在噪声量级以内，挑不出 2 倍和 3 倍哪个更好。网络是在 2 倍下训的，放宽要重训，所以没放进这张表。</p>
<h2>9.4 整本账</h2>
{table(["方法", "整本账日波动比每日 delta（四组）", "整本账总损益差 bp（四组）", "四组都赢要求的 c"], bk_rows, cls="small wide", hl=hl_cand)}
<p class="note">整本账：每个起息批次的合约等权、逐日加总成一本账；总损益差也按每份名义本金的 bp 算。三个比较对象都没有让整本账的日波动更小，单份合约的标准差好处在整本账上看不到；剩下的是总损益多。</p>
""")

# ───────────────────────── 第 10 章 ─────────────────────────
jw, jl, jb = J.loc[WW], J.loc[LMKW], J.loc[ENS_N]
sl = lambda h: g4row(h, "slope")                      # 完整精度（judge 文件里的字符串只到一位小数）
sb = g4row(BASE, "slope")
sections.append(f"""
<h1>第 10 章 推荐（初稿，最后由带教定；11-11 按＂合理性第一＂改）</h1>
<div class="lead"><b>这一章讲什么</b>：先看合理性，再按得分、可靠性、假设和代价挑。推荐公式的带（WW 带在 MCS 里；LMKW 不在 MCS 里，但 StepM 显著好于每日 delta）；不交易带网络集成得分在三个比较对象里最高、在 MCS 里，但学出来的带不合理，只作对照（11-11 按用户＂合理性是第一步，没有合理性毫无意义＂改）。</div>
{table(["", SHOW[ENS_N], SHOW[WW], SHOW[LMKW]], [
    ["合理性（第一步）", f"不合理：成员 δ 在带里 {NNR['inband']}、秩相关 ≤ {NNR['rho']}、种子分歧 {NNR['spread']}", "按构造合理（围着 delta，宽窄跟 gamma 走）", "按构造合理（同 WW，带更窄）"],
    ["得分差（A + B + D）", sg(e.d_score), sg(w.d_score), sg(l.d_score)],
    ["四组得分差", abcd(jb.d_score), abcd(jw.d_score), abcd(jl.d_score)],
    ["判定 1 / 2", jt(ENS_N), jt(WW), jt(LMKW)],
    ["多重检验", f"StepM 不显著（t = {t_ens:.2f}）；在 MCS 里", "StepM 显著；在 MCS 里", "StepM 显著；不在 MCS 里"],
    ["按年份", f"{min(yN.values()):+.1f} 到 {max(yN.values()):+.1f}，大起大落", f"{min(yW.values()):+.1f} 到 {max(yW.values()):+.1f}，每年为正", f"{min(yr(LMKW, y) for y in yrs_all):+.1f} 到 {max(yr(LMKW, y) for y in yrs_all):+.1f}，每年为正"],
    ["没有漂移的模拟里", f"输（{svr(ENS_N, '模拟检验集').min():+.1f} 到 {svr(ENS_N, '模拟检验集').max():+.1f}）", f"{svr(WW, '模拟检验集').min():+.1f} 到 {svr(WW, '模拟检验集').max():+.1f}", f"{svr(LMKW, '模拟检验集').min():+.1f} 到 {svr(LMKW, '模拟检验集').max():+.1f}"],
    ["学出来的形状", "不是围着 delta 的带，5 个种子分歧大；敲入附近少拿（方向暴露）", "按构造围着 delta，宽窄跟 gamma 走", "同 WW，带更窄"],
    ["假设", "去漂移的 2016–2019 真实行情代表以后；训练样本里的套利去不干净", "局部波动的 delta、gamma 准；平均费率（万 4.5）", "同 WW；另要冲击模型"],
    ["参数从哪来", "训练出来的，5 个种子平均", "公式来自文献；γ = 1000 是事先定的对照", "公式来自文献；η = 1000 同 WW"],
    ["成本、成交天数 / 份", f"{f1(e.cost)}bp，{f1(e.trade_days)} 天", f"{f1(w.cost)}bp，{f1(w.trade_days)} 天", f"{f1(l.cost)}bp，{f1(l.trade_days)} 天"],
    ["c", "任何 c 四组都赢", "c < 1.23 才四组都赢", "c < 1.51 才四组都赢"],
    ["整本账日波动", "高 2.0%–13.4%", "高 2.6%–6.1%", "高 0.7%–1.4%"],
    ["实现", "要存、跑 5 个网络", "一个公式", "一个公式"],
], cls="small wide", text_cols=4)}
<p class="note">每日 delta：成本 {f1(B0.cost)}bp，成交 {f1(B0.trade_days)} 天。LMKW 在 C 组的 +0.0 四舍五入以后是 0，实际略大于 0（+0.03）。</p>
<h2>为什么推荐的带没过事先定的判定</h2>
<ul>
<li><b>判定 1</b>（四组得分都赢）：WW 带只输在 C 组（{jw.d_score.split()[2]}）；LMKW 四组都赢。</li>
<li><b>判定 2</b>（四组方向斜率都不比每日 delta 大）：WW 带在 B、C 组是 {sl(WW)[1]:+.1f}、{sl(WW)[2]:+.1f}，每日 delta 是 {sb[1]:+.1f}、{sb[2]:+.1f}；LMKW 在 B、C 组是 {sl(LMKW)[1]:+.2f}、{sl(LMKW)[2]:+.2f}，每日 delta 是 {sb[1]:+.2f}、{sb[2]:+.2f}。都只大一点，经济上可以忽略。</li>
<li>这里说的＂确定＂，指的是＂把试过的方法都算进去以后，仍然显著好于每日 delta＂（多重检验），不是＂每组都赢＂。</li>
<li><b>为什么用 γ = 1000 而不用早期样本选出的 γ = 300</b>：γ = 1000 是看结果之前就定的对照（以前各阶段一直沿用），不靠这批数据选，不存在挑参数的问题；γ = 300 在 2021 年以后合起来 {sg(T.loc['WW γ300', 'd_score'])}，四组 {abcd(J.loc['WW γ300', 'd_score'])}，跟 γ = 1000 只差几 bp，也没赢满四组。</li>
</ul>
<h2>推荐和对照</h2>
<ul>
<li><b>推荐</b>：WW 带（好处 {sg(w.d_score)}、在 MCS 里），或者变化最小的 LMKW（{sg(l.d_score)}）。好处小，但每年都为正，在没有漂移的模拟里也不输，形状按构造讲得通。</li>
<li><b>对照，不推荐</b>：不交易带集成学出来的带不合理（上表第一行），这一条就够了。只按 c = 1.5 的得分，三个比较对象里它最高（{sg(e.d_score)}；另有两个单种子网络略高，但单种子不可靠），但要一起接受：多重检验下不显著；年份之间大起大落；没有漂移的模拟里输；学出来的不是一个＂带＂、单个种子不可靠；敲入附近少拿是方向暴露，不含成本的均值差一半以上来自 2023 年起息的合约；整本账日波动更高；要训练和维护网络。</li>
<li><b>更看重标准差（c 大）</b>：c ≥ 1.23 时 WW 已不再四组都赢，c ≥ 1.51 时 LMKW 也不再；集成任何 c 都赢，但它不合理，仍不推荐。</li>
</ul>
<div class="key"><b>推荐依赖的前提</b>：delta 用局部波动曲面（BS delta 更差）；c = 1.5；2 倍上限；成本 = 手续费 + 冲击 Y = 0.2 + 涨跌停不能交易；样本只有存续的股票。<b>不推荐</b>：神经网络（学出来的带 / delta 不合理）、DDPG、HedgeNet-1、每 N 天、BS delta、HAR（方向斜率大）、回归（Gain 正但得分没赢）。c 和 2 倍上限要带教定。</div>
""")

# ───────────────────────── 第 11 章 + 附录 ─────────────────────────
sections.append("""
<h1>第 11 章 局限</h1>
<ol>
<li><b>只有存续的股票</b>：跌到退市的股票不在样本里，雪球最坏的那些路径缺了，最差 5% 这类尾部指标偏乐观（早先用退市股、按旧口径和旧规则估过，尾部风险约低估 5%–15%）。</li>
<li><b>冲击模型没用 A 股数据校准</b>：Y = 0.2 取文献下端；LMKW 的那点好处要靠冲击成本。</li>
<li><b>没有期权市场价</b>：所有估值都是模型估值；回归、网络学不到市场隐含波动的真实变化。</li>
<li><b>带宽公式用平均费率</b>（万 4.5），没有用 Hodges–Neuberger 数值解检验这个近似。</li>
<li><b>vol 估错</b>：vol 估高 10% 时前馈单个网络大多不过；事后真实的波动能好 137–215bp，但现成的预测（HAR、宏观）都拿不到。</li>
<li><b>深度对冲的去漂移去不干净</b>：训练样本内的"套利"迭代两次都去不干净；网络在没有漂移的模拟里输；为什么在真实行情里赢、在模拟里输，没有验证。</li>
<li><b>学出来的策略不是文献里的形状</b>：不交易带网络没有学出 Imaki 等 2021 那样围着 delta、宽窄跟 gamma 走的带，5 个种子差得很大；为什么没学出来没查清。</li>
<li><b>模拟器跟真实差得远</b>：没有跳空，涨停天数只有真实的约 1/10、跌停约 1/8。</li>
<li><b>把连续时间的公式用在每日收盘调仓上</b>：WW、LMKW 都是连续盯盘的渐近公式。</li>
<li><b>Zakamouline 的改法是我们自己做的最小改动</b>，费率低于他的适用范围，属于外推。</li>
<li><b>多重检验的检验力低</b>：59 个起息月，约 5 段独立的行情；2024 年初的敲入潮让平稳性只能写成局限。</li>
<li><b>多重检验管不到＂看了结果再设计＂</b>：它只把试过的方法都算进去；第 166、173、174 步的方法是看了 2021 年以后的结果才设计、又在同一批合约上检验的，这种适应性它不能纠正。</li>
<li><b>停牌</b>：停牌期间合约时间不前进。</li>
<li><b>另外 249 只的结果更弱</b>：回归在这组全输，WW 带在这组也输。</li>
<li><b>强化学习</b>：照官方超参数、只训一轮、不手动调，结果是"Cao 的方法原样用在雪球上"，不是调到最好的强化学习。</li>
<li><b>HWW 的两处折中</b>（第 8 章）：冲击不是固定比例，放不进 HWW 的公式，主版本只放手续费，另一个版本把冲击按实际平均成本率折成比例；原文拿不到，按 Chen 2010 的转述做，没有对上原文的数字，只对上了 Leland 闭式解和 HWW＂合起来对冲更省＂的性质。</li>
<li><b>没做的文献方法</b>：Hodges–Neuberger 准确解，GRU，GARCH-MIDAS，GAN 生成器，用期权市场价训练的方法，带跳模型的二次对冲，vega 对冲（国内没有个股场内期权）。</li>
</ol>
<h1>附录 A 术语表</h1>
<table class="wide"><tr><td class="lay" style="width: 380px"><ul>
<li><b>雪球</b>：带敲入、敲出的场外产品；这里是 1 年期、敲入 75%、敲出 100%。</li>
<li><b>敲入 / 敲出</b>：股价跌破 75%（每天看）/ 在观察日回到期初价以上（每月看）。</li>
<li><b>名义本金</b>：每份 300 万；bp 都按它算（1bp = 300 元）。</li>
<li><b>delta</b>：股价变一点，合约价值变多少；也是"该拿多少股票"。持仓 1.0 = 市值相当于名义本金的股票。</li>
<li><b>gamma</b>：delta 变化的快慢；雪球在敲入线附近 gamma 很大。</li>
<li><b>局部波动模型</b>：波动率随股价和时间变的定价模型；这里所有估值和 delta 都用它。</li>
<li><b>blended HV</b>：20、60、120、250 日历史波动的加权平均，每天更新。</li>
<li><b>每日 delta</b>：每天收盘调到局部波动 delta，基准。</li>
<li><b>不交易带</b>：delta 周围的一个范围，持仓在里面就不动。</li>
<li><b>WW 带</b>：Whalley–Wilmott 1997 的带，宽度由手续费和 gamma 决定。</li>
<li><b>LMKW 带</b>：Liu–Muhle-Karbe–Weber 2017，同时考虑手续费和冲击的带，越出带后以有限速度往回调。</li>
<li><b>Leland 调整波动率</b>：按比例付手续费、每隔一段时间调一次的对冲，等于不付手续费、但用一个调过的波动率（Leland 1985）。</li>
<li><b>HWW</b>：Hoggard–Whalley–Wilmott 1994，把 Leland 推广到 gamma 会变号的组合（比如雪球）：对冲者持有的组合 gamma 为正（long gamma）的地方把波动率调低，为负的地方调高。</li>
</ul></td><td class="lay" style="padding-left: 12px"><ul>
<li><b>得分</b>：每份合约损益的均值 − 1.5 × 标准差（Cao 等 2021）。</li>
<li><b>CVaR5 / 最差 5%</b>：最差的 5% 合约的平均损益。</li>
<li><b>Gain</b>：每天不含成本的对冲误差平方和，比每日 delta 少多少（Hull–White 2017）。</li>
<li><b>方向斜率</b>：合约损益对合约期间股价自己涨跌的回归斜率；对冲不该让它变大。</li>
<li><b>神经网络 / 种子</b>：有很多可调参数的函数；种子决定参数的初始值，不同种子会训出不同的网络。</li>
<li><b>集成</b>：几个种子的网络输出取平均。</li>
<li><b>去漂移</b>：给历史合约加权，让加权后股价平均不涨不跌，免得网络学会押方向。</li>
<li><b>强化学习（DDPG）</b>：网络不知道损益公式，只从一步步的奖励里学。</li>
<li><b>多重检验（SPA / StepM / MCS）</b>：把"试了很多方法"算进去，判断好处是不是碰巧。</li>
<li><b>主口径</b>：手续费买万 2 / 卖万 7 + 冲击 Y = 0.2 + 收盘涨跌停不能交易 + 2 倍上限 + 最多 7 天不对冲。</li>
</ul></td></tr></table>
""")


def ref_page():
    md = (ROOT / "docs" / "最终报告_草稿.md").read_text(encoding="utf-8")
    body = md[md.index("## 参考文献"):md.index("## 待核清单")].splitlines()[1:]
    blocks, cur = [], None
    for ln in body:
        ln = ln.strip()
        if not ln or ln.startswith("（作者"):
            continue
        ln = re.sub(r"\*\*(.+?)\*\*", r"\1", ln)
        ln = re.sub(r"\*(.+?)\*", r"\1", ln).replace("`", "")
        if ln.startswith("- "):
            cur[1].append(ln[2:])
        else:
            cur = [ln.rstrip("：:"), []]
            blocks.append(cur)
    html = "".join(f'<h3>{h}</h3><ul class="refs">' + "".join(f"<li>{x}</li>" for x in it) + "</ul>" for h, it in blocks)
    return f"""<h1>附录 B 参考文献（读到什么程度）</h1>
<p class="note">作者、年份、题目按本地文件和首页；期刊名定稿前再核一遍。第一组的全文在 docs/papers/，其余几组本地没有全文。</p>
{html}
<p class="note">数字的出处：研究日志（docs/第三阶段_研究日志.md）第 147–168 步、M1–M3 各步、第 152b 步（多重检验）的结果和独立核对；报告草稿 docs/最终报告_草稿.md；数据 outputs/stocks/grid711/final/。本 PDF 由 report/build_final_report_v2.py 从这些文件生成，图由 src/final_figs_v2.py、src/final_figs.py、src/final_shape.py、src/final_figs_volfee.py 画。</p>"""


sections.append(ref_page())

# ───────────────────────── 排版（同 build_final_report.py） ─────────────────────────
from fontTools import subset as ftsub
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

sections = [s.replace("−", "-").replace("＂", '"') for s in sections]           # 冬青黑体没有 U+2212；源码里 f-string 表达式不能有反斜杠，引号先写成全角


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


SUBDIR = Path(tempfile.gettempdir()) / "final_report_v2_fonts"
SUBDIR.mkdir(exist_ok=True)
FOOT_TXT = "卖出雪球的对冲方法比较（详细版） · 711 只深市个股 · 主口径 = 手续费 + 冲击（Y = 0.2）+ 涨跌停不能交易 · 推荐由带教定"
chars = "".join(sorted(set("".join(sections) + FOOT_TXT + "0123456789/ +-.,%（）()")))
subset_ttf(Path(FONT_DIR) / F_REG, SUBDIR / "zh-regular.ttf", chars)
subset_ttf(Path(FONT_DIR) / F_BOLD, SUBDIR / "zh-bold.ttf", chars)
CSS = CSS.replace("FREG", "zh-regular.ttf").replace("FBOLD", "zh-bold.ttf")
arch = pymupdf.Archive(str(FIG))
arch.add(str(FIG2))
arch.add(str(SH))
arch.add(str(SUBDIR))
PAGE = pymupdf.paper_rect("a4-l")
WHERE = PAGE + (36, 30, -36, -36)
from html.parser import HTMLParser


def split_blocks(html):
    """把一章的 HTML 按最外层元素切成块；标题（h1–h3）跟后面一块绑在一起，免得标题落在页底。
    每块单独排版：PyMuPDF Story 一段内容跨页时，会在后面的页上画出前面带底色的框、表头的残影，所以不让整章一起跨页。"""
    starts = [0]
    for ln in html.splitlines(keepends=True):
        starts.append(starts[-1] + len(ln))

    class P(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=False)
            self.depth, self.cuts, self.tags, self.start = 0, [], [], None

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
                end = self._off() + len(f"</{tag}>")
                self.cuts.append((self.start, end, tag))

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


writer = pymupdf.DocumentWriter(str(Path(tempfile.gettempdir()) / "final_report_v2_tmp.pdf"))
tmp = Path(tempfile.gettempdir()) / "final_report_v2_tmp.pdf"
starts, npage, state = [], 0, {"dev": None, "y": 0.0}
TOP, BOT, X0, X1 = WHERE.y0, WHERE.y1, WHERE.x0, WHERE.x1


def newpage():
    global npage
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
        if more and state["y"] > TOP + 1:                      # 这一块放不下：换页重排
            newpage()
            story = mk(b)
            more, filled = story.place(pymupdf.Rect(X0, TOP, X1, BOT))
        story.draw(state["dev"])
        state["y"] = pymupdf.Rect(filled).y1 + 2
        while more:                                            # 一块比一页还长（长表、长列表）：接着往下一页排
            tall.append((k + 1, b[:40]))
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
final_tmp = Path(tempfile.gettempdir()) / "final_report_v2_final.pdf"
doc.save(str(final_tmp), garbage=4, deflate=True)
doc.close()
shutil.copyfile(final_tmp, OUTFILE)
print(OUTFILE, "pages:", len(pymupdf.open(str(OUTFILE))), "section start pages:", starts, f"{OUTFILE.stat().st_size / 1e6:.1f} MB", "blocks longer than a page:", tall)
