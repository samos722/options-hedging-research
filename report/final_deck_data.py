"""最终报告幻灯片的数据：全部从 outputs/stocks/grid711/final/ 读，写到 report/final_deck_data.json，给 report/build_final_deck.js 用。

python report/final_deck_data.py      # 先跑过 python -m src.final_table
数字跟 report/build_final_report.py（PDF）同一套来源。
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "outputs" / "stocks" / "grid711" / "final"
DH = ROOT / "outputs" / "stocks" / "grid711" / "p3" / "final_dh"
BASE, ENS_N, ENS_F, WW, LMKW = "每日 delta", "ntb_cao_ens5_v5", "ffn_cao_ens5_v5", "对称 WW 带", "LMKW 带 + 有限速度"
SHOW = {ENS_N: "不交易带集成", ENS_F: "前馈集成", WW: "对称 WW 带", LMKW: "LMKW 带 + 有限速度", "每日 BS delta": "BS delta",
        "ntb_cao_s1_ft": "不交易带（微调，种子 1）", "ntb_cao_s2_v5": "不交易带（种子 2）", "WW γ300": "WW γ300（早期选出）",
        "B Delta-Vega-Gamma-Vanna": "回归 Delta-Vega-Gamma-Vanna", "B Hull-White": "回归 Hull–White", "B Delta-only": "回归 Delta-only",
        "B HedgeNet-3": "HedgeNet-3", "HAR 波动 delta": "HAR 波动 delta", "HAR 波动 delta + WW 带": "HAR + WW 带"}


PIN = F / "_backup_166pre"          # 同详细版报告（report/build_final_report_v2.py）：主表、判定等按第 166 步之前；多重检验按第 152b 步（MTD）
MTD = F / "mt152b"


def rd(p):
    q = PIN / p
    return pd.read_csv(q if q.exists() else F / p)


T = rd("table_main.csv").set_index("method")
J = pd.concat([rd(f) for f in ("judge_late.csv", "lmkw/judge_lmkw.csv", "rules/judge_rules.csv", "macro/judge_har_late_main.csv",
                               "bs/judge_bs_late.csv", "b/judge_b.csv")], ignore_index=True).drop_duplicates("rule").set_index("rule")
STEP = pd.read_csv(MTD / "stepm_l12.csv").set_index("method")
MCS = pd.read_csv(MTD / "mcs_l12.csv").set_index("method")
SC = pd.read_csv(MTD / "scores.csv").set_index("method")
FACT = json.load(open(MTD / "report" / "facts152b.json"))     # 第 152b 步的数（mt152b/report/facts152b.py 算的）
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


def r1(v):
    return float(round(float(v), 1))


def updown(h):
    m = (U.rule == h).values & np.array([(a, b) in G3 for a, b in zip(U["sample"], U.kind)])
    u = U[m]
    out = {}
    for half in ("上涨", "下跌"):
        x = u[u.half == half]
        out[half] = float((x.n * x.d_mean).sum() / x.n.sum())
        out[half + "_n"] = int(x.n.sum())
    return out


def jt(h):
    j = J.loc[h]
    return f"{'过' if j.crit1_score else '不过'} / {'过' if j.crit2_direction else '不过'}"


def c_need(h):
    lo, hi = 0.0, float("inf")
    for part in CB.loc[h, "breakeven"].split("|"):
        part = part.strip()
        if part.startswith("任何 c"):
            continue
        m = re.match(r"c ([<>]) ([\d.]+) 赢", part)
        v = float(m.group(2))
        lo, hi = (max(lo, v), hi) if m.group(1) == ">" else (lo, min(hi, v))
    if lo == 0 and hi == float("inf"):
        return "任何 c"
    return " 且 ".join(([f"c > {lo:g}"] if lo > 0 else []) + ([f"c < {hi:g}"] if hi < float("inf") else []))


_SA = pd.read_csv(DH.parent / "final_nnreport" / "screen_all.csv")           # 第 175 步（神经网络详细报告）：_v5 不交易带 5 个成员的合理性
_v5m = _SA[(_SA.family == "v5") & ~_SA.method.str.contains("_ens_")]
NNR = dict(nn_inband=f"{100 * _v5m.delta_in_band.min():.0f}%–{100 * _v5m.delta_in_band.max():.0f}%", nn_rho=f"{_v5m.rho_half_ww.max():.2f}",
           nn_spread=f"{100 * _v5m.seed_spread_gt1.iloc[0]:.0f}%")
D = {}
ud = updown(ENS_N)
D["head"] = dict(n=int(B0.n), n_methods=len(T), n_cfg=182, base_score=r1(B0.score), base_mean=r1(B0["mean"]), base_sd=r1(B0.sd), base_cost=r1(B0.cost),
                 base_td=r1(B0.trade_days), ens=r1(T.loc[ENS_N, "d_score"]), ens_f=r1(T.loc[ENS_F, "d_score"]), ww=r1(T.loc[WW, "d_score"]),
                 lmkw=r1(T.loc[LMKW, "d_score"]), ddpg=int(-T.loc[[h for h in T.index if h.startswith("ddpg") and "回合" not in h], "d_score"].max() // 100 * 100),
                 t_ens=float(round(SC.loc[ENS_N, "t_l12"], 2)), t_ens_f=float(round(SC.loc[ENS_F, "t_l12"], 2)), crit=FACT["crit12"],
                 n_mt=FACT["n_mt"], n_cfg_mt=FACT["n_cfg"], n_later=FACT["n_later"], n_band=FACT["n_band"], band_lo=FACT["band_lo"], band_hi=FACT["band_hi"],
                 n_seed=FACT["n_seed"], n_ens_later=len(FACT["ens"]), n_ts=len(FACT["ts"]), n_mcs_rules=len(FACT["mrule"]), n_mcs_vol=len(FACT["mvol"]),
                 mcs_below=FACT["mcs_below_base"], strict12=FACT["strict12"], ww_t6=FACT["ww_t"]["6"], crit6=FACT["crit6"],
                 n_stepm=int(STEP.superior.sum()), n_mcs=int(MCS.in_R.sum()), n_mcs_max=int(MCS.in_max.sum()),
                 n_mcs_nets=FACT["n_mnet"],
                 p_base=float(round(MCS.loc[BASE, "p_R"], 3)), p_base_max=float(round(MCS.loc[BASE, "p_max"], 3)),
                 p_lmkw=float(round(MCS.loc[LMKW, "p_R"], 3)), p_ww=float(round(MCS.loc[WW, "p_R"], 3)), p_ens=float(round(MCS.loc[ENS_N, "p_R"], 3)),
                 n_nets=len(NETS), nets_lo=r1(T.loc[NETS, "d_score"].min()), nets_hi=r1(T.loc[NETS, "d_score"].max()), nets_med=r1(T.loc[NETS, "d_score"].median()),
                 down_share_n=float(round(100 * ud["下跌_n"] / (ud["下跌_n"] + ud["上涨_n"]), 1)), ens_up=r1(ud["上涨"]), ens_down=r1(ud["下跌"]),
                 bs=r1(T.loc["每日 BS delta", "d_score"]), bs_cvar=r1(T.loc["每日 BS delta", "d_cvar5"]),
                 **NNR)
# 得分差条形图（不含每 N 天、HedgeNet-1、DDPG：差得太远，另写）
BAR = ["每日 BS delta", "B Hull-White", "B Delta-only", "B Delta-Vega-Gamma-Vanna", "B HedgeNet-3", LMKW, WW, "HAR 波动 delta", "HAR 波动 delta + WW 带",
       ENS_F, "ntb_cao_s1_ft", ENS_N, "ntb_cao_s2_v5"]
D["bar"] = [dict(name=SHOW.get(h, h), v=r1(T.loc[h, "d_score"]), both=bool(J.loc[h, "both"]), fam=("D" if h in NETS else "B" if h in (WW, LMKW) else "o")) for h in BAR]
D["far"] = dict(n2=r1(T.loc["每 2 天", "d_score"]), hn1=r1(T.loc["B HedgeNet-1", "d_score"]))
# 好处拆分
SPL = [WW, LMKW, "WW γ300", ENS_N, ENS_F, "ntb_cao_s1_ft", "ntb_cao_s2_v5", "B Delta-Vega-Gamma-Vanna", "每日 BS delta"]
D["split"] = []
for h in SPL:
    r = T.loc[h]
    sav = B0.cost - r.cost
    u = updown(h)
    D["split"].append(dict(name=SHOW.get(h, h), sav=r1(sav), gross=r1(r.d_mean - sav), vol=r1(-1.5 * r.d_sd), tot=r1(r.d_score),
                           up=r1(u["上涨"]), down=r1(u["下跌"])))
# 前沿（放大的那一块）：带族的线 + 点
FAMS = [("delta 容忍带", r"^delta 容忍带 H([\d.]+)$", None), ("固定带宽", r"^固定带宽 H([\d.]+)$", None), ("股价容忍带", r"^股价容忍带 h([\d.]+)$", None),
        ("WW 带", r"^WW γ([\d.]+)$", (WW, 1000.0)), ("Zakamouline 带", r"^Zakamouline γ([\d.]+)$", None), ("LMKW 带", r"^LMKW η([\d.]+)$", (LMKW, 1000.0))]
fr = []
for lab, pat, extra in FAMS:
    pts = [(float(re.match(pat, h).group(1)), h) for h in T.index if re.match(pat, h)]
    if extra:
        pts.append((extra[1], extra[0]))
    pts.sort()
    pts = [(p, h) for p, h in pts if T.loc[h, "sd"] <= 615]
    fr.append(dict(name=lab, x=[r1(T.loc[h, "sd"]) for _, h in pts], y=[r1(T.loc[h, "mean"]) for _, h in pts]))
pt = lambda hs: dict(x=[r1(T.loc[h, "sd"]) for h in hs], y=[r1(T.loc[h, "mean"]) for h in hs])
D["frontier"] = dict(lines=fr, nets=pt([h for h in NETS if "ens5" not in h]), ens=pt([ENS_N, ENS_F]), regs=pt([h for h in T.index if h.startswith("B ") and "WW" not in h and h != "B HedgeNet-1"]),
                     base=pt([BASE]), score=r1(B0.score))
# 稳健性、整本账、c、cap（只放候选）
VARS = ["vol × 0.9", "vol × 1.1", "只算手续费", "不加涨跌停"]
D["robust"] = [[SHOW.get(h, h)] + [f"{RB[(RB.rule == h) & (RB.variant == v)].iloc[0].d_score}（{'过' if RB[(RB.rule == h) & (RB.variant == v)].iloc[0].crit1_score else '不过'} / {'过' if RB[(RB.rule == h) & (RB.variant == v)].iloc[0].crit2_direction else '不过'}）" for v in VARS]
               for h in (ENS_N, WW, LMKW)]
D["book"] = [[SHOW.get(h, h), BK.loc[h, "day_sd_rel"], BK.loc[h, "total"], c_need(h)] for h in (ENS_N, WW, LMKW)]
cp = CAP.set_index(["cap", "rule"])
D["cap"] = [[f"{c:g} 倍" if c < 100 else "不设上限"] + [cp.loc[(c, h), "d_score_vs_daily_cap2"] for h in (BASE, WW, LMKW)] for c in sorted(set(CAP.cap))]
D["cand"] = {SHOW[h]: dict(score=r1(T.loc[h, "d_score"]), mean=r1(T.loc[h, "d_mean"]), sd=r1(T.loc[h, "d_sd"]), cost=r1(T.loc[h, "cost"]),
                           td=r1(T.loc[h, "trade_days"]), judge=jt(h), gain=r1(100 * T.loc[h, "gain"])) for h in (ENS_N, WW, LMKW)}
rl = []
for k in ("ddpg", "ddpg6"):
    for d in ("v2", "v5"):
        v = json.load(open(DH / f"{k}_cao_s0_{d}_rl.json"))["vals"]
        b = min(v, key=lambda e: v[e]["loss"])
        rl.append(dict(cfg=f"{k} / {d}", ep=int(b), loss=float(round(v[b]["loss"], 3))))
D["rl"] = rl
(ROOT / "report" / "final_deck_data.json").write_text(json.dumps(D, ensure_ascii=False, indent=1), encoding="utf-8")
print("写到 report/final_deck_data.json；", {k: (len(v) if isinstance(v, list) else "…") for k, v in D.items()})
