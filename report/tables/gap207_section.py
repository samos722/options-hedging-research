"""第 207 步（研究日志第 207 步登记、结果）：隔夜大跳空的上限检查，雪球、call 两份每 30 分钟报告各一页。
数字读 p3/final_gap207/table_{prod}.csv（上限）、p3/final_event189/summary.csv 和 p3/final_macro197/effect_{prod}.csv（能事先知道的条件）；
图 = report/gap207_figs.py（gap207.png）。文字里的每一条都有 assert。
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "outputs" / "stocks" / "grid711" / "p3"
G4 = ["711 1 月起息", "711 7 月起息", "另外 249 只 1 月起息", "711 其余月份"]
ALL = "711 只三组合起来"
BASE = "每日 delta｜收盘"
QV = ["上帝视角 1%", "上帝视角 5%", "上帝视角 10%", "上帝视角 20%", "每晚调回 δ"]
RV = ["粗上限 1%", "粗上限 5%", "粗上限 10%", "粗上限 20%"]
RULES = {"sb": ("盘中推荐", "收盘推荐"), "call": ("盘中规则", "收盘规则")}
COND = {"A1": "宏观数据公布前一晚（13 类）", "A1h": "宏观数据公布那天带宽减半", "A2": "夜里公布的宏观数据前一晚", "A2h": "夜里公布的宏观数据那天带宽减半",
        "C1": "长假前（≥ 4 个自然日）", "C2": "周末和长假前", "C2h": "周末和长假前那天带宽减半", "B1": "前一晚标普大动（前 10%）",
        "B3": "前一晚标普大动（前 20%）", "B4": "前一晚纳斯达克大动（前 10%）", "B1D1": "前一晚标普大动 + 市场波动高时带宽减半",
        "D1": "沪深 300 波动高时带宽减半", "D3": "沪深 300 波动高减半、低放宽", "V1": "VIX 高时带宽减半", "U1": "离岸人民币大动", "U3": "美股时段 FXI 大动",
        "M1": "沪深 300 开盘大跳空", "M2": "沪深 300 前一天大动", "MG1": "融资余额大变"}


def _earlier(prod):
    """第 189、197 步按"事先能知道"的条件，711 只合起来的标准差、均值变化（加 − 不加），每条规则取标准差降得最多的 3 个。"""
    parts = []
    if prod == "sb":
        s = pd.read_csv(P3 / "final_event189" / "summary.csv")
        parts.append(pd.DataFrame(dict(rule=s["规则"], cond=s["条件"], trig=s["触发"].astype(float), d_sd=s["标准差"].astype(float), d_mean=s["均值"].astype(float), step="189")))
    e = pd.read_csv(P3 / "final_macro197" / f"effect_{prod}.csv")
    parts.append(pd.DataFrame(dict(rule=e["rule"], cond=e["cond"], trig=100 * e["触发天数占比"].astype(float), d_sd=e["711 条件作用 标准差"].astype(float),
                                   d_mean=e["711 条件作用 均值"].astype(float), step="197")))
    X = pd.concat(parts, ignore_index=True)
    X = X[X.cond.isin(COND)]
    top = pd.concat([g.sort_values("d_sd").head(3) for _, g in X.groupby("rule", sort=False)])
    return X, top


def section(prod, table, img, sg, f0, head="四（续）"):
    A, B = RULES[prod]
    T = pd.read_csv(P3 / "final_gap207" / f"table_{prod}.csv")
    v = lambda r_, ver, g, c: float(T[(T.rule == r_) & (T.version == ver) & (T.group == g)].iloc[0][c])
    sd0 = {r_: v(r_, "基础", ALL, "sd") for r_ in (BASE, A, B)}
    # 检查：每日对冲加标记不变；收盘规则每晚调回 δ = 每日对冲
    for g in G4 + [ALL]:
        assert abs(v(BASE, "上帝视角 5%", g, "sd") - v(BASE, "基础", g, "sd")) < 1e-9 and abs(v(BASE, "每晚调回 δ", g, "sd") - v(BASE, "基础", g, "sd")) < 1e-9
        assert abs(v(B, "每晚调回 δ", g, "sd") - v(BASE, "基础", g, "sd")) < 1e-6
    K = pd.read_csv(P3 / "final_gap207" / f"check_{prod}.csv")
    Fg = pd.read_csv(P3 / "final_gap207" / f"flags_{prod}.csv")
    miss = (1 - Fg.gap_share.max(), 1 - Fg.gap_share.min())
    assert ((0.09, 0.13) if prod == "sb" else (0.02, 0.04))[0] < miss[0] and miss[1] < ((0.09, 0.13) if prod == "sb" else (0.02, 0.04))[1]   # 注释里写的"约 10%～12% / 约 3%"
    assert (K.value.abs() < 0.03).all()
    rng4 = lambda r_, ver, c: (min(v(r_, ver, g, c) for g in G4), max(v(r_, ver, g, c) for g in G4))
    T1 = []
    for r_ in (A, B):
        for ver in QV:
            lo, hi = rng4(r_, ver, "d_sd_base")
            T1.append([r_, ver.replace("上帝视角 ", "最大的 ").replace("每晚调回 δ", "每晚"), sg(v(r_, ver, ALL, "d_sd_base"), 1) + f"（{100 * v(r_, ver, ALL, 'd_sd_base') / sd0[r_]:+.1f}%）",
                       f"{sg(hi, 1)} ～ {sg(lo, 1)}", sg(v(r_, ver, ALL, "d_mean_base"), 1), sg(v(r_, ver, ALL, "d_cvar5_base"), 1), f"{v(r_, ver, ALL, 'd_trade_days_base'):.1f}"])
    T2 = [[("每日对冲" if r_ == BASE else r_)] + [sg(v(r_, ver, ALL, "d_sd_base"), 0) + f"（{100 * v(r_, ver, ALL, 'd_sd_base') / sd0[r_]:+.0f}%）" for ver in RV]
          for r_ in (BASE, A, B)]
    X, top = _earlier(prod)
    T3 = [[r.rule, COND[r.cond], f"{r.trig:.0f}%", sg(r.d_sd, 1), sg(r.d_mean, 1)] for r in top.itertuples()]
    # 文字用的数
    qa = [v(A, ver, ALL, "d_sd_base") for ver in QV[:4]]
    qb = [v(B, ver, ALL, "d_sd_base") for ver in QV[:4]]
    q4 = [v(r_, ver, g, "d_sd_base") for r_ in (A, B) for ver in QV[:4] for g in G4]
    pmax = max(-v(r_, ver, g, "d_sd_base") / v(r_, "基础", g, "sd") for r_ in (A, B) for ver in QV[:4] for g in G4)
    qm = [v(r_, ver, ALL, "d_mean_base") for r_ in (A, B) for ver in QV[:4]]
    r1 = v(BASE, "粗上限 1%", ALL, "d_sd_base")
    r20 = v(BASE, "粗上限 20%", ALL, "d_sd_base")
    r4 = [v(BASE, ver, g, "d_sd_base") / v(BASE, "基础", g, "sd") for ver in RV for g in G4]
    m1 = v(BASE, "粗上限 1%", ALL, "d_mean_base")
    m20 = v(BASE, "粗上限 20%", ALL, "d_mean_base")
    ebest = X.sort_values("d_sd").iloc[0]
    seq = {r_: [v(r_, ver, ALL, "d_sd_base") for ver in QV] for r_ in (A, B)}
    vd = [v(B, ver, ALL, "d_sd_daily") for ver in QV[:4]]
    assert min(vd) > 0
    mono = {r_: all(b_ <= a_ + 1e-9 for a_, b_ in zip(x_, x_[1:])) for r_, x_ in seq.items()}
    share1 = {r_: seq[r_][0] / seq[r_][-1] for r_ in (A, B)}                     # 最大的 1% 占每晚都调的降幅
    days = {r_: (v(r_, QV[0], ALL, "d_trade_days_base"), v(r_, QV[-1], ALL, "d_trade_days_base")) for r_ in (A, B)}
    if all(mono.values()):
        assert all(0.3 < x_ < 0.5 for x_ in share1.values())
        cnt_txt = (f"711 只合起来，两条规则都是调回 δ 的夜越多降得越多（每晚最多；分组看不都单调）；但最大的 1% 那几晚就占了每晚都调的约四成"
                   f"（{A} {100 * share1[A]:.0f}%、{B} {100 * share1[B]:.0f}%），多调仓只有 {days[A][0]:.1f} 天，每晚都调要多 {days[A][1]:.0f}～{days[B][1]:.0f} 天：挑得准有用，只是能降的总量小。")
    else:
        assert mono[B] and not mono[A] and max(seq[A]) - min(seq[A]) < 1.0
        assert min(v(A, ver, "另外 249 只 1 月起息", "d_sd_base") for ver in QV[:4]) > 0
        cnt_txt = (f"711 只合起来，{B}调回 δ 的夜越多降得越多（每晚最多；分组看不都单调），最大的 1% 占每晚都调的 {100 * share1[B]:.0f}%；"
                   f"{A}不管调多少夜都只降 {-max(seq[A]):.1f}～{-min(seq[A]):.1f}，另外 249 只那组反而略升。")
    assert max(q4) < 2 and pmax < 0.03 and r1 < 0 and r20 < 0 and max(r4) < 0           # 下面的文字按这几条写的
    if prod == "sb":
        en = [v(A, "每晚调回 δ", g, c) for g in G4 for c in ("d_sd_base",)]
        em = [v(A, "每晚调回 δ", g, "d_mean_base") for g in G4]
        ec = [v(A, "每晚调回 δ", g, "d_cvar5_base") for g in G4]
        assert max(en) < 0 and max(em) < 0 and max(ec) < 0 and m1 < 0
        sign_txt = f"雪球卖方在大跳空那天平均是赚的，记 0 以后均值少 {f0(-m1)}～{f0(-m20)}"
        extra = (f"<li><b>每晚都调回 δ 不用预测</b>：{A}每晚收盘调回 δ，四组标准差都降（{sg(max(en), 1)} ～ {sg(min(en), 1)}），但均值少 {f0(-max(em))} ～ {f0(-min(em))}、"
                 f"最差 5% 也差 {f0(-max(ec))} ～ {f0(-min(ec))}，多调 {v(A, '每晚调回 δ', ALL, 'd_trade_days_base'):.0f} 天。这是看完结果才注意到的，没有登记，不算候选。</li>")
    else:
        en = [v(A, "每晚调回 δ", g, "d_sd_base") for g in G4]
        assert m1 > 0 and max(abs(x) for x in en) < 2
        sign_txt = f"call 卖方在大跳空那天平均是亏的，记 0 以后均值多 {f0(m1)}～{f0(m20)}"
        extra = f"<li><b>每晚都调回 δ 也没用</b>：{A}每晚收盘调回 δ，四组标准差只变 {sg(min(en), 1)} ～ {sg(max(en), 1)}，均值少 {f0(-v(A, '每晚调回 δ', ALL, 'd_mean_base'))}。</li>"
    if prod == "sb":
        opt_txt = "<li><b>要降这一块，得用期权这类非线性工具调 gamma</b>（或者减小规模）：雪球卖方多数时候本来做多 gamma，大跳空那天平均是赚的，要降这块标准差得把 |gamma| 调小，多半是卖出期权，会把那天赚的也让出去。这超出了只用股票对冲的范围，本研究没有测。</li>"
    else:
        opt_txt = "<li><b>要降这一块，得用期权这类非线性工具调 gamma</b>（或者减小规模）：call 卖方做空 gamma，要买 gamma，比如在预计的大事前买短期期权，要付期权费。这超出了只用股票对冲的范围，本研究没有测。</li>"
    p1 = f"""
⟪gap⟫<h2>{head}：要是事先知道哪几晚会大跳空（上帝视角的上限）</h2>
<p>问题：预测到隔夜会有大的波动，收盘先把敞口抹掉（调回 δ），标准差能不能降。能事先知道的条件（宏观数据公布前一晚、前一晚美股大动、周末和长假前等）之前测过，见下一页。这一页做上限：事后挑出隔夜跳空（开盘 / 前一天收盘）绝对值最大的 1%～20% 的夜，以及每晚，前一天收盘调回 δ。用了未来信息，只说明最多能降多少，不是规则（第 207 步）。</p>
{img("gap207.png", 590)}
{table(["规则", "上帝视角：调回 δ 的夜", "标准差变化（711 只合起来）", "四组", "均值变化", "最差 5% 变化", "多调仓天数"], T1, cls="wide small", text_cols=2, widths=[70, 110, 140, 120, 70, 80, 70])}
<p class="note">都跟同一条规则不加标记比，bp / 份，2021 年以后。“最大的 q”= |跳空| 在同一个样本集的全部合约日里排前 q 的夜；没有开盘价的夜（雪球约 10%～12%、call 约 3%）不标记。收盘规则“每晚”= 每日对冲。不加标记时标准差（711 只合起来）：每日对冲 {f0(sd0[BASE])}、{A} {f0(sd0[A])}、{B} {f0(sd0[B])}。左图 = 上表；右图见下一页。</p>
<ul>
<li><b>上帝视角也只降一点</b>：711 只合起来，调回 δ 的夜从最大的 1% 加到 20%，{A}标准差降 {-max(qa):.1f}～{-min(qa):.1f}，{B}降 {-max(qb):.1f}～{-min(qb):.1f}；四组里最多也只降 {100 * pmax:.1f}%。均值同时变 {sg(min(qm), 1)} ～ {sg(max(qm), 1)}。每日对冲收盘时持仓本来就是 δ，加不加标记逐份一样；{B}就算上帝视角，标准差也还比每日对冲高 {min(vd):.1f}～{max(vd):.1f}（711 只合起来，最大的 1%～20%）。{cnt_txt}</li>
{extra}
</ul>
"""
    p2 = f"""
⟪gap2⟫<h2>{head}：大跳空的风险在哪</h2>
{table(["粗上限：那一天损益记 0", "最大的 1%", "5%", "10%", "20%"], T2, cls="wide small", text_cols=1)}
<p class="note">大跳空之后那一天（含跳空）的整天损益直接记 0，标准差变化（711 只合起来，bp / 份），括号里是占不清零时标准差的比例。上一页右图。</p>
{table(["规则", "能事先知道的条件（第 189、197 步）", "触发", "标准差变化", "均值变化"], T3, cls="wide small", text_cols=2)}
<p class="note">加了条件 − 不加，711 只合起来，每条规则列标准差降得最多的 3 个；触发 = 触发的天数占比（调回 δ 或带宽减半）。</p>
<ul>
<li><b>大跳空那几天在标准差里占得不少</b>：每日对冲把最大的 1% 那几天的损益记 0，标准差（711 只合起来）就降 {f0(-r1)}，20% 降 {f0(-r20)}；四组都降（{100 * -max(r4):.0f}%～{100 * -min(r4):.0f}%）。收盘调回 δ 能去掉的只是持仓偏离 δ 的那一小块（上一页），所以那几天的风险多半不在 delta 敞口上。这跟 gamma 的解释一致：损益约等于 ½ × Γ × S² × 跳空²，不管往哪边跳，用股票对冲不掉（Merton 1976）。但这是解释：粗上限把那一整天都记 0（跳空、盘中、期权估值变化、成本都去掉了），我们没有把那天的损益拆成 gamma、delta 两块来验证；它也去掉了那天的平均收益（{sign_txt}），只是量级参考。</li>
<li><b>能事先知道的条件也在这个量级</b>：降得最多的是{ebest.rule}加“{COND[ebest.cond]}调回 δ”（{ebest.trig:.0f}% 的夜都调），标准差 {sg(ebest.d_sd, 1)}，均值 {sg(ebest.d_mean, 1)}。</li>
{opt_txt}
</ul>
"""
    return [p1, p2]

