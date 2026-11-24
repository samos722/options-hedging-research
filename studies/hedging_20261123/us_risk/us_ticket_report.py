"""Build the US research note and figure from published aggregate results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from us_risk.us_tail_fee_study import path
from us_ticket_etf import file

YEARS = (2019, 2021, 2025)
HERE = Path(__file__).resolve().parents[1]


def table(cols, rows):
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def number(value):
    return f"{value:+.3f}".replace("-", "−")


def chart(s):
    rows = s.sort_values(["year", "names"])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(
        ncols=2,
        figsize=(9, 4),
        sharey=True,
        gridspec_kw={"wspace": 0.2},
        layout="constrained",
    )
    for a in ax:
        a.axvline(0, color="#354751", lw=0.85, zorder=1)
        a.grid(axis="x", alpha=0.2)
        a.spines[["top", "right", "left"]].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.set_axisbelow(True)
    ax[0].scatter(
        rows.cost_saved_bp,
        y - 0.16,
        label="Costs saved",
        marker="s",
        color="#087e71",
        s=34,
        zorder=3,
    )
    ax[0].scatter(
        rows.holding_gain_bp,
        y + 0.16,
        label="Holding P&L",
        marker="D",
        color="#b05e37",
        s=32,
        zorder=3,
    )
    ax[0].scatter(
        rows.mean_net_bp, y, label="Net P&L gain", color="#172e46", s=39, zorder=4
    )
    ax[0].set_yticks(
        y, [f"{int(a.year)}  ·  {int(a.names)} stocks" for a in rows.itertuples()]
    )
    ax[0].invert_yaxis()
    ax[0].set_title("Mean gain versus daily hedging", fontsize=11)
    ax[0].set_xlabel("bp per ten-session book")
    ax[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.53, -0.17),
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    ax[1].hlines(y, rows.es_diff_bp, rows.upper, color="#99846a", lw=2)
    ax[1].scatter(
        rows.es_diff_bp, y, c="#172e46", s=36, zorder=3, label="Sample ES difference"
    )
    ax[1].scatter(
        rows.upper, y, c="#a58664", marker="|", s=85, label="Simultaneous upper bound"
    )
    ax[1].set_title("Change in whole-book ES95", fontsize=11)
    ax[1].set_xlabel("bp, higher = higher tail loss")
    ax[1].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=8, frameon=False
    )
    fig.suptitle(
        "One-session stock-ticket deferrals at a zero additional ES budget", fontsize=13
    )
    fig.savefig(
        HERE / "us_tail_fee_results.png",
        dpi=180,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def make():
    groups = []
    extensions = []
    all_s = []
    all_bounds = []
    mark = []
    for year in YEARS:
        s = pd.read_csv(path(year, "summary"))
        primary = "strict" if year == 2019 else "verified"
        sub = s[s.method.eq("ticket_es") & s.reference.eq("daily")]
        b = pd.read_csv(path(year, "bounds"))
        b = (
            b[b.reference.eq("daily")]
            .groupby(["scope", "names"])
            .agg(lower=("net_joint_lo", "min"), upper=("es_joint_hi", "max"))
            .reset_index()
        )
        sub = sub.merge(b, on=["scope", "names"], validate="one_to_one")
        groups.extend(sub.to_dict("records"))
        all_s.append(sub[sub.scope.eq(primary)])
        all_bounds.append(s[s.scope.eq(primary) & s.reference.eq("daily")])
        e = pd.read_csv(file(year, "summary"))
        extensions.extend(
            e[e.scope.eq(primary) & e.reference.eq("ticket_es")].to_dict("records")
        )
        m = pd.read_csv(path(year, "mark_bounds"))
        mark.extend(
            m[
                m.scope.eq(primary) & m.reference.eq("daily") & m.method.eq("ticket_es")
            ].to_dict("records")
        )
    groups = pd.DataFrame(groups)
    extensions = pd.DataFrame(extensions)
    primary = pd.concat(all_s)
    chart(primary)

    def label(r):
        return str(r.year) + (
            " 原始" if r.scope == "strict" else " 含核实修复" if r.year == 2019 else ""
        )

    def numbers(r, keys):
        return [number(getattr(r, k)) for k in keys]

    first = table(
        [
            "样本",
            "股数",
            "可估／计划",
            "节费",
            "持仓偏离盈亏",
            "净差",
            "绝对 ES 差",
            "净差同时下界",
            "ES 差同时上界",
        ],
        [
            [
                label(r),
                r.names,
                f"{r.windows}/{r.planned}",
                *numbers(
                    r,
                    (
                        "cost_saved_bp",
                        "holding_gain_bp",
                        "mean_net_bp",
                        "es_diff_bp",
                        "lower",
                        "upper",
                    ),
                ),
            ]
            for r in groups.itertuples()
        ],
    )
    ef = table(
        [
            "样本",
            "股数",
            "做联合优化的次数",
            "连续松弛买 ETF 次数",
            "实选 ETF 次数",
            "股票账之外的净差",
            "ES 差",
            "最大松弛差 bp",
        ],
        [
            [
                label(r),
                r.names,
                r.decisions,
                r.relaxed_fund_entries,
                r.fund_chosen,
                *numbers(r, ("net_gain_bp", "es_diff_bp", "max_upper_gap_bp")),
            ]
            for r in extensions.itertuples()
        ],
    )
    budgets = pd.concat(all_bounds)
    sensitivity = table(
        ["样本", "股数", "额外预算 0 bp", "＋5 bp", "＋10 bp", "＋25 bp"],
        [
            [
                label(g.iloc[0]),
                n,
                *[
                    number(r.mean_net_bp) + " / " + number(r.es_diff_bp)
                    for r in g.sort_values("allowance_bp").itertuples()
                ],
            ]
            for (_, n), g in budgets.groupby(["year", "names"])
        ],
    )
    quoted = table(
        ["样本", "股数", "共同中价 ES 差", "共同报价区间内最小／最大 ES 差"],
        [
            [
                label(r),
                r.names,
                number(r.mid_es_diff_bp),
                f"[{number(r.lowest_es_diff_bp)}, {number(r.highest_es_diff_bp)}]",
            ]
            for r in pd.DataFrame(mark).itertuples()
        ],
    )
    band = []
    for y in YEARS:
        s = pd.read_csv(path(y, "summary"))
        scope = "strict" if y == 2019 else "verified"
        b = s[s.scope.eq(scope) & s.reference.eq("band02") & s.method.eq("ticket_es")]
        for r in b.itertuples():
            band.append(
                [
                    label(r),
                    r.names,
                    number(r.mean_net_bp),
                    number(r.cost_saved_bp),
                    number(r.es_diff_bp),
                ]
            )
    peer = table(["样本", "股数", "比 0.02 带的净差", "节费差", "整账 ES 差"], band)
    local_rows = []
    for year in YEARS:
        local = pd.read_csv(path(year, "calibration"))
        selected_scope = "strict" if year == 2019 else "verified"
        for r in local[local.scope.eq(selected_scope)].itertuples():
            local_rows.append(
                [
                    label(r),
                    r.names,
                    r.adopted_sessions,
                    number(r.predicted_direct_bp),
                    number(r.actual_direct_bp),
                    number(r.actual_holding_bp),
                    number(r.predicted_net_bp),
                    number(r.actual_net_bp),
                    f"{r.actual_rejoins}/{r.adopted_sessions}",
                ]
            )
    local_table = table(
        [
            "样本",
            "股数",
            "延期决策",
            "预测直接节费",
            "实际直接节费",
            "实际持仓差",
            "预测净差",
            "实际净差",
            "实际回到同库存",
        ],
        local_rows,
    )
    sources = "\n".join(
        f"- {y} 年 [逐窗账](delta_bands/us_tail_fee_{y}_windows.csv.gz) · [逐日决策](delta_bands/us_tail_fee_{y}_decisions.csv.gz) · [日历与缺口](delta_bands/us_tail_fee_{y}_coverage.csv) · [联合界](delta_bands/us_tail_fee_{y}_bounds.csv) · [冲击和最低费敏感性](delta_bands/us_tail_fee_{y}_sensitivity.csv) · [逐窗删一](delta_bands/us_tail_fee_{y}_leave_one.csv) · [联合 ETF](delta_bands/us_ticket_etf_{y}_summary.csv)。"
        for y in YEARS
    )
    statuses = "。".join(
        f"{r.names} 股净差 {number(r.mean_net_bp)} bp、ES 差 {number(r.es_diff_bp)} bp"
        for r in primary[primary.year.eq(2019)].itertuples()
    )
    joint = (primary.lower > 1e-7) & (primary.upper <= 1e-7)
    assert not joint.any(), "Reassess conclusions in light of a joint pass"
    selected = int(extensions.fund_chosen.sum())
    text = f"""# 按每笔成本和整账 ES 决定哪些对冲交易可以推迟

**继续采用尾盘逐股每日 delta 对冲。** 逐笔延期在 2019 年原始来源样本得到{statuses}。2021 年 100 股账平均净增 0.431 bp，2025 年同规模账净减 0.280 bp。本轮各主样本均未同时证实费后增益为正及十日卖方 ES95 满足零额外预算。2019 年的本时钟策略在来源独立签核后首次计分。该年早于 2021 年研发样本，2025 年已有基准及窄带结果，均需保留这些验证顺序。[逐票登记](us_tail_fee_protocol.md) · [2019 年来源及公司行动](us_tail_fee_source_2019_results.md)

## 交易选择和会计

每个已建仓卖出 call 组合约 500 万美元初始股票名义，受同一合约前日 OI 的 10% 限制。15:45 以真实股票报价更新前一收盘供应商 delta/gamma。固定上市合约按实际收盘买卖中价估值，个股与 ETF 模拟按收盘双边成交。若两本账股票与基金库存相同，可把预计触发最低佣金的一批整股订单推迟一晚。按每股 0.005 美元、每笔至少 0.35 美元计算，一笔 1–70 股的订单先进入筛选。还要有可用的前收盘 gamma，且在全部情景中下一日均可回到每日账能达到的库存。延期后独立跟回每日库存。初始现金、历次损益、拒单及融资差一直随账户累计。[策略](us_tail_fee.py) · [账户及成交](us_joint_run.py)

少买 q 股一晚，每种情景少赚 q(P₂−P₁)，同时改变今日和次日两笔费用。有些订单次日会反向，合并后可以省掉两次收费，也有些需要在次日集中成交。120 个建账前同步历史收益按资产校准为零漂移，在相同情景内重估期权负债与次日目标，组合层面优化预计两日终端净财富。绝对 ES 按每种选择重新取最差 5%，融资按组合现金负部计算。整股候选逐一重算费用和 ES。线性松弛给出模型内最优值上界。两日预测将已赚取应收计入财富，用区间融资近似。真实账按实际日期处理派息和负余额。市场冲击系数 0.2 和 1 bp 额外滑点为假设，实际券商成交与费表仍待核对。[两日公式](us_tail_fee_protocol.md) · [场景 ES 的线性形式](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf)

## 每日基准与十日风险

以下金额按各期自己的期初名义换算为 bp。1 bp 等于名义的万分之一，在 500 万美元整时为 500 美元。正净差表示候选盈利较高，正 ES 差表示卖方尾部损失较大。表中的两端分别取预定 3 窗及 6 窗日历区块的保守一端，两个规模与每日和 0.02 两个参照共同控制。两种规模常使用同一批市场日期。2019 含核实修复行属于补充分析。

{first}

![成本、持仓与净差以及整账ES同时上界](us_tail_fee_results.png)

2025 年 50、100 股账分别仅有 11、7 个可估起点，样本 ES95 等于各账最差的一期。2021 年 100 股只可估 24 期，GE 非标准公司行动另存。24 期中仅 12 期有全组合 120 天完整风险史，其余依登记跟随每日。2021 年 50 股对应为 17/25 期。缺口与恢复依据名册、盘口及公司行动核验规则判定。十日 ES 主要由极少数日期决定，样本 ES 差为零也可能是两账在极端日持仓完全相同。每天预测满足预算同样不能确保真实十日终值的 ES 满足预算。

{peer}

额外预算下的每格给出“实际平均净差 / 实际十日 ES 差”，均相对逐股每日。预算作用于预测时的选单，实测额度另外验收。各项敏感性不用于选择新预算。

{sensitivity}

## 一次延期的预报能否解释实际结果

仅取确有至少一笔延期的时点。将候选账报单前的现金、库存、应收款和已排定的付款完整复制。第一本执行入选订单并在下一日追到每日可达库存。第二本在这两天都执行每日订单。两本均按实际历史收盘模拟成交、计费和融资。因此下面每格是每次延期决策的两日局部差值，单位仍为期初名义 bp，与上表按十日窗口求均值的分母不同。直接费用包括价差、佣金、滑点和冲击，最终净差再含持仓与融资。[两日反事实账](us_risk/us_ticket_calibration.py)

{local_table}

## ETF 是否让更多有价值的股票交易可以延期

对一组已经能满足风险预算的股票订单，在模型的零漂移下额外买入再卖出 ETF，预期价格收益为零，还须支付往返费和占用现金。ETF 若能提高最优预期利润，需要让另一批省费更多的股票订单满足风险预算。已有现金损失导致原方案不可行时，ETF 也可能单独恢复可行性。扩展算法将可延期整票与 SPY、QQQ 的非负数量一起求解，复核实际整股的完整往返费用和 ES。下表相对在同一时钟只操作股票的延期账。各主组别合计实选 ETF {selected} 次。合成小账用 40 个整数股票／ETF 选项逐一核对，存在需要买两股 ETF 才能延期且净赚的构造例子。资产和现金约束、仅持一晚和历史组合都会影响 ETF 是否有价值。[联合登记](us_ticket_etf_protocol.md) · [联合求解](us_ticket_etf.py) · [整股穷举核对](us_risk/us_ticket_etf_checks.py)

{ef}

2025 年 100 股组，使用期初历史协方差及 SPY、QQQ 对实际延期库存差作投影，有完整历史的七期里，十日平均持仓差 −0.854 bp 可分为共同因子 −0.873 和剩余 +0.019 bp。50 股的 11 期则是共同因子 +0.003、剩余 −1.025 bp。两项归因用真实下一日涨跌核算，只用于解释。能被 ETF 解释的方差、能按本账户约束对冲的风险、对冲后的预期净收益是三个不同量。[实际库存与分红后归因](us_bands/us_band_attribution.py) · [最低手续费的贡献上限](ticket_floor_results.md)

## 固定委托下的期权估值

同一窗两账持有相同的上市期权，改变共同期末估价不会改变两账净差，却可以改变哪些窗口被排入各账最差的 5%。收盘估值在实际买卖报价内变化，共享下一期开仓的同一合约和时点固定为中价。以下为能实现的 ES 差端点，按单一规模分别计算。数值描述手头固定窗口。[共同估值区间证明](common_mark_results.md) · [本次报价核算](us_risk/us_tail_fee_marks.py)

{quoted}

## 复现和适用条件

上述美国样本为高成交额、档内较大市值组合。盘中期权 delta 来自前收盘 Greeks 与真实股票报价的估算。没有该时点的实际期权 Greeks。假设窗内无提前指派，卖方负债持有至共同估值日。成交模拟采用报价与历史容量限制，并未取得实际队列或客户成交回单。美国证据不能直接移植到行业集中组合、小盘低流动性组合或 A 股。深市已有 319 个十日组合可独立核对最低费对策略损益的贡献。国内单股期权仍采用模型负债。[美国盘中数据范围](us_intraday_option_source.md) · [国内最低费测量](ticket_floor_results.md)

在本研究目录以 Python 运行。把年份换成 2019、2021 或 2025 可分年复现。

```sh
python us_tail_fee_checks.py
python us_ticket_etf_checks.py
python us_tail_fee_study.py 2019 --summary-only
python us_tail_fee_marks.py 2019 --summary-only
python us_ticket_etf.py 2019 --summary-only
python ticket_floor.py US 2019
python us_ticket_report.py
```

删除前三个含年份命令的 `--summary-only` 会从授权源重新回放。2019 年首先核完来源签名。加 `--licensed` 运行逐票核查可进一步验证真实日期的截止时点和费率门槛。各窗成本分解为比例／最低佣金、价差、滑点、冲击和融资，另有成交与拒单、现金占用、ETF 及股票持仓损益、压力损失。每窗均核对净差等于节费加持仓偏离盈亏。

{sources}
"""
    (HERE / "us_tail_fee_results.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    make()
