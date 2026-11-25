"""Chinese execution instructions derived from the exact registered settings."""

from book_cash import MENU
import rules as r

CAL = [
    "每日",
    "每周最后一个交易日",
    "自然周五",
    "周三和每周最后一个交易日",
    "双周 A 的最后一个交易日",
    "双周 B 的最后一个交易日",
    "每周末及高 Gamma 的周三",
    "每周末及市场承压的周三",
    "双周 A 周末或高 Gamma 的周末",
    "自然周一",
    "自然周二",
    "自然周三",
    "自然周四",
    "周二及每周末",
    "周四及每周末",
    "每周末及 EPU 高位日",
    "存续期不例行检查",
]
PRIORITY = {
    "low": "与本账其余股票绝对相关性最低的",
    "high": "与本账其余股票绝对相关性最高的",
    "spread": "按代码从小到大等距选出的",
}
SHORT_PRIORITY = {"high": "高相关", "low": "低相关", "spread": "代码等距"}
BOOKS = MENU + ["friday_retry_delta", "friday_retry_edge"]
ORD = {k: i + 1 for i, k in enumerate(sorted(BOOKS))}


def rid(k):
    return f"R{ORD[k]:03d}"


def band(h):
    return f"{h:g}"


def dest(f):
    if f < 0:
        return "仅调至最近带边"
    if f == 1:
        return "调回目标 Delta"
    return f"补齐有符号缺口的 {f:.0%}"


def setting(k):
    if k == "daily":
        return "每日全额 Delta", "每只股票每天按当日目标 Delta 下单，按收盘成交。"
    if k == "no_stock":
        return "全期不持有股票", "每只股票目标始终为零，保留卖出期权现金流。"
    if k == "open_close":
        return "仅开仓与清仓", "起息买到 Delta，存续期持股，到期清仓。"
    if k in r.SPECS:
        kind, cal, b, s, f, n, ph, aux = r.SPECS[k]
        clock = CAL[cal]
        if kind in (r.REG, r.MARKET, r.WW):
            if kind == r.WW:
                return (
                    f"{clock} WW ×{b:.3g}",
                    f"{clock}逐股计算 WW 半宽 h，实际半宽为 {b:.8g} × h。现有持仓越出带时只调至最近的带边。",
                )
            if kind == r.MARKET:
                clock = f"自起息起每 {n} 个市场交易日"
            triggers = f"买入缺口超过 {band(b)} 或卖出缺口绝对值超过 {band(s)}"
            extra = ""
            if abs(aux) == 1:
                extra = ("卖出" if aux == 1 else "买入") + "方向每天有缺口即调回目标，门槛为零。"
            if 10 <= aux <= 30:
                extra = f"任一交易日绝对缺口超过 {aux / 100:g} 也调回目标。"
            if aux in (101, 102):
                extra = (
                    "买入" if aux == 101 else "卖出"
                ) + "方向任一交易日的缺口绝对值超过 0.10 也调回目标。"
            return f"{clock} 买 {b:g}／卖 {s:g}", f"{clock}逐股检查。{triggers}时，{dest(f)}。{extra}"
        if kind == r.PERIOD or kind == r.GRID:
            checks = (
                f"每只股票每 {n} 个自身有收盘报价日轮到一次，起息确定错峰相位；轮到就调回 Delta，受阻下次重试。"
                if n
                else ""
            )
            more = f"{clock}另查绝对缺口，超过 {b:g} 即调回 Delta。" if kind == r.GRID and b < 9 else ""
            if kind == r.GRID and b >= 9:
                more = f"{clock}另设宽度 9 的条带，在本模型内不会触发。"
            if aux:
                more += ("卖" if aux == 1 else "买") + "方向每天有缺口就调回目标。"
            return (f"逐股 {n} 日错峰" if n else clock) + (
                f"＋{b:g} 带" if kind == r.GRID and b < 9 else ""
            ), checks + more
        if kind == r.CUM:
            return (
                "累计 Gamma 触发",
                "每天累加上次有效信号的 Gamma × 本次归一化 14:30 价与上次之差的绝对值。累计达到 0.075 即调回 Delta，实际成交后清零。",
            )
        if kind == r.LAG:
            anchor = (
                f"前 {n} 个有效信号（不足时用起息记录）"
                if n
                else f"最近一次在{clock}绝对缺口超过 0.05 并成交时的记录"
            )
            source = "市场对数收益乘个股 beta" if aux else "零"
            return (
                "延迟更新个股价格成分",
                f"每天以{anchor}为锚。用锚点个股价格加上{source}的对数变动重算当日 Delta，期限和波动率照常更新。"
                + ("" if n else "重设锚点日调至完整 Delta。"),
            )
        if kind == r.REGIME:
            d = {
                2: ("小缺口调半", "每天检查，绝对缺口 ≤0.02 时补一半，更大则调回目标。"),
                9: ("市场状态切换", "市场承压日每日调回 Delta；其余日子仅在周末检查 WW，越带调到边。"),
                10: (
                    "降息后切换",
                    "一年期 LPR 降息后的宽松窗口仅周末查 WW，越带调到边；其余日子每天查，绝对缺口 ≤0.02 调半，否则调回目标。",
                ),
                18: (
                    "市场双带",
                    "每周末检查。市场承压时按 WW 越带调到边，平时绝对缺口超过 0.05 调回 Delta。",
                ),
                19: (
                    "LPR 双带",
                    "每周末检查。一年期 LPR 降息后的宽松窗口按 WW 越带调到边，平时绝对缺口超过 0.05 调回 Delta。",
                ),
                20: (
                    "Gamma 双带",
                    "每周末检查。该股高 Gamma 时按 WW 越带调到边，其余时候绝对缺口超过 0.05 调回 Delta。",
                ),
            }
            return d[aux]
    if k.startswith("ETF"):
        code = k[3:9]
        stock, tag = k[10:].rsplit("_", 1)
        _, _, step, h = next(x for x in r.OVER if x[0] == stock and x[1] == tag)
        clk = (
            ("每个交易日" if step == 1 else f"从起息起每 {step} 个市场日")
            if step
            else "周末持有 ETF，其他交易日将 ETF 目标归零"
        )
        chk = f"ETF 目标金额与现有敞口之差超过全本名义的 {h:.0%} 时调仓" if h else "有缺口即调仓"
        return (
            f"{code} · {setting(stock)[0]} · "
            + ("周末" if not step else (f"{step}日" if step > 1 else "每日"))
            + (f"门槛{h:.0%}" if h else ""),
            f"股票执行 {rid(stock)}（{setting(stock)[0]}）。{clk}，{chk}。按逐股计划差乘 ETF beta 加总为目标，多空均可。14:30 按百份取整，收盘成交，到期平仓。",
        )
    if k in r.ALLOCATIONS:
        pair, p, pr = r.ALLOCATIONS[k]
        fast, slow = r.PAIRS[pair]
        return (
            f"{SHORT_PRIORITY[pr]} {p}% · "
            + {"wed_week": "加查周三", "band_week": "改每日 0.02", "week_bi": "改每周 0.05"}[pair],
            f"起息选{PRIORITY[pr]} {p}% 股票用 {rid(fast)}（{setting(fast)[0]}），其余用 {rid(slow)}（{setting(slow)[0]}）。全期固定分组。",
        )
    if k.startswith("replace_"):
        _, p, pr = k.split("_")
        return (
            f"{SHORT_PRIORITY[pr]} {p}% 非对称周末带",
            f"起息选{PRIORITY[pr]} {p}% 股票。其周末买入缺口 >0.03 或卖出缺口绝对值 >0.08 即调回 Delta。其余股票按该组合参照规则执行，见参照表。",
        )
    if k in r.legacy.MIX:
        p, slow = r.legacy.MIX[k]
        return (
            f"{p}% 每日，其余 " + setting(slow)[0],
            f"按代码等距选 {p}% 的股票每天调回 Delta，其余用 {rid(slow)}（{setting(slow)[0]}），整个存续期固定。",
        )
    if k in r.legacy.previous.SETTINGS:
        b, n, guard = r.legacy.previous.SETTINGS[k]
        width = "WW 半宽截在 0.01 至 0.04" if b == "ww" else f"{int(b) / 1000:g}"
        gate = {
            "none": "",
            "corr": "绝对相关性排前半的股票",
            "gamma": "当日高 Gamma 的股票",
            "either": "绝对相关性排前半或当日高 Gamma 的股票",
        }[guard]
        return (
            f"{n} 日轮换 · {width} · "
            + {"none": "无保护", "corr": "高相关优先", "gamma": "高 Gamma 优先", "either": "双保护"}[guard],
            f"每日逐股查，普通半宽为{width}。按代码排名模 {n} 分组，轮到时取普通半宽，其余日取两倍。"
            + (gate + "每天优先改用一半普通宽度。" if gate else "")
            + "绝对缺口超过所用宽度就调回 Delta。",
        )
    if k.startswith("split_A"):
        j = ["split_A33", "split_A50", "split_A67"].index(k)
        a = ["三分之一", "一半", "三分之二"][j]
        return (
            "双袖分账 · " + a,
            f"每份合约的{a}名义逐日按 0.02 带管理；余下部分在高相关半组用 0.0125、低相关半组用 0.025。各袖越带均回目标，先各自取整，再净额成交并计费。",
        )
    if k.startswith("even_"):
        return (
            "按代码交错分配条带",
            f"按代码从小到大从 1 编号。{'奇' if k == 'even_A' else '偶'}数位用每日 0.02 带，余股按绝对相关前半用 0.0125、后半用 0.025。越带调回目标。",
        )
    if k in ("five", "seven", "half5", "beta5"):
        n = 7 if k == "seven" else 5
        scope = {
            "five": "全部股票",
            "seven": "全部股票",
            "half5": "抽样顺序前半股票",
            "beta5": "起息前 60 日对该本等权收益的绝对 beta 较低半组",
        }[k]
        return (
            f"{scope} {n} 日轮换",
            f"{scope}各自随机固定相位，每 {n} 个自身报价日调回 Delta，受阻则重试；另在每周末绝对缺口 >0.05 调回目标。"
            + ("其余股票每天调回目标。" if k in ("half5", "beta5") else ""),
        )
    if k in ("rotate3", "corr_rotate", "gamma_rotate"):
        more = {
            "rotate3": "",
            "corr_rotate": "绝对相关前半股票改为每天调回目标。",
            "gamma_rotate": "高 Gamma 的股票也在当天调回目标。",
        }[k]
        return (
            "三组轮换",
            "按建账抽样顺序对 3 取余分组。轮到的组每三日调回 Delta；任一股绝对缺口 >0.05 也调回目标。" + more,
        )
    if k in ("branch_final", "branch_g025", "E20"):
        base = (
            "不设周期轮换。"
            if k == "branch_g025"
            else (
                "按起息日波动率低于 2.23%、低于 2.89%、其余分别按 10、20、40 个报价日错峰。"
                if k == "branch_final"
                else "所有股票按 20 个报价日错峰。"
            )
            + "周期轮到或周末绝对缺口超过 0.075 回到 Delta。"
        )
        return (
            "周末组合风险排序",
            base
            + f"周末组合剩余风险超过基础阈值的{'四分之一' if k == 'branch_g025' else '一半'}时，按边际协方差从大到小分批选股调回 Delta，直到回到阈值或没有正贡献。",
        )
    if k.startswith("friday_retry_"):
        target = "补到当日 Delta" if k.endswith("delta") else "只补至当日 WW 下界，已回带内撤销补单"
        return (
            "周五涨停后补买",
            f"基于周末两倍分支 WW（{rid('branch_WW_week_x2')}）。自然周五普通买单遭涨停阻挡，下一个有信号的交易日重算目标；{target}。若仍封涨停且仍需买，继续等。",
        )
    defs = {
        "mid_band": (
            "相关性分档条带",
            "按起息绝对相关性前半／后半，逐日用 0.01625／0.0225 对称半宽，越带调回 Delta。",
        ),
        "bi_rotate": (
            "两组隔周交替",
            "股票按代码奇偶交错分组，一组双周 A 周末查，另一组双周 B 周末查。绝对缺口 >0.05 即调回 Delta。",
        ),
        "corr_band": (
            "相关性双带",
            "每周末检查。起息绝对相关前半用 WW，越带仅到带边；后半用 0.05 带，越带调回 Delta。",
        ),
        "stack_band": (
            "相关、Gamma、LPR 双带",
            "每周末检查。宽松窗口两组均用 WW；市场承压时，高相关半组及当日高 Gamma 的低相关股也用 WW。WW 越带到边，其余绝对缺口 >0.05 回目标。",
        ),
        "stacked": (
            "市场与三组轮换",
            "承压日一律回 Delta。平时高相关且高 Gamma 股每日回目标，其余高相关股每三日轮换或缺口 >0.02 回目标。低相关股在宽松且低 Gamma 时只周末查 WW 到边，否则三日轮换或超带回目标（高 Gamma 0.02，其余 0.05）。",
        ),
        "risk_rank": (
            "每日选风险最高四分之一",
            "按绝对 Delta 缺口 × 归一化价格 × 日波动率排序，高相关半组分数乘 1.5。每日选最高四分之一（向上取整），其余绝对缺口 >0.05 也调回 Delta。",
        ),
        "drawdown_ww": (
            "回撤切换",
            "普通日按周末 WW 越带到边。若上次收盘盯市回撤超过名义 2%，之后改每日调回 Delta；回撤收窄至 1% 以下恢复。",
        ),
    }
    if k in ("net_edge", "sector_edge", "liquid_edge"):
        bucket = "按行业" if k == "sector_edge" else "按全本"
        order = (
            "按估算交易成本除以可削减风险由低到高逐股补仓"
            if k == "liquid_edge"
            else "对同向剩余敞口按同一比例补仓"
        )
        return (
            bucket + "管净敞口",
            f"周末先按 WW 越带到边，平日从原持仓开始。每日{bucket}加总 beta 加权人民币敞口；绝对净额超过该组名义 1.5%，{order}，压回 0.75%。",
        )
    return defs[k]
