"""Describe the active settings using their registered trading parameters."""
import csv
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
sys.path.insert(0, str(STUDIES / "20261124_cn_963_intraday"))
import rules as r
from book_cash import INCUMBENT
from rulebook import CAL

WEEK = CAL[r.END]
DAY = CAL[r.ALL]
DELTA = "回目标 Delta"
EDGE = "调至最近带边"
QUOTE = "个股有效报价日"
MARKET = "市场交易日"
STOCK_PHASE = "起息月逐股固定相位"
BOOK_PHASE = "起息月按组合和账内位置随机定相位"
RETRY = "周期委托受阻，下次有效信号重算"


@dataclass(frozen=True)
class Parameters:
    family: str
    template: str
    clock: str
    action: str = DELTA
    scope: str = "全部股票"
    share: str = ""
    other: str = ""
    period: str = ""
    unit: str = ""
    phase: str = ""
    trigger: str = "有缺口"
    buy: str = ""
    sell: str = ""
    ww: str = ""
    extra_clock: str = ""
    extra_action: str = ""
    guard: str = ""
    retry: str = ""


HEADERS = dict(family="大类", template="结构", clock="主检查时钟", action="主动作", scope="适用股票或范围",
               share="入选占比", other="其余股票", period="周期", unit="周期单位", phase="错峰安排",
               trigger="缺口或带型", buy="买入半宽", sell="卖出半宽", ww="WW倍数", extra_clock="额外检查时点",
               extra_action="额外检查动作", guard="条件与阈值", retry="受阻后处理覆盖")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, rows):
    with (HERE / name).open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def number(value):
    return format(value, ".15g")


def band(buy, sell):
    return dict(trigger="固定带", buy=number(buy), sell=number(sell))


def ww(mult=1):
    return dict(trigger="WW 动态带", ww=number(mult))


def fill(frac):
    return EDGE if frac < 0 else DELTA if frac == 1 else f"补缺口 {frac:.0%}"


def periodic(n, mode, threshold=None, width_action=DELTA, extra_clock=WEEK, phase=STOCK_PHASE, guard=""):
    due = mode == "轮到回调"
    return Parameters("定期轮换与错峰", "轮到回 Delta" if due else "轮到才查带", "本股轮到",
                      DELTA if due else width_action, period=str(n), unit=QUOTE, phase=phase,
                      extra_clock=extra_clock if due and threshold else "",
                      extra_action=width_action if due and threshold else "", guard=guard,
                      retry=RETRY, **(threshold or {}))


def single(key, spec):
    kind, cal, b, s, frac, n, _, aux = spec
    clock = CAL[cal]
    directional = {1: "卖方向每日有缺口即回 Delta", -1: "买方向每日有缺口即回 Delta"}
    if key in {"daily", "no_stock", "open_close"}:
        clock, action = {"daily": (DAY, DELTA), "no_stock": ("全存续期", "股票目标为零"),
                         "open_close": ("起息和到期", "起息回 Delta，到期清仓")}[key]
        return Parameters("基准与静态对照", "基准或静态持仓", clock, action, trigger="按所列时点")
    if kind in {r.REG, r.MARKET}:
        guard = directional.get(aux, "")
        if 10 <= aux <= 30:
            guard = f"任一交易日绝对缺口>{aux/100:g}回 Delta"
        elif aux in (101,102):
            guard = ("买" if aux == 101 else "卖") + "方向任一交易日缺口绝对值>0.10回 Delta"
        return Parameters("日历与市场日查带", "市场日等间隔查带" if kind==r.MARKET else "日历查带",
                          "市场日轮到" if kind==r.MARKET else clock, fill(frac),
                          period=str(n) if n else "", unit=MARKET if n else "", guard=guard, **band(b,s))
    if kind == r.WW:
        return Parameters("WW 动态带", "日历查 WW", clock, EDGE, **ww(b))
    if kind in {r.GRID, r.PERIOD}:
        if n == 0:
            return Parameters("日历与市场日查带", "日历查带", clock, **band(b,b))
        threshold = band(b,b) if kind == r.GRID and b < 9 else None
        return periodic(n, "轮到回调", threshold, extra_clock=clock, guard=directional.get(aux,""))
    if kind == r.CUM:
        return Parameters("目标或阈值随状态改变", "累计 Gamma", DAY, trigger="累计 Gamma×价格变动绝对值",
                          guard="累计达到0.075；成交后清零")
    if kind == r.LAG:
        anchor = f"前{n}个有效信号" if n else f"最近一次{clock}缺口>0.05且成交"
        update = "按市场对数收益×个股 beta 更新锚价" if aux else "沿用锚点个股价"
        return Parameters("目标或阈值随状态改变", "延迟更新 Delta", DAY, "调至锚价重算的 Delta",
                          trigger="重算目标", guard=f"{anchor}；{update}")
    if kind == r.REGIME:
        if key == "partial":
            return Parameters("日历与市场日查带","小缺口部分回调",DAY,
                              "绝对缺口≤0.02补一半，否则回 Delta",trigger="绝对缺口按0.02分段")
        if key in {"market_band","policy_band","gamma_band"}:
            signal = {"market_band":"市场承压","policy_band":"LPR 宽松窗口","gamma_band":"个股高 Gamma"}[key]
            return Parameters("目标或阈值随状态改变","条件切换固定带和 WW",WEEK,
                              "常态回 Delta，触发条件时到带边",guard=f"{signal}时改用1倍WW",**band(.05,.05))
        if key in {"market_switch","policy_switch"}:
            signal = {"market_switch":"市场承压日改每日回 Delta，否则仅周末查 WW",
                      "policy_switch":"宽松窗口仅周末查 WW，其余日绝对缺口≤0.02补一半，否则回 Delta"}[key]
            return Parameters("目标或阈值随状态改变","条件切换调仓日及目标",WEEK,EDGE,guard=signal,**ww())
    raise ValueError((key, spec))


def normal(row, ids):
    key, stage = row["rule"], row["stage"]
    if stage == "21":
        m = re.fullmatch(r"([AB])(\d+)([FUW])_100_none_0_none",key)
        mode, n, width = m.groups()
        threshold = {"F":band(.05,.05),"U":band(.04,.10),"W":ww()}[width]
        return periodic(n,"轮到回调" if mode=="A" else "轮到查带",threshold, EDGE if width=="W" else DELTA)
    if stage == "22":
        m = re.fullmatch(r"all-(\d+)-(base|down|both)-none",key)
        n, trend = m.groups()
        guard = {"base":"","down":"续跌需卖时加查WW","both":"续跌需卖或续涨需买时加查WW"}[trend]
        if guard:
            guard += "；14:30对前收盘对数涨跌幅绝对值达到起息前1倍日波动，且前两次有效收盘同向"
        return periodic(n,"轮到回调",ww(),EDGE,guard=guard)
    if key in r.SPECS:
        return single(key,r.SPECS[key])
    if key in r.ALLOCATIONS or key.startswith("replace_"):
        if key in r.ALLOCATIONS:
            pair, share, side = r.ALLOCATIONS[key]
            chosen, other = r.PAIRS[pair]
            default = ids[other]
        else:
            _, share, side = key.split("_")
            chosen, default = "buy03sell08", "按组合参照表"
        assert side in ("high","low")
        return replace(single(chosen,r.SPECS[chosen]),family="选股或拆分仓位",template="按跨股相关性分配两套规则",
                       scope="与其余持仓绝对相关性"+("最高" if side=="high" else "最低"),
                       share=f"{share}%",other=default)
    if key in r.legacy.previous.SETTINGS:
        width,n,guard = r.legacy.previous.SETTINGS[key]
        assert n == 1
        thresholds = dict(trigger="WW 半宽截在0.01至0.04",ww="1") if width=="ww" else band(int(width)/1000,int(width)/1000)
        if guard == "none" and width!="ww":
            return Parameters("日历与市场日查带","日历查带",DAY,**thresholds)
        signal = {"none":"","corr":"绝对相关性前半","gamma":"当日高 Gamma","either":"绝对相关性前半或当日高 Gamma"}[guard]
        return Parameters("目标或阈值随状态改变","保护条件收窄条带",DAY,
                          guard=signal+"时半宽减半" if signal else "",**thresholds)
    if key in {"five","seven","beta5"}:
        v = periodic(7 if key=="seven" else 5,"轮到回调",band(.05,.05),phase=BOOK_PHASE)
        return replace(v, scope="起息时本账绝对 beta 较低",share="50%",other=ids["daily"]) if key=="beta5" else v
    if key in {"rotate3","corr_rotate","gamma_rotate"}:
        guard={"rotate3":"","corr_rotate":"绝对相关前半组每日回 Delta","gamma_rotate":"当日高 Gamma 也回 Delta"}[key]
        return Parameters("定期轮换与错峰","三组轮流回调","本组轮到",period="3",unit=MARKET,
                          phase="建账抽样位置循环排三组",extra_clock=DAY,extra_action=DELTA,guard=guard,**band(.05,.05))
    if key in {"mid_band","corr_band","stack_band","stacked"}:
        details = {
            "mid_band":(DAY, DELTA,"高相关组0.01625，其余0.0225",""),
            "corr_band":(WEEK,"高相关组到带边，其余回 Delta","高相关组1倍WW，其余0.05",""),
            "stack_band":(WEEK,"按所用带到带边或回 Delta","固定0.05或1倍WW","LPR宽松一律WW；承压时高相关或高Gamma也用WW"),
            "stacked":(DAY,"按状态回 Delta 或WW到带边","高相关0.02；其余0.02或0.05，部分状态用WW",
                       "承压全调；常态三组轮换叠加Gamma、相关性及LPR条件"),
        }
        clock,action,trigger,guard=details[key]
        return Parameters("选股或拆分仓位","按相关性分档或叠加状态",clock,action,scope="绝对相关性前半及后半",
                          trigger=trigger,guard=guard,phase="抽样位置循环排三组" if key=="stacked" else "")
    if key.startswith("split_A"):
        weight={"split_A33":"1/3","split_A50":"1/2","split_A67":"2/3"}[key]
        return Parameters("选股或拆分仓位","同一合约拆两个子仓",DAY,"各子仓分别回目标后净额成交",
                          trigger="子仓各自越带",guard=f"名义{weight}查0.02；余额按高相关/其余用0.0125/0.025")
    if key in {"net_edge","sector_edge","liquid_edge"}:
        action = "优先补单位降险成本低的股票" if key=="liquid_edge" else "同向缺口同比例回补"
        return Parameters("组合风险控制","净市场敞口限额",DAY,action,scope="按行业" if key=="sector_edge" else "整本",
                          trigger="beta加权净敞口",guard="绝对值超过名义1.5%时压至0.75%",
                          extra_clock=WEEK,extra_action="先查1倍WW，越带到边")
    if key=="drawdown_ww":
        return Parameters("组合风险控制","回撤触发",WEEK,EDGE,guard="上次收盘回撤超2%改每日回Delta，回撤降到1%以内恢复",**ww())
    if key=="risk_rank":
        return Parameters("组合风险控制","每日风险排序",DAY,scope="风险分数最高的四分之一",share="25%向上取整",
                          other="绝对缺口>0.05也回Delta",trigger="缺口绝对值×归一化价格×日波动率",
                          guard="绝对相关性前半的分数乘1.5")
    if key in {"branch_final","branch_g025","E20"}:
        p,limit={"branch_final":("10/20/40","1/2"),"branch_g025":("","1/4"),"E20":("20","1/2")}[key]
        return Parameters("组合风险控制","周末按边际协方差降险",WEEK, "按边际协方差依次回Delta",
                          period=p, unit=QUOTE if p else "", phase="按组合固定相位" if p else "",
                          trigger=f"组合剩余风险超过基础阈值的{limit}",
                          extra_clock="本股轮到或周末" if p else "",
                          extra_action="轮到无条件回Delta，周末绝对缺口>0.075回Delta" if p else "",
                          guard="按起息波动率2.23%、2.89%分三档周期" if key=="branch_final" else "",
                          retry=RETRY if p else "")
    if key.startswith("friday_retry_"):
        return Parameters("涨停补仓","周五受阻后补买",WEEK,EDGE,**ww(r.SPECS["branch_WW_week_x2"][2]),
                          retry="周五买单受阻，按新目标补到"+("Delta" if key.endswith("delta") else "WW下边；回带内撤单"))
    raise ValueError(key)

def verify_grids(active):
    names = {row["rule"] for row in active}
    def verify(actual, expected):
        assert actual == set(expected), (actual - set(expected), set(expected) - actual)

    verify({x["rule"] for x in active if x["stage"]=="21"},
           [f"{mode}{n}{h}_100_none_0_none" for mode,n,h in product("AB",(3,5,10,15),"FUW")])
    verify({x["rule"] for x in active if x["stage"]=="22"},
           [f"all-{n}-{trend}-none" for n,trend in product((3,7,15,20),("base","down","both"))])
    verify({s for s in names if re.fullmatch(r"m\d+_b\d+_(edge|target)",s)},
           [f"m{n}_b{h}_{a}" for n,h,a in product((5,10,20,40),(5,10,20),("edge","target"))])
    verify(names.intersection(r.ALLOCATIONS),
           [f"{pair}_{share}_{side}" for pair,share,side in product(r.PAIRS,(10,25,50,75),("high","low"))])
    verify({s for s in names if s.startswith("replace_")},
           [f"replace_{share}_{side}" for share,side in product((25,50,75),("high","low"))])


def main():
    active = read(STUDIES / "20261125_cn_filtered_library/active.csv")
    verify_grids(active)
    id_by_rule = {row["rule"]:row["sid"] for row in active}
    aliases = {row["sid"]:row["same_results_as"] for row in read(STUDIES / "20261124_cn_full_library/aliases.csv")}
    records = {}
    by_parameters = defaultdict(list)
    by_history = defaultdict(list)
    for row in active:
        sid = row["sid"]
        params = normal(row, id_by_rule)
        by_parameters[params].append(sid)
        by_history[aliases.get(sid,sid)].append(sid)
        records[sid] = {"原规则ID":sid, **{HEADERS[k]:v for k,v in asdict(params).items()},
                        "原规则名":row["rule"],"原操作说明":row["instruction"]}
    assert len(records)==len(active)==332
    assert len(by_history)==297
    assert {frozenset(ids) for ids in by_parameters.values()} == {frozenset(ids) for ids in by_history.values()}
    hist_key = {sid:min(ids) for ids in by_history.values() for sid in ids}
    for sid in records:
        records[sid]["同历史结果在池代表ID"] = hist_key[sid]
    combinations = []
    for params, ids in by_parameters.items():
        rep = min(ids)
        distinct = len({hist_key[i] for i in ids})
        for sid in ids:
            records[sid]["同参数在池代表ID"] = rep
        combinations.append({"参数代表ID":rep,"对应原ID数":len(ids),"对应原ID":" / ".join(ids),
                             "组内历史结果数":distinct, **{HEADERS[k]:v for k,v in asdict(params).items()}})
    combos = sorted(combinations,key=lambda row:(row["大类"],row["结构"],row["参数代表ID"]))
    groups = defaultdict(list)
    for entry in combos:
        groups[(entry["大类"],entry["结构"])].append(entry)
    structures = []
    for (family,template), items in groups.items():
        orig = [sid for item in items for sid in item["对应原ID"].split(" / ")]
        structures.append({"大类":family,"结构":template,"原ID数":len(orig),"已测参数组合数":len(items),
                           "组内历史结果数":len({hist_key[sid] for sid in orig}),
                           **{column:" | ".join(sorted({item[column] or "—" for item in items}))
                              for column in HEADERS.values() if column not in ("大类","结构")}})
    write("parameters.csv", list(records.values()))
    write("combinations.csv", combos)
    write("structures.csv", structures)
    names = {"r50":"随机50","r100":"随机100","small":"低成交额100","large":"高成交额100",
             "highvol":"高波动100","lowvol":"低波动100","C08":"信息技术50","C03":"工业50",
             "C02":"原材料50","C04":"可选消费50"}
    write("portfolio_defaults.csv", [{"组合":names[group], "其余股票参照ID":id_by_rule[rule],
                                    "参照规则":records[id_by_rule[rule]]["原操作说明"]}
                                    for group,rule in INCUMBENT.items()])
    print(f"{len(records)} labels; {len(combos)} normalized parameter tuples; {len(groups)} structures; "
          f"{len(by_history)} distinct historical results.")
    for row in structures:
        print(row["大类"], row["结构"], row["原ID数"], row["已测参数组合数"])


if __name__ == "__main__":
    main()
