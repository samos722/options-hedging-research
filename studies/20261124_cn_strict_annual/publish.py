"""Publish qualifying selections, every annual margin and one full comparison per portfolio."""
import importlib.util
from pathlib import Path

import pandas as pd
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("layout08", HERE.parent / "20261124_cn_annual_objective/publish.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
LABEL = prior.LABEL
RULE = dict(prior.RULE)
RULE["week00"] = "周末全部调回"
for token, band in (("005", "0.005"), ("01", "0.01"), ("02", "0.02"), ("03", "0.03")):
    for name, label in (("band", "每日固定带"), ("slow_sell", "只慢卖"), ("slow_buy", "只慢买")):
        RULE[name+token] = f"{label} {band}"
PDF = ROOT / "deliverables/08_cn_strict_annual.pdf"
NOTE = "每个完整起息年每类 6,000 本取最差 300 本。2025 年样本略少，1–11 月共 5,500 本取 275 本，参加同一年度验收。"


class Report(prior.layout.Report):
    def __init__(self):
        for alias, name in (("Han", "Deng.ttf"), ("HanBold","Dengb.ttf")):
            pdfmetrics.registerFont(TTFont(alias, str(Path("C:/Windows/Fonts") / name)))
        self.c = Canvas(str(PDF), pagesize=prior.layout.SIZE, invariant=1)
        self.c.setTitle("十类 A 股组合逐年尾部验收")
        self.page = 0


def build():
    d = pd.read_csv(HERE/"decisions.csv")
    a = pd.read_csv(HERE/"annual.csv")
    s = pd.read_csv(HERE/"summary.csv")
    chosen = d[d.status == "qualified"]
    absent = "、".join(LABEL[g] for g in d[d.status != "qualified"].group)
    p = Report()
    p.begin("哪些整手规则在每个起息年都胜过每日对冲",
            "2013–2025 年深市存续股票 · 卖出一年期平值模型看涨期权 · 每份名义 300 万元 · 普通订单 100 股整手")
    rows = [[LABEL[v.group],RULE[v.rule],"13/13",f"{v.gain_bp:.2f}",f"{v.saved_bp:.2f}",
             f"{v.saved_share_pct:.1f}%",f"{v.other_bp:.2f}",f"{v.worst_tail_bp:+.2f}"]
            for v in chosen.itertuples()]
    p.table(["组合","入选规则","年度通过","平均净增","其中节费","节费占比","其余损益","最弱年尾差"],
            rows,[115,133,65,82,85,83,89,112],step=26,spacing=10,left=2)
    p.line(174, f"十类中有 {len(chosen)} 类找到逐年合格的固定规则。" + (f"仍沿用每日基准的组合为{absent}。" if absent else ""))
    p.line(150, "每年分别取策略和每日最差 5% 整账的平均净 P&L。差额必须严格大于零，任一年持平或落后都会淘汰。")
    p.line(126, "每类从通过全部年度的候选中，选全期逐本平均净 P&L 最高者。净增、交易节费、其余损益和尾差均为组合名义 bp。")
    p.line(102, "LPR 与 Gamma 双条带均在周末 WW 带与固定 0.05 带之间切换。WW 按风险计算带宽，调到带边只交易超出带宽的部分。")
    p.finish([NOTE,"买入万二、卖出万七，另计原模型市场冲击与年化 2% 融资。规则在同批历史中比较，真实成交和未来年度仍待检验。"])
    p.begin("逐年核对入选规则", "每格为同一起息年双方各自最差 5% 整账的平均净 P&L 之差，单位 bp。每一列始终使用同一条规则。")
    short = dict(r50="随机50",r100="随机100",div="六行业",large="高成交额",small="低成交额",
                 highvol="高波动",ind_equip="装备制造",ind_mat="材料化工",ind_elec="电子信息",lowvol="低波动")
    columns = list(chosen.itertuples())
    by = a.set_index(["group","rule","year"])
    yrs = sorted(a.year.unique())
    rows = [[str(y)] + [f"{by.loc[(v.group,v.rule,y),'tail_gain_bp']:+.2f}" for v in columns] for y in yrs]
    if columns:
        width = min(92, 702 // len(columns))
        p.table(["起息年"] + [short[v.group] for v in columns], rows,
                [71] + [width] * len(columns), step=26, spacing=10)
    else:
        p.line(450, "本轮没有替代规则通过全部起息年。各组合继续采用每日基准。")
    p.finish([NOTE,"每份合约名义相同。50 只的组合 1 bp 为 1.5 万元，100 只的组合 1 bp 为 3 万元。"])
    for v in d.itertuples():
        selected = v.status == "qualified"
        msg = f"入选 {RULE[v.rule]}，共 {v.eligible} 条替代规则通过全部年度。" if selected else "通过全部年度的替代规则为零，沿用每日基准。"
        p.begin("附录　"+LABEL[v.group]+"　全部整手规则",msg+" 本表列出固定菜单中的全部 19 条。")
        sg = s[s.group == v.group]
        rows, flags = [], []
        for r in sg.itertuples():
            rows.append([RULE[r.rule],f"{r.mean_cny/10000:,.2f}",f"{r.tail_cny/10000:,.2f}",f"{r.gain_bp:.2f}",
                         f"{r.saved_bp:.2f}",f"{r.saved_cny/10000:.2f}",
                         (f"{r.saved_share_pct:.1f}%" if pd.notna(r.saved_share_pct) else "—"),
                         f"{r.worst_tail_bp:+.2f}" if r.rule!="daily" else "—",
                         f"{r.passed}/13" if r.rule!="daily" else "基准"])
            flags.append("winner" if selected and r.rule==v.rule else ("baseline" if r.rule=="daily" else ""))
        p.table(["规则","平均 P&L 万元","尾部 P&L 万元","净增 bp","节费 bp","节费 万元","节费占比","最弱年尾差 bp","年度通过"],
                rows,[145,95,98,64,65,70,68,95,68],step=19,spacing=9.1,flags=flags)
        p.finish([NOTE,"平均 P&L 逐本等权，尾部 P&L 按各年尾部本数加权。标色为本组入选规则；未达 13/13 的规则仅供比较。"])
    assert p.page == 12
    p.c.save()


if __name__ == "__main__":
    build()
