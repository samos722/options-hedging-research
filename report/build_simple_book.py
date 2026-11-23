"""简化版报告（组合对冲：策略对比 + 尾部风险）：docs/简化报告_组合对冲_策略与尾部.md → outputs/report_simple/call_组合对冲_简化版.pdf（排版同 build_book229_report.py）。
先跑 report/simple_book_calc.py、simple_book_figs.py、simple_book_md.py（Anaconda 3.9），再用有 PyMuPDF 的 Python 3.11 跑这个。
表格列多、格子不折行，按表头给每列定 px 宽（PyMuPDF Story 不认百分比宽度）。
"""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("b229", ROOT / "report" / "build_book229_report.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
b.SRC = ROOT / "docs" / "简化报告_组合对冲_策略与尾部.md"
b.FIG = ROOT / "outputs" / "report_simple"
b.OUT = ROOT / "outputs" / "report_simple" / "call_组合对冲_简化版.pdf"
b.CSS += "th {font-size: 8.2px; padding: 2px 3px;} td {font-size: 8.2px; padding: 2px 3px;}"
WIDTH = {                                                                   # 按第二列表头认表
    "什么时候看": (96, 110, 250),
    "次 / 年（2013–2015）": (92, 40, 110, 110, 110),            # 11-22 改：宽度加 padding 不超过版心约 494px，超了 Story 会挤最后一列
    "其他": (80, 74, 74, 74, 74, 74),
    "一年几次": (96, 32, 60, 70, 70, 70, 54),
    "时点（三段）": (96, 84, 84, 66, 84, 44),
    "每天查带": (60, 54, 90, 72, 64, 50, 50),
    "每 N 天 + 末日 0.05": (80, 40, 62, 74, 74, 74, 48),
    "100 只每 5 天": (100, 90, 90, 90, 90),
    "2016–2017": (100, 64, 82, 92, 82, 38),
    "2018–2020（额度 -52.8）": (126, 104, 104, 50, 74),
    "2018–2020": (116, 60, 70, 70, 142),
    "每年次数": (140, 50, 100, 100, 100),
    "6 组都四段稳过": (110, 76, 130, 110, 30),
    "原口径：6 组都稳过 / 重抽（2021 年以后、2013–2015） / 稳": (130, 180, 180),
    "2021 年以后：原口径": (200, 92, 92, 86),
    "四段都稳的规则（换 6 组错开日子、按起息月重抽也稳）": (96, 150, 52, 166),
    "规则（第 320、322 步）": (56, 96, 64, 112, 100, 30),
    "规则（第 328 步）": (56, 96, 64, 112, 100, 30),
    "次 / 年": (96, 48, 60, 52, 50, 56, 80),
    "平均 PnL": (100, 86, 96, 92, 88),
    "一年调几次": (110, 56, 66, 90, 90, 50),
    "平均 PnL（50 只）": (92, 82, 92, 92, 104),
    "规则": (40, 94, 40, 52, 80, 76, 60),
    "权利金": (58, 44, 50, 60, 48, 60, 60, 54),
    "绝对 PnL 平均": (112, 110, 120, 120),
    "权利金（三段）": (50, 84, 74, 80, 74, 80),
    "怎么调": (130, 330),
    "做法": (30, 82, 80, 104, 104, 58),
}
_orig = b.to_html


def to_html(md):
    out = []
    for blk in _orig(md).split("\n"):
        if blk.startswith("<table>"):
            heads = re.findall(r"<th>(.*?)</th>", blk)
            w = WIDTH.get(re.sub(r"<.*?>", "", heads[1]).replace("−", "-") if len(heads) > 1 else "")
            if w:
                it = iter(w)
                blk = re.sub(r"<th>", lambda m: f'<th style="width: {next(it)}px">', blk, count=len(w))
        out.append(blk.replace("&lt;br&gt;", "<br/>"))                    # 11-22 加：格子里的 <br> 当换行（Story 在中文处自动折行会丢字）
    return "\n".join(out)


b.to_html = to_html
b.main()
