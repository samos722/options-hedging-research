"""第 312、312b～312f 步小结：docs/小结_当成优化问题来解_第312步.md → outputs/report_book312/当成优化问题来解_第312步.pdf（排版同 build_book229_report.py）。
先用 Anaconda 3.9 跑 report/book312_figs.py、report/book312b_figs.py，再用有 PyMuPDF 的 Python 3.11 跑这个。
表格按表头给每列定 px 宽（PyMuPDF Story 不认百分比宽度）。
建完跑 report/check_pdf_text.py <md> <pdf>，查每个格子、每段都在 PDF 文字里（Story 在窄格子里折行会丢字）。
"""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("b229", ROOT / "report" / "build_book229_report.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
b.SRC = ROOT / "docs" / "小结_当成优化问题来解_第312步.md"
b.FIG = ROOT / "outputs" / "report_book312"
b.OUT = ROOT / "outputs" / "report_book312" / "当成优化问题来解_第312步.pdf"
b.CSS += "th {font-size: 8.2px; padding: 2px 3px;} td {font-size: 8.2px; padding: 2px 3px;}"
WIDTH = {                                                                   # 按第二列表头认表
    "2016–2017": (78, 58, 58, 58, 58, 50, 66),
    "规则": (26, 88, 54, 62, 62, 62, 30, 40),
    "候选": (28, 140, 84, 46, 84, 46),
}
_orig = b.to_html


def to_html(md):
    out = []
    for blk in _orig(md).split("\n"):
        if blk.startswith("<table>"):
            heads = re.findall(r"<th>(.*?)</th>", blk)
            w = WIDTH.get(re.sub(r"<.*?>", "", heads[1]) if len(heads) > 1 else "")
            if w:
                it = iter(w)
                blk = re.sub(r"<th>", lambda m: f'<th style="width: {next(it)}px">', blk, count=len(w))
        out.append(blk)
    return "\n".join(out)


b.to_html = to_html
b.main()
