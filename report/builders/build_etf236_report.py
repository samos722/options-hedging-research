"""第 236～240 步的文字报告：docs/最终报告_临界点与ETF.md → outputs/report_etf236/call_临界点与ETF_报告.pdf（排版同 build_book229_report.py）。
    <有 PyMuPDF 的 Python 3.11> report/build_etf236_report.py
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("b229", ROOT / "report" / "build_book229_report.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
b.SRC = ROOT / "docs" / "最终报告_临界点与ETF.md"
b.FIG = ROOT / "outputs" / "report_etf236"
b.OUT = ROOT / "outputs" / "report_etf236" / "call_临界点与ETF_报告.pdf"
b.main()
