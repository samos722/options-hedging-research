"""最终规则摘要：docs/最终规则_摘要.md → outputs/report_etf236/call_最终规则_摘要.pdf（排版同 build_book229_report.py，图从 outputs/report_etf236/ 读）。
    <有 PyMuPDF 的 Python 3.11> report/build_final_rules.py
"""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("b229", ROOT / "report" / "build_book229_report.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
b.SRC = ROOT / "docs" / "最终规则_摘要.md"
b.FIG = ROOT / "outputs" / "report_etf236"
b.OUT = ROOT / "outputs" / "report_etf236" / "call_最终规则_摘要.pdf"
b.main()
