"""Render the recommendation using the project's Chinese print layout."""
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = spec_from_file_location("grid_print", HERE.parent / "20261125_cn_random100_grid/render.py")
layout = module_from_spec(spec)
spec.loader.exec_module(layout)


def header(canvas, doc):
    canvas.saveState()
    left, height = 42, doc.pageTemplate.pagesize[1]
    canvas.setFont(layout.base.BOLD,9)
    canvas.setFillColor(layout.base.GREEN)
    canvas.drawString(left,height-32,"A 股期权对冲研究  /  31")
    canvas.setFont(layout.base.REG,9)
    canvas.drawRightString(doc.pageTemplate.pagesize[0]-left,22,str(doc.page))
    canvas.restoreState()


if __name__=="__main__":
    layout.HERE = HERE
    layout.SOURCE = HERE / "results.md"
    layout.TARGET = HERE.parents[1] / "deliverables/31_cn_random100_stock_only.pdf"
    layout.furniture = header
    layout.build(layout.SOURCE,layout.TARGET)
