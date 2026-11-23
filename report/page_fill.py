"""PDF 每页填到多高（找排版留下的大块空白）。用有 PyMuPDF 的 Python 3.11：<venv311>/bin/python report/page_fill.py <pdf>"""
import sys
import pymupdf
d = pymupdf.open(sys.argv[1])
for i, p in enumerate(d):
    ys = [b[3] for b in p.get_text("blocks") if b[4].strip() and not b[4].strip().endswith(f"/ {len(d)}")]
    ys += [im["bbox"][3] for im in p.get_image_info()]
    print(i + 1, round(max(ys) if ys else 0), "|", p.get_text()[:28].replace("\n", " "))
