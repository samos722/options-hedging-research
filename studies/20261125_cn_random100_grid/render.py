"""Print study 29. Standalone Markdown markers: <!-- pagebreak -->, <!-- landscape -->,
<!-- portrait -->. An image line ![caption](local.png) prints the image above its caption.
"""

import importlib.util
import os
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from xml.sax.saxutils import escape, quoteattr

from PIL import Image as Raster
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE / "results.md"
TARGET = ROOT / "deliverables/29_cn_random100_grid.pdf"
layout = importlib.util.spec_from_file_location("mechanism_print", HERE.parent / "20261125_cn_mechanisms/render.py")
base = importlib.util.module_from_spec(layout)
layout.loader.exec_module(base)
SIZES = {"portrait": A4, "landscape": landscape(A4)}
TOP, BOTTOM, SIDE = 49, 40, 36
DIRECTIVE = re.compile(r"^<!--\s*(pagebreak|landscape|portrait)\s*-->$")
DRAWING = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)$")
NUMERICAL = re.compile(r"^[0-9+−–\-.,，%％／/\s×→~～:：±]+$")


def blocks(markdown):
    ordinary = []
    fenced = False
    for line in markdown.splitlines():
        value = line.strip()
        if value.startswith("```"):
            fenced = not fenced
        marker = DIRECTIVE.fullmatch(value) if not fenced else None
        image = DRAWING.fullmatch(value) if not fenced else None
        if not marker and not image:
            ordinary.append(line)
            continue
        yield from base.parse("\n".join(ordinary))
        ordinary.clear()
        yield ("break", marker[1]) if marker else ("image", image.groups())
    yield from base.parse("\n".join(ordinary))


def content_size(orientation):
    w, h = SIZES[orientation]
    return w - 2 * SIDE - 12, h - TOP - BOTTOM - 12


def inline(text):
    """Preserve working relative source links when the portable project folder is moved."""
    runs = []
    for part in base.INLINE.split(text.replace("−", "-")):
        if part.startswith("**") and part.endswith("**"):
            runs.append("<b>" + inline(part[2:-2]) + "</b>")
        elif part.startswith("[") and "](" in part and part.endswith(")"):
            label, uri = part[1:-1].split("](", 1)
            dest = urlsplit(uri)
            if not dest.scheme:
                local = (HERE / unquote(dest.path)).resolve() if dest.path else SOURCE
                if not local.is_file():
                    raise FileNotFoundError(local)
                uri = quote(os.path.relpath(local, TARGET.parent).replace(os.sep, "/"))
                if dest.fragment:
                    uri += "#" + quote(unquote(dest.fragment))
            runs.append(f'<link href={quoteattr(uri)} color="#006858" underline="1">{escape(label)}</link>')
        else:
            runs.append(escape(part.strip("`") if part.startswith("`") else part))
    return "".join(runs)


def make_table(rows, width):
    head = rows[0]
    n = len(head)
    if n == 0 or any(len(r) != n for r in rows):
        raise ValueError(f"Inconsistent columns in table: {head}")
    dense = len(rows) >= 16 or n >= 8
    wide_grid = len(rows) >= 25 and n == 5 and width > A4[0]
    size = 9.1 if dense else 10.0
    pad = 3.0 if dense else 4.5
    numeric = [all(NUMERICAL.fullmatch(v.replace("**","")) for v in col) for col in zip(*rows[1:])]
    if not numeric:
        numeric = [False] * n
    lengths = [max(pdfmetrics.stringWidth(re.sub(r"[\*`]", "", cell.replace("−", "-")),
                                          base.BOLD if k == 0 else base.REG, size)
                   for k, cell in enumerate(column)) + 2 * pad for column in zip(*rows)]
    if n == 5 and len(rows) >= 25:
        first = min(max(lengths[0] + 7, 46), width * .17)
        widths = [first] + [(width - first) / 4] * 4
    else:
        # Size prose and short numerical columns separately. A single long prose cell should
        # have space to wrap without forcing another column narrower than a readable number.
        ideal = [min(max(27, x), width * (.62 if n <= 3 else .42)) for x in lengths]
        if sum(ideal) <= width:
            extra = (width - sum(ideal)) / n
            widths = [v + extra for v in ideal]
        else:
            floors = [min(v, 52 if numeric[j] else 37) for j, v in enumerate(ideal)]
            if sum(floors) >= width:
                raise ValueError(f"Too many columns in {head}; use a landscape page")
            scale = (width - sum(floors)) / (sum(ideal) - sum(floors))
            widths = [f + (v - f) * scale for f, v in zip(floors, ideal)]
    cells = []
    for i, row in enumerate(rows):
        line = []
        for j, cell in enumerate(row):
            st = base.style("GridCell", size, size * (1.21 if wide_grid else 1.36),
                            fontName=base.BOLD if i == 0 else base.REG, spaceAfter=0,
                            alignment=TA_RIGHT if numeric[j] else TA_LEFT)
            line.append(Paragraph(inline(cell), st))
        cells.append(line)
    rendered = Table(cells, colWidths=widths, repeatRows=1, splitByRow=1, splitInRow=0, hAlign="LEFT")
    rendered.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E9F2F0")),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F6F8F8")]),
        ("LINEBELOW", (0,0), (-1,-1), .4, base.LINE), ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
        ("LEFTPADDING", (0,0), (-1,-1), pad), ("RIGHTPADDING", (0,0), (-1,-1), pad),
        ("TOPPADDING", (0,0), (-1,-1), 1.15 if wide_grid else 2.2 if dense else 4.3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 1.15 if wide_grid else 2.2 if dense else 4.3),
    ]))
    return rendered


def figure(data, width, height):
    title, path = data
    filename = (HERE / unquote(path)).resolve()
    with Raster.open(filename) as pic:
        scale = min(width / pic.width, (height * .68) / pic.height)
        graphic = Image(str(filename), width=pic.width * scale, height=pic.height * scale)
    caption = base.style("Caption", 9, 13, alignment=TA_CENTER, textColor=base.MUTED, spaceBefore=3)
    return [graphic, Paragraph(inline(title), caption)] if title else [graphic, Spacer(1, 7)]


class GridReport(BaseDocTemplate):
    afterFlowable = base.Report.afterFlowable


def furniture(c, doc):
    c.saveState()
    w, h = doc.pageTemplate.pagesize
    left, right = SIDE + 6, w - SIDE - 6
    c.setFont(base.BOLD, 9)
    c.setFillColor(base.GREEN)
    c.drawString(left, h - 32, "A 股期权对冲研究  /  29")
    c.setStrokeColor(base.LINE)
    c.line(left, 31, right, 31)
    c.setFillColor(base.MUTED)
    c.setFont(base.REG, 9)
    c.drawRightString(right, 17, str(doc.page))
    c.restoreState()


def build(source=SOURCE, target=TARGET):
    for family, filename in ((base.REG, "Deng.ttf"), (base.BOLD, "Dengb.ttf")):
        pdfmetrics.registerFont(TTFont(family, str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename)))
    pdfmetrics.registerFontFamily(base.REG, normal=base.REG, italic=base.REG, bold=base.BOLD, boldItalic=base.BOLD)
    data = list(blocks(source.read_text(encoding="utf-8")))
    if not data or data[0][0] != "h1":
        raise ValueError("Study must begin with a title")
    temp = target.with_suffix(".partial.pdf")
    doc = GridReport(str(temp), pagesize=A4, title=data[0][1], author="Options Hedge Study", invariant=True)
    for name, (w, h) in SIZES.items():
        frame = Frame(SIDE, BOTTOM, w - 2*SIDE, h - TOP - BOTTOM, id=name)
        doc.addPageTemplates(PageTemplate(id=name, frames=[frame], pagesize=(w,h), onPage=furniture))
    items, heads = [], []
    orientation = "portrait"
    for tag, value in data:
        if tag.startswith("h"):
            heads.append(Paragraph(inline(value), base.STYLES[tag]))
            continue
        if tag == "break":
            if heads:
                raise ValueError("Put page markers before headings")
            if value != "pagebreak":
                orientation = value
                items.append(NextPageTemplate(orientation))
            items.append(PageBreak())
            continue
        width, height = content_size(orientation)
        if tag == "table":
            content = [make_table(value, width), Spacer(1, 7)]
        elif tag == "image":
            content = figure(value, width, height)
        else:
            style = base.style("LandscapeNote", 10.2, 14.2, spaceAfter=4) if orientation == "landscape" and tag == "p" else base.STYLES[tag]
            content = [Paragraph(inline(value), style)]
        items.append(KeepTogether(heads + content))
        heads = []
    if heads:
        raise ValueError("Last heading has no content")
    doc.build(items)
    temp.replace(target)


if __name__ == "__main__":
    build()
