"""Print the mechanism study directly from its published Markdown."""

import os
import re
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE / "results.md"
TARGET = ROOT / "deliverables/28_cn_mechanisms.pdf"
REG, BOLD = "Deng28", "Deng28Bold"
GREEN, INK, MUTED, LINE = [colors.HexColor(t) for t in ("#006858", "#172C37", "#46606B", "#CAD9DA")]
MARGIN = 39
WIDTH = A4[0] - 2 * MARGIN - 12  # SimpleDocTemplate frames have 6 pt left/right padding.
INLINE = re.compile(r"(\[[^\]]+\]\([^\n)]+\)|\*\*.+?\*\*|`[^`]+`)")


def text_runs(text):
    # Deng lacks U+2212. Use a visible ASCII minus for negative results.
    text = text.replace("−", "-")
    pieces = []
    for value in INLINE.split(text):
        if value.startswith("**") and value.endswith("**"):
            pieces.append("<b>" + text_runs(value[2:-2]) + "</b>")
        elif value.startswith("[") and "](" in value and value.endswith(")"):
            label, target = value[1:-1].split("](", 1)
            parts = urlsplit(target)
            if not parts.scheme:
                # Resolve relative to the source, not the PDF's deliverables folder.
                local = (HERE / unquote(parts.path)).resolve() if parts.path else SOURCE
                if not local.is_file():
                    raise ValueError(f"Missing source link: {target}")
                target = "https://github.com/victorji2002/options-hedging-research/blob/main/" + quote(
                    local.relative_to(ROOT).as_posix()) + ("#" + quote(unquote(parts.fragment)) if parts.fragment else "")
            pieces.append(f'<link href={quoteattr(target)} color="#006858" underline="1">{escape(label)}</link>')
        else:
            pieces.append(escape(value.strip("`") if value.startswith("`") else value))
    return "".join(pieces)


def parse(text):
    """Read headings, prose, lists, fenced commands and simple pipe tables used in project studies."""
    blocks, paragraph, rows = [], [], []
    fenced = False
    for line in [*text.splitlines(), ""]:
        line = line.strip()
        if fenced and not line.startswith("```"):
            if line:
                blocks.append(("code", line))
            continue
        item = re.match(r"^([-*]|\d+[.)])\s+(.+)", line)
        heading = re.match(r"^(#{1,4})\s+(.+)", line)
        is_table = line.startswith("|")
        if paragraph and (not line or heading or item or is_table or line.startswith("```")):
            blocks.append(("p", " ".join(paragraph)))
            paragraph.clear()
        if rows and not is_table:
            blocks.append(("table", rows))
            rows = []
        if not line:
            continue
        if line.startswith("```"):
            fenced = not fenced
        elif is_table:
            cells = [v.strip() for v in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", v) for v in cells):
                rows.append(cells)
        elif heading:
            blocks.append(("h" + str(len(heading[1])), heading[2]))
        elif item:
            blocks.append(("list", ("• " if item[1] in ("-", "*") else item[1] + " ") + item[2]))
        else:
            paragraph.append(line)
    if fenced:
        raise ValueError("Unclosed code fence")
    return blocks


def style(name, size, leading, **fields):
    return ParagraphStyle(name, fontName=fields.pop("fontName", REG), fontSize=size, leading=leading,
                          textColor=fields.pop("textColor", INK), wordWrap="CJK", allowWidows=0, allowOrphans=0,
                          spaceAfter=fields.pop("spaceAfter", 6), **fields)


BODY = style("Body", 11.2, 17.3)
STYLES = {
    "h1": style("Title", 22, 29, fontName=BOLD, spaceAfter=13, keepWithNext=1),
    "h2": style("Section", 16, 21, fontName=BOLD, textColor=GREEN, spaceBefore=14, spaceAfter=8, keepWithNext=1),
    "h3": style("Subsection", 12, 17, fontName=BOLD, spaceBefore=7, keepWithNext=1),
    "h4": style("Minor", 11.2, 16, fontName=BOLD, keepWithNext=1),
    "p": BODY, "list": style("List", 11, 16.7, leftIndent=12, firstLineIndent=-10, spaceAfter=5),
    "code": style("Command", 9.5, 14, textColor=MUTED, leftIndent=9, spaceAfter=2),
}


def table(rows):
    n = len(rows[0])
    if any(len(row) != n for row in rows):
        raise ValueError(f"Inconsistent table at {rows[0]}")
    numeric = [all(re.fullmatch(r"[+−\-\d\s.%,，/–～]+", row[j]) for row in rows[1:]) for j in range(n)]
    size = 10.2 if n <= 5 else 9.0
    desired = []
    for j in range(n):
        width = max(pdfmetrics.stringWidth(re.sub(r"[`*]", "", r[j]), BOLD if i == 0 else REG, size)
                    for i, r in enumerate(rows)) + 13
        desired.append(min(max(width, 38), WIDTH * (.47 if j == 0 else .42)))
    minimum = [min(w, 65 if j == 0 else 42) for j, w in enumerate(desired)]
    remaining = WIDTH - sum(minimum)
    need = sum(desired) - sum(minimum)
    widths = [m + remaining * (w - m) / need if need else WIDTH / n for m, w in zip(minimum, desired)]
    cells = []
    for i, row in enumerate(rows):
        line = []
        for j, cell in enumerate(row):
            st = style("Cell", size, size * 1.38, fontName=BOLD if i == 0 else REG, spaceAfter=0,
                       alignment=TA_RIGHT if numeric[j] else TA_LEFT)
            line.append(Paragraph(text_runs(cell), st))
        cells.append(line)
    t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.HexColor("#E9F2F0")),
                           ("ROWBACKGROUNDS", (0,1), (-1,-1), (colors.white, colors.HexColor("#F6F8F8"))),
                           ("LINEBELOW", (0,0), (-1,-1), .45, LINE), ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
                           ("LEFTPADDING", (0,0), (-1,-1), 5), ("RIGHTPADDING", (0,0), (-1,-1), 5),
                           ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5)]))
    return t


class Report(SimpleDocTemplate):
    def afterFlowable(self, item):
        if isinstance(item, Paragraph) and item.style.name in ("Title", "Section"):
            dest = f"heading-{self.seq.nextf('section')}"
            self.canv.bookmarkHorizontalAbsolute(dest, self.frame._y + item.height)
            self.canv.addOutlineEntry(item.getPlainText(), dest, level=0 if item.style.name == "Title" else 1)


def furniture(c, doc):
    c.saveState()
    left, right, h = MARGIN + 6, A4[0] - MARGIN - 6, A4[1]
    c.setFillColor(GREEN)
    c.setFont(BOLD, 9)
    c.drawString(left, h - 34, "A 股期权对冲研究  /  28")
    c.setStrokeColor(LINE)
    c.line(left, 32, right, 32)
    c.setFillColor(MUTED)
    c.setFont(REG, 9)
    c.drawRightString(right, 18, str(doc.page))
    c.restoreState()


def main():
    for family, filename in ((REG, "Deng.ttf"), (BOLD, "Dengb.ttf")):
        pdfmetrics.registerFont(TTFont(family, str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / filename)))
    pdfmetrics.registerFontFamily(REG, normal=REG, bold=BOLD, italic=REG, boldItalic=BOLD)
    blocks = parse(SOURCE.read_text(encoding="utf-8"))
    if not blocks or blocks[0][0] != "h1":
        raise ValueError("Expected a study title")
    tmp = TARGET.with_suffix(".partial.pdf")
    doc = Report(str(tmp), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=50, bottomMargin=41,
                 title=blocks[0][1], author="Options Hedge Study", invariant=True)
    story, headings = [], []
    for tag, data in blocks:
        if tag.startswith("h"):
            headings.append(Paragraph(text_runs(data), STYLES[tag]))
            continue
        content = [table(data), Spacer(1, 7)] if tag == "table" else [Paragraph(text_runs(data), STYLES[tag])]
        # A case, a small table and the heading directly above it each stay on the same page.
        story.append(KeepTogether(headings + content))
        headings = []
    if headings:
        raise ValueError("Study ends with a heading without content")
    doc.build(story, onFirstPage=furniture, onLaterPages=furniture)
    tmp.replace(TARGET)


if __name__ == "__main__":
    main()
