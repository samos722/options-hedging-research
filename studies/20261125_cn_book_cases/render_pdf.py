"""Typeset the ten recommendations and their traced books from the report snapshot."""

import argparse
import json
import re
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_INPUT = ROOT / "outputs" / HERE.name / "report.json"
DEFAULT_OUTPUT = ROOT / "deliverables/27_cn_book_cases.pdf"
REGULAR = "BookCasesDeng"
BOLD = "BookCasesDengBold"
INK, MUTED, GREEN, RUST = "#172C37", "#46606B", "#006858", "#99462D"
LINE, PALE, LIGHT = "#CAD9DA", "#E9F2F0", "#F6F8F8"
LEFT = 40
W = 700
H = 928
# Unbroken codes, dates, rates and signed amounts remain legible in narrow columns.
TOKENS = re.compile(r"\s+|[+−-]?[A-Za-z0-9]+(?:[-.,:/][A-Za-z0-9]+)*[%％]?|.")
CLOSING = set("，。；：？！、）】》’”％%.,;:?!)]}")
OPENING = set("（【《‘“([{")


def wrap(text, width, size, font=REGULAR):
    result = []
    # The installed Deng face lacks U+2212, which would hide the loss sign when embedded.
    for paragraph in str(text).replace("−", "-").splitlines():
        pieces = TOKENS.findall(paragraph.strip())
        if not pieces:
            continue
        words = []
        for piece in pieces:
            if piece in CLOSING and words:
                words[-1] += piece
            elif words and words[-1][-1] in OPENING:
                words[-1] += piece
            else:
                words.append(piece)
        line = ""
        for word in words:
            trial = line + word
            if line and pdfmetrics.stringWidth(trial, font, size) > width:
                result.append(line.rstrip())
                line = word.lstrip()
            else:
                line = trial.lstrip()
        if line:
            result.append(line.rstrip())
    return result


class Sheet:
    def __init__(self, canvas, width, height):
        self.c, self.w, self.h = canvas, width, height
        self.c.setPageSize((width, height))

    def text(self, x, top, content, size=12, color=INK, font=REGULAR, align="left"):
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        baseline = self.h - top - size * .82
        write = self.c.drawRightString if align == "right" else self.c.drawString
        write(x, baseline, content)

    def lines(self, x, y, lines, size, leading, color=INK, font=REGULAR, align="left"):
        for line in lines:
            self.text(x, y, line, size, color, font, align)
            y += leading
        return y

    def rect(self, x, y, w, h, col):
        self.c.setFillColor(HexColor(col))
        self.c.rect(x, self.h-y-h, w, h, fill=1, stroke=0)

    def rule(self, x, y, width, col=LINE):
        self.c.setStrokeColor(HexColor(col))
        self.c.setLineWidth(.65)
        self.c.line(x, self.h-y, x+width, self.h-y)

    def link(self, key, x, top, w, h):
        self.c.linkRect("", key, (x, self.h-top-h, x+w, self.h-top), relative=0, thickness=0)

    def end(self, home=True):
        y = self.h - 37
        self.rule(LEFT, y, self.w-2*LEFT)
        if home:
            self.text(LEFT, y+11, "返回十组推荐表", 9.5, GREEN, BOLD)
            self.link("overview", LEFT, y+3, 90, 25)
        self.text(self.w-LEFT, y+11, str(self.c.getPageNumber()), 10, MUTED, align="right")
        self.c.showPage()


def overview(c, data):
    widths = [77, 186, 63, 63, 143, 153, 90, 205]
    width = sum(widths) + 2*LEFT
    body_size, head_size, lead = 11, 10.6, 14.6
    intro = wrap(data["summary"], width - 2*LEFT, 13)
    title = wrap(data["title"], width - 2*LEFT, 26, BOLD)
    title_y = 53
    intro_y = title_y + len(title)*32 + 10
    table_y = intro_y + len(intro)*20 + 24
    wrapped = []
    for i, row in enumerate([data["headers"], *data["rows"]]):
        if len(row) != len(widths):
            raise ValueError(f"Recommendation table row {i} has {len(row)} cells, expected 8")
        cells = []
        for j, (value, w) in enumerate(zip(row, widths)):
            # Keep the published identifier on a line of its own at the left of each rule.
            value = str(value)
            if i and j == 1:
                value = re.sub(r"^(R\d\d-\d{3})\s*[，,·｜|：:]?\s*", r"\1\n", value)
            cells.append(wrap(value, w-13, head_size if i == 0 else body_size,
                              BOLD if i == 0 or j == 0 else REGULAR))
        row_h = max((28 if i == 0 else 39), max(map(len,cells))*lead + 12)
        wrapped.append((cells, row_h))
    table_h = sum(h for _, h in wrapped)
    unit_note = "损益单位为整本名义的 bp。50 只股票的组合每 1 bp = 1.5 万元，100 只股票的组合每 1 bp = 3 万元。点击组合可查看实账。"
    height = max(696, table_y + table_h + 81)
    if height >= width:
        raise ValueError("Overview exceeds landscape height; shorten the eight table cells")
    p = Sheet(c, width, height)
    c.bookmarkPage("overview")
    c.addOutlineEntry("十组推荐表", "overview")
    p.text(LEFT, 28, "A 股期权对冲研究  /  27", 10.5, GREEN, BOLD)
    p.lines(LEFT, title_y, title, 26, 32, INK, BOLD)
    p.lines(LEFT, intro_y, intro, 13, 20)
    y = table_y
    for i, (cells, row_h) in enumerate(wrapped):
        if i == 0 or i % 2 == 0:
            p.rect(LEFT, y, width-2*LEFT, row_h, PALE if not i else LIGHT)
        x = LEFT
        for j, (lines, w) in enumerate(zip(cells, widths)):
            right = j in (2,3,5,6)
            color = GREEN if i and j in (0,2) else INK
            p.lines(x+w-6 if right else x+6, y+(row_h-len(lines)*lead)/2+2,
                    lines, head_size if i == 0 else body_size, lead, color,
                    BOLD if i == 0 or j == 0 else REGULAR, "right" if right else "left")
            x += w
        y += row_h
        p.rule(LEFT, y, width-2*LEFT)
        if i:
            p.link(f"g{i}", LEFT, y-row_h, width-2*LEFT, row_h)
    p.text(LEFT, y+14, unit_note, 10, MUTED)
    p.end(home=False)


def blocks(group):
    items = [("全期平均，每本相对每日", [group["accounting"], group["coverage"]], GREEN)]
    for key, color in [("gain", GREEN), ("loss", RUST)]:
        case = group[key]
        items.append((case["heading"], [case["context"], case["trade"]], color))
    items.append(("两种尾部风险", [group["tail"]], RUST))
    return items


def prepare_block(title, paragraphs, color, width, body_size, leading):
    heading = wrap(title, width, 13.5, BOLD)
    groups = [wrap(x, width, body_size) for x in paragraphs if x]
    height = 9 + len(heading)*18 + 4 + sum(len(lines)*leading+4 for lines in groups) + 11
    return heading, groups, color, height


def draw_block(p, item, y, body_size, leading):
    heading, groups, color, _ = item
    p.rule(LEFT, y, p.w-2*LEFT)
    y = p.lines(LEFT, y+9, heading, 13.5, 18, color, BOLD) + 4
    for lines in groups:
        y = p.lines(LEFT, y, lines, body_size, leading) + 4
    return y+11


def portfolio(c, group, i):
    width = W-2*LEFT
    name = group["name"]
    p = Sheet(c, W, H)
    dest = f"g{i}"
    c.bookmarkPage(dest)
    c.addOutlineEntry(name, dest)
    p.text(LEFT, 25, "A 股期权对冲研究  /  27", 10, GREEN, BOLD)
    p.text(W-LEFT, 25, group["sid"], 10.5, GREEN, BOLD, "right")
    p.text(LEFT, 47, name, 27, INK, BOLD)
    y = p.lines(LEFT, 88, wrap(group["operation"], width, 12.2), 12.2, 17.4, MUTED) + 10
    cons = [wrap(q, width-26, 12.7, BOLD) for q in group["conclusions"]]
    box = sum(map(len, cons))*18.2 + (len(cons)-1)*4 + 18
    p.rect(LEFT, y, width, box, PALE)
    ty = y + 9
    for phrase in cons:
        ty = p.lines(LEFT+13, ty, phrase, 12.7, 18.2, INK, BOLD)+4
    y += box+15
    # Prefer one complete portfolio per sheet; use a second sheet before reducing the body further.
    for fs, lead in [(13.3,19.3), (12.8,18.6), (12.1,17.4), (11.6,16.3), (11.2,15.7)]:
        parts = [prepare_block(*b, width, fs, lead) for b in blocks(group)]
        if y + sum(x[3] for x in parts) <= H-48:
            break
    else:
        fs, lead = 12.1, 17.4
        parts = [prepare_block(*b, width, fs, lead) for b in blocks(group)]
    for j, item in enumerate(parts):
        if y + item[3] > H-48:
            p.end()
            p = Sheet(c, W, H)
            p.text(LEFT, 30, name + "  /  续页", 18.5, INK, BOLD)
            p.text(W-LEFT, 34, group["sid"], 10, GREEN, BOLD, "right")
            y = 73
            if y + item[3] > H-48:
                raise ValueError(f"Single case section too long: {name} {j}")
        y = draw_block(p, item, y, fs, lead)
    p.end()


def methods(c, data):
    groups = [("阅读口径", data["notes"]), ("计算方法与证据范围", data["method"])]
    p = Sheet(c, W, H)
    c.bookmarkPage("methods")
    c.addOutlineEntry("数据与计算口径", "methods")
    p.text(LEFT, 27, "A 股期权对冲研究  /  27", 10, GREEN, BOLD)
    p.text(LEFT, 54, "数据与计算口径", 25, INK, BOLD)
    y = 113
    for title, entries in groups:
        if not entries:
            continue
        for j, entry in enumerate(entries):
            lines = wrap(entry, W-2*LEFT, 12.1)
            required = len(lines)*18.2+9+(38 if j == 0 else 0)
            if y+required > H-54:
                p.end()
                p = Sheet(c, W, H)
                p.text(LEFT, 31, "数据与计算口径  /  续页", 18.5, INK, BOLD)
                y = 75
            if j == 0:
                p.rule(LEFT, y, W-2*LEFT)
                p.text(LEFT, y+9, title, 14, GREEN, BOLD)
                y += 36
            y = p.lines(LEFT, y, lines, 12.1, 18.2)+9
        y += 12
    p.end()


def build(src, target):
    data = json.loads(src.read_text(encoding="utf-8"))
    assert len(data["groups"]) == len(data["rows"]) == 10 and len(data["headers"]) == 8
    for alias, file in [(REGULAR, "Deng.ttf"), (BOLD, "Dengb.ttf")]:
        pdfmetrics.registerFont(TTFont(alias, str(Path("C:/Windows/Fonts") / file)))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".partial.pdf")
    c = Canvas(str(tmp), invariant=True, pageCompression=1)
    c.setTitle(data["title"])
    c.setAuthor("Options Hedge Study")
    overview(c, data)
    for i, group in enumerate(data["groups"], 1):
        portfolio(c, group, i)
    methods(c, data)
    c.save()
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.input, args.output)
