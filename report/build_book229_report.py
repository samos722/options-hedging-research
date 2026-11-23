"""第三次重排的文字报告：docs/最终报告_call账的大小.md → outputs/report_book229/call_账的大小_报告.pdf（PyMuPDF Story）。
只认这份 markdown 用到的写法：# / ## 标题、段落、- 和 1. 列表（一层）、| 表格 |、![说明](图)、**粗体**、`代码`。
图从 outputs/report_book227/ 读。冬青黑体没有 U+2212（−），排版前换成 "-"（同 build_final_report_v2.py）。
    <有 PyMuPDF 的 Python 3.11> report/build_book229_report.py
"""
import html
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "最终报告_call账的大小.md"
FIG = ROOT / "outputs" / "report_book227"
OUT = ROOT / "outputs" / "report_book229" / "call_账的大小_报告.pdf"
if Path("/System/Library/Fonts/Hiragino Sans GB.ttc").exists():
    FONT_DIR, F_REG, F_BOLD = "/System/Library/Fonts", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc"
else:
    FONT_DIR, F_REG, F_BOLD = "/tmp/fonts", "NotoSansSC-Regular.otf", "NotoSansSC-Bold.otf"
CSS = f"""
@font-face {{font-family: zh; src: url("{F_REG}");}}
@font-face {{font-family: zh; font-weight: bold; src: url("{F_BOLD}");}}
* {{font-family: zh;}}
body {{font-size: 10px; color: #1b2a3a; line-height: 1.6;}}
h1 {{font-size: 18px; font-weight: bold; margin: 0 0 6px 0;}}
h2 {{font-size: 13.5px; font-weight: bold; margin: 12px 0 4px 0;}}
p {{margin: 3px 0 5px 0;}}
ul, ol {{margin: 2px 0 6px 0;}}
li {{margin: 1px 0;}}
table {{border-collapse: collapse; margin: 4px 0 8px 0; width: 100%;}}
th {{background-color: #1b2a3a; color: #ffffff; font-weight: bold; font-size: 8.6px; padding: 2px 4px; text-align: left;}}
td {{font-size: 8.6px; padding: 2px 4px; border-bottom: 0.5px solid #d5dce3; vertical-align: top;}}
code {{font-size: 8.8px; color: #52514e;}}
.cap {{color: #52514e; font-size: 8.6px; margin: 2px 0 10px 0;}}
"""


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"\*(.+?)\*", r"<i>\1</i>", t)
    t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
    return t


def to_html(md):
    out, lines, i = [], md.splitlines(), 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if ln.startswith("# "):
            out.append(f"<h1>{inline(ln[2:])}</h1>")
        elif ln.startswith("## "):
            out.append(f"<h2>{inline(ln[3:])}</h2>")
        elif ln.startswith("!["):
            m = re.match(r"!\[(.*)\]\((.+)\)", ln)
            out.append(f'<img src="{m.group(2)}" width="500"/><p class="cap">{inline(m.group(1))}</p>')
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"-+", c) for c in cells):
                    rows.append(cells)
                i += 1
            h = "".join(f"<th>{inline(c)}</th>" for c in rows[0])
            num = lambda c: re.fullmatch(r"[0-9+\-−./% ]+", c) is not None and len(c) <= 24                 # "99 / 100 / 100"这种纯数字的格子也不折行
            nw = lambda j, c: ' style="white-space: nowrap"' if (j < 2 and len(c) <= 6) or (j > 0 and num(c)) else ""   # 短的前两列不折行（"行业""市值"）
            b = "".join("<tr>" + "".join(f"<td{nw(j, c)}>{inline(c)}</td>" for j, c in enumerate(r)) + "</tr>" for r in rows[1:])
            out.append(f"<table><tr>{h}</tr>{b}</table>")
            continue
        elif re.match(r"^(- |\d+\. )", ln):
            tag = "ol" if re.match(r"^\d+\. ", ln) else "ul"
            items = []
            while i < len(lines) and re.match(r"^(- |\d+\. |  )", lines[i]) and lines[i].strip():
                t = lines[i]
                if not t.startswith("  ") and (tag == "ol") != bool(re.match(r"^\d+\. ", t)):
                    break                                                                       # 无序列表后面紧跟有序列表（或反过来）：另起一个列表
                if t.startswith("  ") and items:
                    tt = t.strip()
                    items[-1] += ("\x01" + tt[2:]) if tt.startswith("- ") else (" " + tt)      # 缩进的子项另起一行（排版时换成 <br/>·）
                else:
                    items.append(re.sub(r"^(- |\d+\. )", "", t))
                i += 1
            st = re.match(r"^(\d+)\. ", ln)
            att = f' start="{st.group(1)}"' if st and st.group(1) != "1" else ""         # 被表格隔开的有序列表接着编号
            out.append(f"<{tag}{att}>" + "".join(f"<li>{inline(x).replace(chr(1), '<br/>· ')}</li>" for x in items) + f"</{tag}>")
            continue
        else:
            para = [ln]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|\||!\[|- |\d+\. )", lines[i + 1]):
                i += 1
                para.append(lines[i])
            out.append(f"<p>{inline(' '.join(para))}</p>")
        i += 1
    return "\n".join(out)


def main():
    """一块一块排（标题、段落、列表、表、图各是一块）：放不下就整块挪到下一页，避免 Story 跨页时画出上一页表头底色的残影。"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    blocks = [b_.replace("−", "-") for b_ in to_html(SRC.read_text()).split("\n")]
    arch = pymupdf.Archive()
    arch.add(pymupdf.Archive(FONT_DIR))
    arch.add(pymupdf.Archive(str(FIG)))
    W, H = pymupdf.paper_size("a4")
    X0, X1, Y0, Y1 = 48, W - 48, 50, H - 50
    writer = pymupdf.DocumentWriter(str(OUT))
    dev, y = writer.begin_page(pymupdf.Rect(0, 0, W, H)), Y0
    lead = lambda t: t.startswith("<h") or (t.startswith("<p>") and len(t) < 120 and t.endswith("：</p>")) or t.endswith("：</li></ul>")   # 标题、"读法："这种引出下一块的短段或列表
    groups, i = [], 0
    while i < len(blocks):                                                   # 引出的块跟后面的块合成一块，一起排
        g = blocks[i]
        while lead(blocks[i]) and i + 1 < len(blocks):
            i += 1
            g += blocks[i]
        groups.append(g)
        i += 1
    for blk in groups:
        st = pymupdf.Story(html=f"<body>{blk}</body>", user_css=CSS, archive=arch)
        more, filled = st.place(pymupdf.Rect(X0, y, X1, Y1))
        if more and y > Y0:
            writer.end_page()
            dev, y = writer.begin_page(pymupdf.Rect(0, 0, W, H)), Y0
            st = pymupdf.Story(html=f"<body>{blk}</body>", user_css=CSS, archive=arch)
            more, filled = st.place(pymupdf.Rect(X0, y, X1, Y1))
        while True:
            st.draw(dev)
            if not more:
                break
            writer.end_page()
            dev, y = writer.begin_page(pymupdf.Rect(0, 0, W, H)), Y0
            more, filled = st.place(pymupdf.Rect(X0, y, X1, Y1))
        y = pymupdf.Rect(filled).y1 + 2
    writer.end_page()
    writer.close()
    doc = pymupdf.open(str(OUT))
    for i, pg in enumerate(doc):
        pg.insert_text((W - 70, H - 25), f"{i + 1} / {len(doc)}", fontsize=8, color=(0.48, 0.47, 0.45))
    doc.subset_fonts()                                                      # 每块都嵌一次字体，不子集化会有几十 MB
    tmp = OUT.with_suffix(".tmp.pdf")
    doc.save(str(tmp), garbage=4, deflate=True)
    n = len(doc)
    doc.close()
    tmp.replace(OUT)
    print("saved", OUT, n, "页", f"{OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
