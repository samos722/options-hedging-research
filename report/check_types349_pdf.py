# -*- coding: utf-8 -*-
"""分类账报告 PDF 的文字核对（从 check_simple_pdf.py 复制，改了文件路径、比较前去掉不换行空格；11-22 晚）。原说明：简化版 PDF 的文字核对（11-22 加，下午按第五轮核对改）：md 里的表格格子、正文段落，PDF 抽出的文字里是不是一个字都不少。
PyMuPDF Story 在表格格子里中文处自动折行会丢一个字，所以每次重建后都要跑。用有 PyMuPDF 的 Python 3.11 跑：
    <venv311>/bin/python report/check_simple_pdf.py            （有问题时退出码 1）
三道检查：
  (1) 次数：每种格子文字（如"不过""6 / 6"）在整份 md 里出现几次，PDF 里就不能少于几次——短格子丢字查得出来；
  (2) 顺序：格子按 md 的顺序在 PDF 文字里从前往后依次找，找不到的报出来（表格抽文字一般是逐行的；报出来的要人看一眼）；
  (3) 段落：每段正文整段都要在 PDF 里（允许中间插进"页号/总页数"的页脚）。
已知不算问题的："·" 被字体换成 "・"（第三节那一格，比较前统一换掉）。
"""
import re
import sys
from collections import Counter
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
md = (ROOT / "docs" / "分类账_推荐规则报告.md").read_text()
doc = fitz.open(ROOT / "outputs" / "report_etf236" / "call_分类账_推荐规则报告.pdf")
NP = len(doc)


def norm(s):
    s = s.replace("**", "").replace("`", "").replace("<br>", "").replace("\u00a0", "")
    s = s.replace("-", "−").replace("\xad", "−").replace("·", "・")
    return re.sub(r"\s+", "", s)


def _strip_footer(t, i):
    """每页只去掉它自己的页脚"页号/总页数"（最后一次出现），不碰正文里碰巧带 /总页数 的数。"""
    f = f"{i + 1}/{NP}"
    k = t.rfind(f)
    return t[:k] + t[k + len(f):] if k >= 0 else t


pages = [_strip_footer(norm(p.get_text()), i) for i, p in enumerate(doc)]
T = "".join(pages)
if "--selftest" in sys.argv:                                         # 自测：故意在抽出的文字里把一个“不过”改成“不”，应该报错
    k = T.find("不过")
    T = T[:k] + "不" + T[k + 2:]

cells, paras = [], []
for ln in md.splitlines():
    if not ln.strip():
        continue
    if ln.startswith("|"):
        if not ln.startswith("|---"):
            cells += [c.strip() for c in ln.strip("|").split("|") if c.strip()]
        continue
    t = ln
    if t.startswith("!["):
        t = re.match(r"!\[(.*)\]", t).group(1)
    t = re.sub(r"^#+ ", "", t)
    t = re.sub(r"^\s*- ", "", t)
    t = re.sub(r"^\d+\. ", "", t)
    t = re.sub(r"\*(.+?)\*", r"\1", t.replace("**", ""))
    if norm(t):
        paras.append(t)

# md 全文（跟 PDF 同样的处理：去掉表格竖线、图片路径），用来数次数
md_txt = "\n".join(l for l in md.splitlines() if not l.startswith("|---"))     # 表格分隔行不算
md_txt = re.sub(r"!\[(.*?)\]\(.*?\)", r"\1", md_txt).replace("|", " ")
M = norm(re.sub(r"^\s*- |^#+ |^\d+\. ", "", md_txt, flags=re.M))

bad1 = []
for c, k in Counter(norm(c) for c in cells).items():
    nm, nt = M.count(c), T.count(c)
    if nt < nm:
        bad1.append((c, nm, nt))

bad2, pos = [], 0
for c in cells:
    i = T.find(norm(c), pos)
    if i < 0:
        bad2.append(c)
    else:
        pos = i + len(norm(c))

bad3 = [p for p in paras if norm(p) not in T]

print("页数", NP, "图", sum(len(p.get_images()) for p in doc), "| 格子", len(cells), "| 次数不够", len(bad1), "| 顺序找不到", len(bad2), "| 段落", len(paras), "对不上", len(bad3))
for c, nm, nt in bad1[:20]:
    print("  次数：", c[:60], "md", nm, "PDF", nt)
for c in bad2[:20]:
    print("  顺序：", c[:60])
for p in bad3[:20]:
    print("  段落：", norm(p)[:60])
sys.exit(1 if (bad1 or bad3) else 0)                                 # 顺序找不到的只报、要人看（表格抽文字的顺序不保证）
