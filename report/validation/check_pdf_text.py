"""PDF 文字核对：md 里每个表格格子、每段（去掉 markdown 记号）都要在 PDF 抽出的文字里出现（PyMuPDF Story 在窄格子里折行会丢字）。
    <有 PyMuPDF 的 python> report/check_pdf_text.py <md> <pdf>
（11-22 从 scratchpad 挪到这里：机器重启会清掉 scratchpad。）
"""
import re
import sys

import pymupdf

md, pdf = sys.argv[1], sys.argv[2]
doc = pymupdf.open(pdf)
norm = lambda t: re.sub(r"\s+", "", t.replace("\xad", "-").replace("\xa0", " ").replace("−", "-").replace("·", "").replace("・", ""))
T = norm("".join(re.sub(r"\n\d+ / \d+\n", "\n", pg.get_text()) for pg in doc))
T2 = re.sub(r"\d+/\d+", "", T)                                 # 页脚"2 / 5"可能落在段落中间


def clean(t):
    t = t.replace("**", "").replace("`", "")
    if t.count("*") % 2 == 0:                                   # 成对的 * 是 markdown 斜体；单个的 *（比如"13–15*"）是正文，留着
        t = t.replace("*", "")
    t = re.sub(r"!\[(.*)\]\(.*\)", r"\1", t)
    t = re.sub(r"^#+ |^- |^\d+\. ", "", t.strip())
    return norm(t)


miss = []
for ln in open(md).read().splitlines():
    if not ln.strip() or re.fullmatch(r"\|?[-| ]+\|?", ln.strip()):
        continue
    for c in (ln.strip().strip("|").split("|") if ln.startswith("|") else [ln]):
        c2 = clean(c)
        if c2 and c2 not in T and c2 not in T2:
            miss.append(c.strip()[:80])
print("缺的", len(miss))
for m in miss:
    print("  ", m)
