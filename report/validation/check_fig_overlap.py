"""图的文字核对：跑一个画图脚本（它的 main() 里 savefig），查每个子图里文字有没有互相重叠、出子图框，图例和总标题在不在图里。
    /Users/yrx/opt/anaconda3/bin/python -m report.check_fig_overlap report/book312_figs.py
（11-22 从 scratchpad 挪到这里：机器重启会清掉 scratchpad。）
"""
import importlib.util
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

spec = importlib.util.spec_from_file_location("f", sys.argv[1])
f = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f)
saved = {}
orig = plt.Figure.savefig


def grab(self, *a, **k):
    saved["fig"] = self
    return orig(self, *a, **k)


plt.Figure.savefig = grab
f.main()
fig = saved["fig"]
fig.canvas.draw()
r = fig.canvas.get_renderer()
fb = fig.bbox
tot = 0
for ax in fig.axes:
    txt = [t for t in ax.texts if t.get_visible() and t.get_text()]
    bb = [t.get_window_extent(r) for t in txt]
    pairs = [(txt[i].get_text(), txt[j].get_text()) for i in range(len(bb)) for j in range(i + 1, len(bb)) if bb[i].overlaps(bb[j])]
    out = [t.get_text() for t, b in zip(txt, bb) if not ax.bbox.contains(b.x0, b.y0) or not ax.bbox.contains(b.x1, b.y1)]
    tot += len(pairs) + len(out)
    print(ax.get_title(), "重叠", pairs, "出框", out)
for lg in fig.legends:
    b = lg.get_window_extent(r)
    inside = fb.x0 <= b.x0 and b.x1 <= fb.x1 and fb.y0 <= b.y0 and b.y1 <= fb.y1
    hit = [ax.get_title() for ax in fig.axes if ax.get_tightbbox(r).overlaps(b)]
    tot += (not inside) + len(hit)
    print("图例在图内", inside, "跟子图重叠", hit)
if fig._suptitle is not None:
    b = fig._suptitle.get_window_extent(r)
    print("总标题在图内", fb.x0 <= b.x0 and b.x1 <= fb.x1 and b.y1 <= fb.y1)
print("问题总数", tot)
