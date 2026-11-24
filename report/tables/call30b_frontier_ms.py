"""call 每 30 分钟版报告（build_call30b.py）附录的均值–标准差前沿：用 report/report30_figs.py 的 fig_frontier，组换成正文的 711 只 1 月起息。
    <venv311>/bin/python -m report.call30b_frontier_ms   → outputs/report_call30/figs/frontier_ms.png
"""
import shutil
import sys
from pathlib import Path

sys.argv = [sys.argv[0], "call"]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report30_figs as R                                                   # noqa: E402

R._font()
R.fig_frontier(group="711 1 月起息", fname="frontier_711jan.png", xlim=(660, 960), ylim=(-215, 60))
out = R.ROOT / "outputs" / "report_call30" / "figs" / "frontier_ms.png"
shutil.copyfile(R.FIG / "frontier_711jan.png", out)
print("ok", out)
