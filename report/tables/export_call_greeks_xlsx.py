"""把卖出 call 用的 greeks 表（data/tables/call_bs.npz）导出成 Excel，方便直接看。

python -m report.export_call_greeks_xlsx
每个 greek × 每个 vol 档一张表：行 = S/K（0.50–1.60，每 1%），列 = 已过交易日（0–251），数值直接取表里的格点，不插值。
"""
from pathlib import Path

import numpy as np
import xlsxwriter

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data" / "tables" / "call_bs.npz"
OUT = ROOT / "outputs" / "report_call" / "call_greeks_table.xlsx"

z = np.load(SRC)
vols, days, xs = z["vols"], z["days"], z["xs"]
rows = np.where((xs >= 0.5 - 1e-9) & (xs <= 1.6 + 1e-9) & (np.isclose(np.round(xs * 100) / 100, xs)))[0]   # 每 1% 一行
GREEKS = [("delta", "delta", 1.0, "0.0000"), ("gamma", "gamma", 1.0, "0.000"),
          ("vega", "vega（每 1 个 vol 点）", 0.01, "0.00000"), ("value", "价值（权利金）", 1.0, "0.0000")]

wb = xlsxwriter.Workbook(OUT)
base = {"font_name": "Arial", "font_size": 10}
f_txt = wb.add_format(base)
f_bold = wb.add_format({**base, "bold": True})
f_title = wb.add_format({**base, "bold": True, "font_size": 12})
f_head = wb.add_format({**base, "bold": True, "bg_color": "#1F3A5F", "font_color": "#FFFFFF", "align": "center"})
f_tau = wb.add_format({**base, "italic": True, "font_color": "#555555", "num_format": "0.000", "align": "center"})
f_x = wb.add_format({**base, "bold": True, "num_format": "0.00", "bg_color": "#EEF2F7"})
f_atm = wb.add_format({**base, "bold": True, "num_format": "0.00", "bg_color": "#FFE9C7"})
f_wrap = wb.add_format({**base, "text_wrap": True, "valign": "top"})

# 说明页
ws = wb.add_worksheet("说明")
ws.set_column(0, 0, 18, f_txt)
ws.set_column(1, 1, 110, f_wrap)
ws.write(0, 0, "卖出个股 call 的 greeks 表", f_title)
info = [
    ("来源", f"{SRC.relative_to(ROOT)}，由 src/pricing.py 的 build_call_table() 生成；回测（src/backtest.py 的 option_path）用的是同一个 Black–Scholes 公式。"),
    ("合约", "一年期欧式 call，行权价 K = 期初价（平值），名义本金 = 1；r = 2%，q = 0 固定，参数里只有 vol 逐日更新（带教：'参数的话只需要更新vol'）。"),
    ("vol 档", "、".join(f"{v:.0%}" for v in vols) + "。每档一张表，表名如 delta_40%。回测查表时在相邻两档之间按 vol 线性插值。"),
    ("行：S/K", "0.50 到 1.60，每 1% 一行（表里实际存的是 0.10–1.60 每 0.25%、1.60–3.00 每 1%，这里只导出常用区间）。回测查表时在相邻两个价格格点之间线性插值。"),
    ("列：已过交易日", "0 = 起息当天，251 = 到期前一天（一年 252 个交易日）。第 2 行是剩余年数 τ = 1 − 已过交易日 / 252。"),
    ("delta", "∂V/∂(S/K)：每份名义本金要持有的股数 = delta × 名义本金 ÷ K。例：delta 0.60、300 万、K = 50 元 → 3.6 万股。卖方的对冲是买入这么多股票。"),
    ("gamma", "∂²V/∂(S/K)²。"),
    ("vega", "vol 每变 1 个百分点（例如 40% → 41%）价值变多少，单位是名义本金。例：0.004 = 名义本金的 0.4%。"),
    ("价值", "call 的价值（权利金），单位是名义本金。例：0.17 = 名义本金的 17%。"),
    ("theta", "表里没有单独存 theta。回测里 theta = 明天、同一价格、同一 vol 的价值 − 今天的价值。"),
    ("颜色", "S/K = 1.00（平值）那一行的行标签标成橙色。"),
]
for i, (k, v) in enumerate(info, start=2):
    ws.write(i, 0, k, f_bold)
    ws.write(i, 1, v, f_wrap)
    ws.set_row(i, 30)

for key, lab, scale, numfmt in GREEKS:
    f_num = wb.add_format({**base, "num_format": numfmt})
    for vi, v in enumerate(vols):
        sh = wb.add_worksheet(f"{key}_{v:.0%}")
        sh.write(0, 0, f"{lab}，vol {v:.0%}", f_bold)
        for j, d in enumerate(days):
            sh.write(0, j + 1, int(d), f_head)
            sh.write(1, j + 1, 1 - d / 252, f_tau)
        sh.write(1, 0, "S/K ＼ 剩余年数 τ", f_tau)
        a = z[key][vi]                                   # (n_day, n_x)
        for r, xi in enumerate(rows):
            x = float(xs[xi])
            sh.write(r + 2, 0, x, f_atm if abs(x - 1.0) < 1e-9 else f_x)
            sh.write_row(r + 2, 1, [float(a[d, xi]) * scale for d in range(len(days))], f_num)
        sh.set_column(0, 0, 18)
        sh.set_column(1, len(days), 8)
        sh.freeze_panes(2, 1)
wb.close()
print(OUT, f"{OUT.stat().st_size / 1e6:.1f} MB", "sheets:", 1 + len(GREEKS) * len(vols), "rows:", len(rows), "cols:", len(days))
