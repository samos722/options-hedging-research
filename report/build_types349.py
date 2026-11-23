# -*- coding: utf-8 -*-
"""分类账报告：docs/分类账_推荐规则报告.src.md（含 {{FOUR:类型:规则}} 等占位）→ docs/分类账_推荐规则报告.md（表格从第 349 步的 csv 生成，避免手抄）→ PDF。
    S122_MODEL=lv S122_CAP=1 S178_SPREAD=0 /Users/yrx/opt/anaconda3/bin/python report/build_types349.py md      （生成 md）
    <有 PyMuPDF 的 Python 3.11> report/build_types349.py pdf                                                          （排 PDF）
占位：{{FOUR:t:r}} 四段表；{{YEAR:t:r}} 按起息年份表；{{TAIL:t:r}} 尾部拆解表；{{CAND:t}} 候选规则表；{{PICKS}} 开头总表。
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "分类账_推荐规则报告.src.md"
MD = ROOT / "docs" / "分类账_推荐规则报告.md"
FIG = ROOT / "outputs" / "report_etf236"
PDF = FIG / "call_分类账_推荐规则报告.pdf"
PN = {"h1617": "2016–2017", "early": "2018–2020", "late": "2021 年以后", "h1315": "2013–2015"}
ORDER = ("h1617", "early", "late", "h1315")
RN = {"final": "最后的规则", "E20": "G h₀×0.5 + 每 20 天 + 末日 0.075", "G025": "单独的 G h₀×0.25", "band": "只在末日查 0.05 带",
      "N5": "每 5 天 + 末日 0.05", "N7": "每 7 天 + 末日 0.05", "daily": "每日对冲"}


def f1(x, sign=True):
    s = f"{x:+.1f}" if sign else f"{x:.1f}"
    return s.replace("-", "−")


def pc(x):
    return f"{x * 100:.0f}%".replace("-", "−")


def pct(x):
    return f"{x * 100:.0f}%"


def md():
    import pandas as pd
    S = pd.read_csv(FIG / "types349_table.csv")
    PK = pd.read_csv(FIG / "types349_picks.csv")
    Y = pd.read_csv(FIG / "types349_byyear.csv")
    T = pd.read_csv(FIG / "types349_tail.csv")
    sys.path.insert(0, str(ROOT / "report")); sys.path.insert(0, str(ROOT))
    import book_types349 as T349
    from src import final_book315 as F315
    B = F315._budgets()

    def row(t, r):
        x = S[(S.type == t) & (S.rule == r)]
        assert len(x) == 1, (t, r)
        return x.iloc[0]

    def four(t, r):
        x = row(t, r)
        out = ["| 起息 | 平均 | 尾部平均 | 去掉大行情：平均 | 去掉大行情：尾部平均 | 额度 | 一年调几次 | 这一段 |", "|---|---|---|---|---|---|---|---|"]
        for p in ORDER:
            okm = x[f"{p}_mean"] >= 0 and x[f"{p}_cv"] >= -B[p]
            okx = p == "h1617" or (x[f"{p}_mx"] >= 0 and x[f"{p}_cvx"] >= -B[p])
            mx = "（同左）" if p == "h1617" else f1(x[f"{p}_mx"])
            cvx = "（同左）" if p == "h1617" else f1(x[f"{p}_cvx"])
            out.append(f"| {PN[p]} | {f1(x[f'{p}_mean'])} | {f1(x[f'{p}_cv'])} | {mx} | {cvx} | {B[p]:.1f} | {x[f'{p}_tr']:.0f} | {'过' if okm and okx else '不过'} |")
        return "\n".join(out)

    def year(t, r):
        x = Y[(Y.type == t) & (Y.rule == r)].sort_values("year")
        out = ["| 起息年份 | 批数 | 平均 | 尾部平均 | 去掉大行情的尾部平均 | d < 0 / d < −额度 的账 | 最差一批的平均 | 那段额度 |", "|---|---|---|---|---|---|---|---|"]
        for q in x.itertuples():
            if q.year == 2018:                                              # 拆成两张表（2013–2017、2018 以后），排版时能分到两页，少留空白
                out += ["", out[0], out[1]]
            out.append(f"| {q.year} | {q.nbatch} | {f1(q.mean)} | {f1(q.cv)}{' ▲' if q.cv < -q.budget else ''} | {f1(q.cvx)}{' ▲' if q.cvx < -q.budget else ''} | {pct(q.neg)} / {pct(q.below)} | {f1(q.worst_batch)} | {q.budget:.1f} |")
        return "\n".join(out)

    def tail(t, r):
        x = T[(T.type == t) & (T.rule == r)]
        out = ["| 段（口径） | 尾部平均 | 最差 1% 的平均 | 最差一本 | 起息批共同部分占缺口 | 最差 5% 的账在几个起息月 | 其中最多的起息月（占比，那批平均） | 前三个月合计占 |", "|---|---|---|---|---|---|---|---|"]
        for q in x.itertuples():
            k = "" if q.part == "h1617" else ("（含大行情）" if q.kind == "含大行情" else "（去掉大行情）")
            top1 = q.top3.split(" / ")[0].replace("，批平均 ", ", ").replace("（", " (").replace("）", ")").replace(", -0)", ", 0)")
            out.append(f"| {PN[q.part]}{k} | {f1(q.cv)} | {f1(q.cv1)} | {f1(q.minbook)} | {pct(q.batch_share)} | {q.n_months} / {q.nbat} | {top1} | {pct(q.top3_share)} |")
        return "\n".join(out)

    def cand(t):
        x = S[S.type == t]
        out = ["| 规则 | 四段 + 去掉大行情都过 | 按起息月重抽：2021 年以后 / 2013–2015 | 稳过 | 两段压力行情留 20% 余量 | 选法的目标 | 一年调几次 |", "|---|---|---|---|---|---|---|"]
        for q in x.itertuples():
            st = {True: "是", False: "否"}.get(q.stable, "否")
            out.append(f"| {RN[q.rule]} | {'是' if q.pass4 else '否'} | {pct(q.late_boot)} / {pct(q.h1315_boot)} | {st} | {'是' if q.margin20 else '否'} | {q.obj:.1f} | {q.tr:.0f} |")
        return "\n".join(out)

    def picks():
        out = ["| 账的类型 | 推荐规则 | 一年调几次 | 平均：16–17 / 18–20 / 21 以后 / 13–15 | 尾部平均：21 以后 / 13–15 | 说明 |", "|---|---|---|---|---|---|"]
        for q in PK.itertuples():
            if q.pick == "daily":
                out.append(f"| {T349.TYPES[q.type]} | **每日对冲** | 约 235 | 0 | 0 | 六条都不稳过；最接近的是{RN[q.closest]} |")
            else:
                x = row(q.type, q.pick)
                note = "稳过，两段压力行情留够 20% 余量" if q.with_margin else "稳过，但没留够 20% 余量"
                out.append(f"| {T349.TYPES[q.type]} | **{RN[q.pick]}** | {x.tr:.0f} | {' / '.join(f1(x[f'{p}_mean']) for p in ORDER)} | {f1(x['late_cv'])} / {f1(x['h1315_cv'])} | {note} |")
        return "\n".join(out)

    def yearsx(types):
        """几类账（各用推荐或最接近的规则）按起息年份的尾部平均（含大行情；括号 = 去掉大行情，只在不同时写）。"""
        ts = types.split(",")
        cols = []
        for t in ts:
            q = PK[PK.type == t].iloc[0]
            r = q.pick if q.pick != "daily" else q.closest
            cols.append((t, r, Y[(Y.type == t) & (Y.rule == r)].set_index("year")))
        head = "| 起息年份 | " + " | ".join(f"{T349.TYPES[t].split('：')[-1]}<br>{RN[r]}" for t, r, _ in cols) + " | 那段额度 |"
        out = [head, "|" + "---|" * (len(cols) + 2)]
        for y in sorted(cols[0][2].index):
            if y == 2018:                                                   # 同 year()：拆成两张表
                out += ["", out[0], out[1]]
            cells = []
            for t, r, Yt in cols:
                q = Yt.loc[y]
                c = f1(q.cv) + (" ▲" if q.cv < -q.budget else "")
                if abs(q.cvx - q.cv) > 0.05:
                    c += f"<br>({f1(q.cvx)}{' ▲' if q.cvx < -q.budget else ''})"
                cells.append(c)
            out.append(f"| {y} | " + " | ".join(cells) + f" | {cols[0][2].loc[y].budget:.1f} |")
        return "\n".join(out)

    def close4(types):
        """几类不推荐的账：最接近的一条，四段的平均 / 尾部平均（括号 = 去掉大行情）。"""
        out = ["| 账 | 最接近的一条 | " + " | ".join(f"{PN[p]}：平均 / 尾部" for p in ORDER) + " |", "|" + "---|" * 6]
        for t in types.split(","):
            q = PK[PK.type == t].iloc[0]
            x = row(t, q.closest)
            cells = []
            for p in ORDER:
                c = f"{f1(x[f'{p}_mean'])} / {f1(x[f'{p}_cv'])}" + (" ▲" if x[f"{p}_cv"] < -B[p] else "")
                if p != "h1617":
                    c += f"<br>（{f1(x[f'{p}_mx'])} / {f1(x[f'{p}_cvx'])}{' ▲' if x[f'{p}_cvx'] < -B[p] else ''}）"
                cells.append(c)
            out.append(f"| {T349.TYPES[t].split('：')[-1]} | {RN[q.closest]} | " + " | ".join(cells) + " |")
        return "\n".join(out)

    def tailall():
        """各类账（推荐或最接近的规则）两段压力行情的尾部占额度、起息批共同部分、最差账分布。"""
        out = ["| 账的类型 | 规则 | 2021 年以后：尾部 ÷ 额度（去掉大行情） | 2013–2015：尾部 ÷ 额度（去掉股灾） | 起息批共同部分占缺口：21 以后 / 13–15 | 最差 5% 的账在几个起息月：21 以后 / 13–15 |", "|---|---|---|---|---|---|"]
        rows_ = sorted(PK.itertuples(), key=lambda q: q.pick == "daily")         # 先有推荐的，再推荐每日对冲的（中间断开成两张表）
        for k, q in enumerate(rows_):
            if k and q.pick == "daily" and rows_[k - 1].pick != "daily":
                out += ["", out[0], out[1]]
            r = q.pick if q.pick != "daily" else q.closest
            x = row(q.type, r)
            tt = T[(T.type == q.type) & (T.rule == r) & (T.kind == "含大行情")].set_index("part")
            lab = RN[r] + ("" if q.pick != "daily" else "（不推荐）")
            out.append(f"| {T349.TYPES[q.type]} | {lab} | {pc(x.late_cv / B['late'])}（{pc(x.late_cvx / B['late'])}） | {pc(x.h1315_cv / B['h1315'])}（{pc(x.h1315_cvx / B['h1315'])}） | "
                       f"{pct(tt.loc['late'].batch_share)} / {pct(tt.loc['h1315'].batch_share)} | {tt.loc['late'].n_months} / 60、{tt.loc['h1315'].n_months} / 36 |")
        return "\n".join(out)

    s = SRC.read_text()
    s = re.sub(r"\{\{FOUR:(\w+):(\w+)\}\}", lambda m: four(m[1], m[2]), s)
    s = re.sub(r"\{\{YEAR:(\w+):(\w+)\}\}", lambda m: year(m[1], m[2]), s)
    s = re.sub(r"\{\{TAIL:(\w+):(\w+)\}\}", lambda m: tail(m[1], m[2]), s)
    s = re.sub(r"\{\{CAND:(\w+)\}\}", lambda m: cand(m[1]), s)
    s = re.sub(r"\{\{YEARSX:([\w,]+)\}\}", lambda m: yearsx(m[1]), s)
    s = re.sub(r"\{\{CLOSE4:([\w,]+)\}\}", lambda m: close4(m[1]), s)
    s = s.replace("{{PICKS}}", picks())
    s = s.replace("{{TAILALL}}", tailall())
    assert "{{" not in s, re.findall(r"\{\{[^}]*\}\}", s)
    MD.write_text(s)
    print("md", MD, len(s))


def pdf():
    spec = importlib.util.spec_from_file_location("b229", ROOT / "report" / "build_book229_report.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    b.SRC = MD
    b.FIG = FIG
    inl = b.inline
    b.inline = lambda t: inl(t).replace("&lt;br&gt;", "<br/>")             # 表格格子里的显式换行（避免 Story 自动折行丢字）
    th = b.to_html
    b.to_html = lambda m: re.sub(r"<p>### (.*?)</p>", r"<h3>\1</h3>", th(m)).replace('width="500"', 'width="440"')   # 三级标题；图窄一点省版面
    b.CSS += "h3 {font-size: 11.5px; font-weight: bold; margin: 9px 0 3px 0;}\n"
    b.OUT = PDF
    b.main()


if __name__ == "__main__":
    {"md": md, "pdf": pdf}[sys.argv[1]]()
