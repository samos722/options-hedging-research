# Tables, the engine reconciliation of the uniform band, and results.md, in bp of book notional.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from band59 import GROUPS, MONTHS, NAMES, OUT, PERIOD, N, inputs, setup  # noqa: E402

sys.path.insert(0, str(HERE.parent / "20261126_cn_tail_protection"))
from check52 import engine  # noqa: E402
from replay30 import END, STAGGER_CLIP, WED, rule  # noqa: E402

YEARS = np.array(MONTHS) // 100
SPANS = {"train": (2013, 2020), "holdout": (2021, 2025), "all": (2013, 2025)}
SAMPLE = [201303, 201406, 201509, 201612, 201702, 201805, 201908, 202011, 202101, 202204, 202307, 202410, 202503]
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
TITLE = dict(train="训练期", holdout="留出期", all="全样本")


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def tail(x):
    x = np.sort(x.ravel())
    return x[: len(x) // 20].mean()


def reconcile():
    p, market, models, state = setup()
    worst = 0.0
    for m in SAMPLE:
        z, premium, flags, common = inputs(p, market, models, state, m)
        a = [common[0], common[1], common[2], common[3], common[4], common[5], common[6], common[8], common[9], premium, common[10],
             z.p.dates[z.ii].dayofweek.to_numpy().astype(np.int64), common[11]]
        with np.load(OUT / f"{m}.npz") as mine:
            for g in GROUPS:
                ref = (engine(*a, np.array(rule(STAGGER_CLIP, WED | END, period=PERIOD[g]), dtype=float)) * N)[z.books[g]].sum(axis=1)
                worst = max(worst, np.abs(mine[g][:, 0, :4] - ref).max())
    return worst


def tables():
    rows, ratios = [], []
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d, pr, r = [], [], [], []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as a:
                x.append(a[g])
                d.append(a[g + "_daily"])
                pr.append(a[g + "_premium"])
                r.append(a[g + "_ratio"])
        x, d, pr, r = np.stack(x), np.stack(d), np.stack(pr), np.stack(r).mean(axis=0)
        ratios.append(dict(group=g, cost_multiple=r[0], width_multiple=r[1], width_p10=r[2], width_p90=r[3]))
        daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
        net = (pr[:, :, None] + x[..., 3] - x[..., 2] - x[..., 0] - x[..., 1]) / unit
        gain = net - daily[:, :, None]
        saved = ((d[..., 0] + d[..., 1])[:, :, None] - (x[..., 0] + x[..., 1])) / unit
        for span, (lo, hi) in SPANS.items():
            keep = (YEARS >= lo) & (YEARS <= hi)
            for j, name in enumerate(NAMES):
                passed = sum(int(net[YEARS == y, :, j].mean() >= daily[YEARS == y].mean() and tail(net[YEARS == y, :, j]) > tail(daily[YEARS == y])) for y in range(lo, hi + 1))
                rows.append(dict(group=g, span=span, setting=name, gain=gain[keep, :, j].mean(), saved=saved[keep, :, j].mean(), paired_es=tail(gain[keep, :, j]), years_passed=passed,
                                 orders_per_stock=x[keep, :, j, -2].mean() / GROUPS[g]))
    return pd.DataFrame(rows), pd.DataFrame(ratios)


def better(a, b):
    """The registered meaning of 'a is better than b', per portfolio."""
    dg, de = a.gain - b.gain, a.paired_es - b.paired_es
    return ((dg >= -1) & (de >= 2)) | ((dg >= 2) & (de >= -2))


def main():
    t, ratios = tables()
    gap = reconcile()
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    ratios.to_csv(HERE / "multiples.csv", index=False, float_format="%.4f")
    (HERE / "reconciliation.txt").write_text(f"{gap:.3e}\n")
    cell = {(s, n): t[(t.span == s) & (t.setting == n)].set_index("group").reindex(list(GROUPS)) for s in SPANS for n in NAMES}
    wins = {s: (int(better(cell[(s, "C")], cell[(s, "U")]).sum()), int(better(cell[(s, "U")], cell[(s, "C")]).sum()), int(better(cell[(s, "C")], cell[(s, "A")]).sum()),
                int(better(cell[(s, "A")], cell[(s, "U")]).sum())) for s in SPANS}
    r = ratios.set_index("group")
    out = []
    w = out.append
    w("# 59 · 带宽按每只股票自己的交易成本定\n")
    w("## 结论\n")
    verdict = ("按个股成本定带宽有用" if wins["train"][0] >= 7 and wins["holdout"][0] >= 7 else "样本内有用、样本外没有守住" if wins["train"][0] >= 7 else "这种定制没有用")
    w(f"- **按事前写定的规则：{verdict}。** 个股成本带（C）比统一带（U）“更好”的组数，训练期 {wins['train'][0]} 组，留出期 {wins['holdout'][0]} 组；反过来 U 比 C 更好的，训练期 {wins['train'][1]} 组，留出期 {wins['holdout'][1]} 组。")
    for s in ("train", "holdout"):
        dg, de, ds = (cell[(s, "C")][k] - cell[(s, "U")][k] for k in ("gain", "paired_es", "saved"))
        w(f"- **{TITLE[s]}，C 减 U：** 平均净增 {f(dg.min())} 到 {f(dg.max())} bp（十组平均 {f(dg.mean(), 2)}），节费 {f(ds.min())} 到 {f(ds.max())} bp，同账差额最差 5% {f(de.min())} 到 {f(de.max())} bp（十组平均 {f(de.mean(), 2)}）。")
    w(f"- **各组的带宽确实不同，但差别不大。** 成本倍数从{CN[r.cost_multiple.idxmin()]}的 {r.cost_multiple.min():.2f} 到{CN[r.cost_multiple.idxmax()]}的 {r.cost_multiple.max():.2f}；"
      f"因为是立方根关系，带宽倍数只有 {r.width_multiple.min():.2f} 到 {r.width_multiple.max():.2f}。")
    w(f"- **按个股分配与整本同一倍数（A）相比：** C 比 A 更好的，训练期 {wins['train'][2]} 组，留出期 {wins['holdout'][2]} 组。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp。底层与 52 号相同，保护是周三和每周最后一个交易日各查一次带。每组 77,000 本；训练期为起息年 2013–2020，留出期 2021–2025。\n")
    w("## 各组的成本和带宽倍数\n")
    w("起息日、各组账本成分股的平均。\n")
    w("| 组合 | 成本倍数 | 带宽倍数 | 带宽倍数的 10% 分位 | 90% 分位 |")
    w("|---|---:|---:|---:|---:|")
    for g, row in r.iterrows():
        w(f"| {CN[g]} | {row.cost_multiple:.2f} | {row.width_multiple:.3f} | {row.width_p10:.3f} | {row.width_p90:.3f} |")
    for s in SPANS:
        w(f"\n## {TITLE[s]}\n")
        w("| 组合 | 净增：U | C | A | 最差 5%：U | C | A | 节费：U | C | 过关年数：U | C |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for g in GROUPS:
            u, c, a = (cell[(s, n)].loc[g] for n in NAMES)
            w(f"| {CN[g]} | {f(u.gain)} | {f(c.gain)} | {f(a.gain)} | {f(u.paired_es)} | {f(c.paired_es)} | {f(a.paired_es)} | {f(u.saved)} | {f(c.saved)} | {int(u.years_passed)} | {int(c.years_passed)} |")
    al = {n: cell[("all", n)] for n in NAMES}
    w("\n## 事前预期对照\n")
    w(f"- **成本倍数高成交额不到 1.2、低成交额 1.5 到 3：** 高成交额 {r.cost_multiple['large']:.2f}，低成交额 {r.cost_multiple['small']:.2f}。")
    ds, de, dg = al["C"].saved - al["U"].saved, al["C"].paired_es - al["U"].paired_es, al["C"].gain - al["U"].gain
    w(f"- **C 的节费多 0.5 到 2 bp，尾部变差 0 到 5 bp：** 全样本节费多 {f(ds.min(), 2)} 到 {f(ds.max(), 2)} bp，同账最差 5% 的变化 {f(de.min())} 到 {f(de.max())} bp。")
    w(f"- **平均净增的变化在 ±3 bp 以内：** 全样本 {f(dg.min(), 2)} 到 {f(dg.max(), 2)} bp。")
    da = (al["C"].gain - al["A"].gain).abs()
    w(f"- **C 与 A 的差别小于 1 bp：** 全样本净增相差最大 {da.max():.2f} bp。\n")
    w("## 对账\n")
    w(f"U 与 32 号的逐股引擎比较，十组、每个起息年抽一个月共 13 个月，费税、冲击、融资、股票损益四项最大相差 {gap:.1e} 元。C 和 A 用同一段回放代码，只换了输入的带宽。\n")
    w("## 局限\n")
    w("只改了带宽里的成本一项，参考订单的大小是事前定的 0.05 Delta。带宽与成本是立方根关系，各组带宽最多只差一成多。只含深市名册，没有显著性检验。\n")
    w("[各组各设置](metrics.csv) · [倍数](multiples.csv)\n")
    w("在仓库研究环境依次运行本目录 band59.py、report59.py。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    for s in SPANS:
        print(s, "C-U gain", (cell[(s, "C")].gain - cell[(s, "U")].gain).round(2).to_dict())
        print(s, "C-U es", (cell[(s, "C")].paired_es - cell[(s, "U")].paired_es).round(1).to_dict())
    print(wins, gap)
    print(ratios.round(3).to_string())


if __name__ == "__main__":
    main()
