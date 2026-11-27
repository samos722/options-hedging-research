# Tables and results.md for the three implications, in bp of book notional.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from low61 import GROUPS, MONTHS, NAMES, OUT, ROOT  # noqa: E402

BEFORE = ROOT / "outputs" / "20261126_cn_gamma_checks"
ALL = ["W1", "X25", "X50", "R50", "X75", "W2", "T2", "TX50"]
YEARS = np.array(MONTHS) // 100
SPANS = {"train": (2013, 2020), "holdout": (2021, 2025), "all": (2013, 2025)}
CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
TITLE = dict(train="训练期", holdout="留出期", all="全样本")


def f(x, d=1):
    return f"{x:+.{d}f}".replace("-", "−")


def tail(x):
    x = np.sort(x.ravel())
    return x[: len(x) // 20].mean()


def tables():
    rows = []
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d, pr = [], [], []
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as a, np.load(BEFORE / f"{m}.npz") as b:
                old, new = b[g], a[g]
                book = dict(W1=old[:, 0], W2=old[:, 1], X50=old[:, 3], **{n: new[:, j] for j, n in enumerate(NAMES)})
                x.append(np.stack([book[n] for n in ALL], axis=1))
                d.append(b[g + "_daily"])
                pr.append(b[g + "_premium"])
        x, d, pr = np.stack(x), np.stack(d), np.stack(pr)
        daily = (pr + d[..., 3] - d[..., 2] - d[..., 0] - d[..., 1]) / unit
        net = (pr[:, :, None] + x[..., 3] - x[..., 2] - x[..., 0] - x[..., 1]) / unit
        gain = net - daily[:, :, None]
        for span, (lo, hi) in SPANS.items():
            keep = (YEARS >= lo) & (YEARS <= hi)
            for j, name in enumerate(ALL):
                passed = sum(int(net[YEARS == y, :, j].mean() >= daily[YEARS == y].mean() and tail(net[YEARS == y, :, j]) > tail(daily[YEARS == y])) for y in range(lo, hi + 1))
                rows.append(dict(group=g, span=span, setting=name, gain=gain[keep, :, j].mean(), paired_es=tail(gain[keep, :, j]), years_passed=passed,
                                 orders_per_stock=x[keep, :, j, -2].mean() / GROUPS[g]))
    return pd.DataFrame(rows)


def better(a, b):
    dg, de = a.gain - b.gain, a.paired_es - b.paired_es
    return ((dg >= -1) & (de >= 2)) | ((dg >= 2) & (de >= -2))


def main():
    t = tables()
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    cell = {(s, n): t[(t.span == s) & (t.setting == n)].set_index("group").reindex(list(GROUPS)) for s in SPANS for n in ALL}
    one = {s: (int(better(cell[(s, "X50")], cell[(s, "R50")]).sum()), int(better(cell[(s, "R50")], cell[(s, "X50")]).sum())) for s in SPANS}
    three = {s: int((better(cell[(s, "TX50")], cell[(s, "W1")]) & (cell[(s, "TX50")].gain > cell[(s, "T2")].gain)).sum()) for s in SPANS}
    mean = {n: cell[("all", n)][["gain", "paired_es"]].mean() for n in ALL}
    ladder = ["W1", "X25", "X50", "X75", "W2"]
    es = [mean[n].paired_es for n in ladder]
    monotone = all(b > a for a, b in zip(es, es[1:]))
    two = monotone and mean["X50"].gain - mean["W1"].gain >= -1
    ok1, ok3 = one["train"][0] >= 7 and one["holdout"][0] >= 7, three["train"] >= 7 and three["holdout"] >= 7
    out = []
    w = out.append
    w("# 61 · 周三只查低偏差速度的股票：单独验证\n")
    w("## 结论\n")
    w(f"- **三个推论里成立 {int(ok1) + int(two) + int(ok3)} 个。** " + ("三条都成立，这条规则站得住。" if ok1 and two and ok3 else "按事前的约定，不能说这条规则已经站得住。"))
    w(f"- **推论一，选对了股票：{'成立' if ok1 else '不成立'}。** 按偏差速度选低的一半（X50）比随机选一半（R50）“更好”的，训练期 {one['train'][0]} 组，留出期 {one['holdout'][0]} 组；反过来 R50 更好的是 {one['train'][1]} 组和 {one['holdout'][1]} 组。"
      f"全样本十组平均，X50 的净增 {f(mean['X50'].gain)}、同账差额最差 5% {f(mean['X50'].paired_es)} bp，R50 是 {f(mean['R50'].gain)}、{f(mean['R50'].paired_es)} bp。")
    w(f"- **推论二，剂量关系：{'成立' if two else '不成立'}。** 全样本十组平均，按 W1、最低四分之一、最低一半、最低四分之三、W2 的顺序，同账最差 5% 是 {'、'.join(f(v) for v in es)} bp，"
      f"净增是 {'、'.join(f(mean[n].gain) for n in ladder)} bp。")
    w(f"- **推论三，换成周四：{'成立' if ok3 else '不成立'}。** 周四只查低的一半（TX50）比 W1 更好且净增高于周四全查的，训练期 {three['train']} 组，留出期 {three['holdout']} 组。"
      f"全样本十组平均，TX50 是 {f(mean['TX50'].gain)}、{f(mean['TX50'].paired_es)} bp，周四全查是 {f(mean['T2'].gain)}、{f(mean['T2'].paired_es)} bp。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp，每格是“平均净增 / 同账差额最差 5%”。底层、带宽、周末检查与 [60 号](../20261126_cn_gamma_checks/results.md) 相同。"
      "没有新数据：X50 的成绩在登记前已经知道，这里检验的是另外三个推论。训练期为起息年 2013–2020，留出期 2021–2025。\n")
    for s in SPANS:
        w(f"## {TITLE[s]}\n")
        w("| 组合 | W1 | 最低四分之一 | 最低一半 | 随机一半 | 最低四分之三 | W2 | 周四全查 | 周四最低一半 |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for g in GROUPS:
            w(f"| {CN[g]} | " + " | ".join(f"{f(cell[(s, n)].gain[g])} / {f(cell[(s, n)].paired_es[g])}" for n in ALL) + " |")
        w("| 十组平均 | " + " | ".join(f"{f(cell[(s, n)].gain.mean())} / {f(cell[(s, n)].paired_es.mean())}" for n in ALL) + " |\n")
    w("## 局限\n")
    w("股票和时期与 60 号相同，不是独立样本。随机对照只用了一个种子。只含深市名册，没有显著性检验。\n")
    w("[各组各设置](metrics.csv)\n")
    w("在仓库研究环境依次运行本目录 low61.py、report61.py。需要 60 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    for s in SPANS:
        print(s, {n: (round(cell[(s, n)].gain.mean(), 1), round(cell[(s, n)].paired_es.mean(), 1)) for n in ALL})
    print(one, three, monotone, two)
    print((cell[("all", "X50")].gain - cell[("all", "R50")].gain).round(1).to_dict(), (cell[("all", "X50")].paired_es - cell[("all", "R50")].paired_es).round(1).to_dict())


if __name__ == "__main__":
    main()
