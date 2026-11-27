# Tables, the reconciliation with earlier caches, and results.md, in bp of book notional.

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gamma60 import GROUPS, MONTHS, NAMES, OUT, PERIOD, ROOT, SETTINGS  # noqa: E402

W_CACHE, U_CACHE = ROOT / "outputs" / "20261126_cn_tail_protection", ROOT / "outputs" / "20261126_cn_stock_cost_band"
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
    rows, shares, gaps = [], {}, np.zeros(2)
    for g in GROUPS:
        unit = GROUPS[g] * 300.0
        x, d, pr, sh = [], [], [], np.zeros(2)
        for m in MONTHS:
            with np.load(OUT / f"{m}.npz") as a, np.load(W_CACHE / f"{m}.npz") as b, np.load(U_CACHE / f"{m}.npz") as c:
                x.append(a[g])
                d.append(a[g + "_daily"])
                pr.append(a[g + "_premium"])
                sh += a[g + "_share"]
                gaps[0] = max(gaps[0], np.abs(a[g][:, 0, :4] - b[g][:, list(SETTINGS).index("W"), :4]).max())
                gaps[1] = max(gaps[1], np.abs(a[g][:, 1, :4] - c[g][:, 0, :4]).max())
        shares[g] = sh[0] / sh[1]
        x, d, pr = np.stack(x), np.stack(d), np.stack(pr)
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
    return pd.DataFrame(rows), pd.Series(shares), gaps


def better(a, b):
    dg, de = a.gain - b.gain, a.paired_es - b.paired_es
    return ((dg >= -1) & (de >= 2)) | ((dg >= 2) & (de >= -2))


def main():
    t, share, gaps = tables()
    cut = float(np.load(OUT / "threshold.npy"))
    t.to_csv(HERE / "metrics.csv", index=False, float_format="%.4f")
    share.rename("wednesday_share_high").rename_axis("group").to_csv(HERE / "shares.csv", float_format="%.4f")
    cell = {(s, n): t[(t.span == s) & (t.setting == n)].set_index("group").reindex(list(GROUPS)) for s in SPANS for n in NAMES}
    wins = {s: dict(g_over_w2=int(better(cell[(s, "G")], cell[(s, "W2")]).sum()), w2_over_g=int(better(cell[(s, "W2")], cell[(s, "G")]).sum()),
                    g_over_w1=int(better(cell[(s, "G")], cell[(s, "W1")]).sum()), g_tail_over_x=int(((cell[(s, "G")].paired_es - cell[(s, "X")].paired_es) >= 2).sum()),
                    x_tail_over_g=int(((cell[(s, "X")].paired_es - cell[(s, "G")].paired_es) >= 2).sum())) for s in SPANS}
    verdict = ("按 Gamma 定次数有用，可以替代 W2" if wins["train"]["g_over_w2"] >= 7 and wins["holdout"]["g_over_w2"] >= 7
               else "样本内有用、样本外没有守住" if wins["train"]["g_over_w2"] >= 7 else "这种定制没有用")
    out = []
    w = out.append
    w("# 60 · 每周查几次按每只股票的 Gamma 定\n")
    w("## 结论\n")
    w(f"- **按事前写定的规则：{verdict}。** G 比 W2“更好”的组数，训练期 {wins['train']['g_over_w2']} 组，留出期 {wins['holdout']['g_over_w2']} 组；反过来 W2 比 G 更好的，训练期 {wins['train']['w2_over_g']} 组，留出期 {wins['holdout']['w2_over_g']} 组。")
    for s in ("train", "holdout"):
        a = {n: cell[(s, n)] for n in NAMES}
        w(f"- **{TITLE[s]}，十组平均：** 净增 W1 {f(a['W1'].gain.mean())}、G {f(a['G'].gain.mean())}、X {f(a['X'].gain.mean())}、W2 {f(a['W2'].gain.mean())} bp；"
          f"同账差额最差 5% W1 {f(a['W1'].paired_es.mean())}、G {f(a['G'].paired_es.mean())}、X {f(a['X'].paired_es.mean())}、W2 {f(a['W2'].paired_es.mean())} bp。")
    w(f"- **周三被 G 查到的股票日占比，各组在 {share.min():.0%} 到 {share.max():.0%} 之间**，最低是{CN[share.idxmin()]}，最高是{CN[share.idxmax()]}。门槛是 {cut:.3e}。")
    w(f"- **查对了股票吗：** G 的同账最差 5% 比 X 好 2 bp 以上的，训练期 {wins['train']['g_tail_over_x']} 组，留出期 {wins['holdout']['g_tail_over_x']} 组；X 比 G 好 2 bp 以上的，训练期 {wins['train']['x_tail_over_g']} 组，留出期 {wins['holdout']['x_tail_over_g']} 组。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp。W1 是只在周末查，W2 是周三和周末都查，G 是周三只查偏差速度高于门槛的股票，X 是周三只查其余的股票。每组 77,000 本；训练期为起息年 2013–2020，留出期 2021–2025。\n")
    w("## 周三被查到的占比\n")
    w("| " + " | ".join(CN[g] for g in GROUPS) + " |")
    w("|" + "---:|" * len(GROUPS))
    w("| " + " | ".join(f"{share[g]:.0%}" for g in GROUPS) + " |")
    for s in SPANS:
        w(f"\n## {TITLE[s]}\n")
        w("| 组合 | 净增：W1 | G | X | W2 | 最差 5%：W1 | G | X | W2 | 过关年数：W1 | G | W2 |")
        w("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for g in GROUPS:
            a = {n: cell[(s, n)].loc[g] for n in NAMES}
            w(f"| {CN[g]} | " + " | ".join(f(a[n].gain) for n in ("W1", "G", "X", "W2")) + " | " + " | ".join(f(a[n].paired_es) for n in ("W1", "G", "X", "W2"))
              + f" | {int(a['W1'].years_passed)} | {int(a['G'].years_passed)} | {int(a['W2'].years_passed)} |")
    al = {n: cell[("all", n)] for n in NAMES}
    between = int((((al["G"].gain - al["W1"].gain) * (al["G"].gain - al["W2"].gain) <= 0) & ((al["G"].paired_es - al["W1"].paired_es) * (al["G"].paired_es - al["W2"].paired_es) <= 0)).sum())
    w("\n## 事前预期对照\n")
    w(f"- **高波动组周三被查到的占比高于六成、低波动组低于四成：** 高波动 {share['highvol']:.0%}，低波动 {share['lowvol']:.0%}。")
    w(f"- **G 的净增和尾部都落在 W1 和 W2 之间：** 全样本 {between} 组成立。")
    w(f"- **G 比 W2 更好的组不到七组：** 训练期 {wins['train']['g_over_w2']} 组，留出期 {wins['holdout']['g_over_w2']} 组。**G 的尾部比 X 好 2 bp 以上的至少六组：** 训练期 {wins['train']['g_tail_over_x']} 组，留出期 {wins['holdout']['g_tail_over_x']} 组。\n")
    w("## 对账\n")
    w(f"W1 与 52 号缓存里的 W 逐本比较，最大相差 {gaps[0]:.1e} 元；W2 与 59 号缓存里的 U 逐本比较，最大相差 {gaps[1]:.1e} 元。十组各 77,000 本。G 和 X 用同一段回放代码，只是把周三不该查的股票的带宽设成不会触发。\n")
    w("## 局限\n")
    w("门槛只试了中位数这一个。只含深市名册，没有显著性检验。\n")
    w("[各组各设置](metrics.csv) · [周三占比](shares.csv)\n")
    w("在仓库研究环境依次运行本目录 gamma60.py、report60.py。需要 52 和 59 号的本地缓存。")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    pd.set_option("display.width", 220)
    for s in SPANS:
        print(s)
        print(pd.DataFrame({n + "_gain": cell[(s, n)].gain for n in NAMES}).round(1).join(pd.DataFrame({n + "_es": cell[(s, n)].paired_es for n in NAMES}).round(1)).to_string())
    print(wins, gaps, cut)
    print(share.round(3).to_dict())


if __name__ == "__main__":
    main()
