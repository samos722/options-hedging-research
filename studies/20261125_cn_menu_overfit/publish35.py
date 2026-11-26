# Write results.md from the tables of this study.

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261125_cn_stock_only_picks"))
from select32 import GROUPS, annual  # noqa: E402

CN = dict(r50="随机 50", r100="随机 100", large="高成交额 100", small="低成交额 100", highvol="高波动 100", lowvol="低波动 100", C03="工业 50", C08="信息技术 50", C02="原材料 50",
          C04="可选消费 50")
NAME = {"library": "从 497 条里逐年挑", "menu": "从 6 条里逐年挑", "fixed R20-500": "固定 R20-500，周三和周末查 0.05 带", "fixed R21-287": "固定 R21-287，15 日错峰加周末 WW 带",
        "fixed R20-504": "固定 R20-504，周末查 0.05 带", "fixed R20-545": "固定 R20-545，周末查 WW 带", "fixed R20-440": "固定 R20-440，周末 WW 加整本净额触发",
        "fixed R20-255": "固定 R20-255，每日查 0.05 带"}
ORDER = ["library", "menu", "fixed R20-500", "fixed R21-287", "fixed R20-504", "fixed R20-545", "fixed R20-440", "fixed R20-255"]


def f(x, d=2):
    return f"{x:+.{d}f}".replace("-", "−")


def main():
    s = pd.read_csv(HERE / "summary.csv", index_col=0)
    year = pd.read_csv(HERE / "passed_by_year.csv", index_col=0)
    screen = pd.read_csv(HERE / "menu_screen.csv")
    fixed = pd.read_csv(HERE / "fixed_rules.csv").set_index(["sid", "group"])
    check = pd.read_csv(HERE / "check_34.csv", header=None, index_col=0)[1]
    table, _ = annual()
    out = []
    w = out.append
    lib, menu, wed = s.loc["library"], s.loc["menu"], s.loc["fixed R20-500"]
    w("# 35 · 精简菜单有没有减少过拟合\n")
    w("## 结论\n")
    w(f"- **全库的过拟合是实打实的。** 每年只用更早的数据从 497 个无 ETF 设置里挑净增最高的一条，被挑中的规则在训练期平均净增 {lib.gain_bp + lib.shrink_bp:.1f} bp，到了下一个没见过的起息年只有 {lib.gain_bp:.1f} bp，缩水 {lib.shrink_bp:.1f} bp；"
      f"{int(lib.taking_part)} 个组年里过关 {int(lib.passed)} 个。")
    w(f"- **挑规则这一步本身在拟合噪声。** 34 号精简菜单里有五条规则，从头到尾固定一条、不看任何历史成绩，同一批 90 个组年能过 {int(s.loc['fixed R20-440'].passed)}–{int(wed.passed)} 个，都比从全库里挑的 {int(lib.passed)} 个多。")
    w(f"- **精简到 6 条之后再挑，过关数从 {int(lib.passed)} 升到 {int(menu.passed)}，缩水减半（{menu.shrink_bp:.1f} bp）。** 代价是有 {int(menu.on_daily)} 个组年训练期里没有合格规则而退回每日，测试年平均净增低 {lib.gain_bp - menu.gain_bp:.2f} bp，略超过事前写的 5 bp 线。")
    w("- **34 号的筛选表和十组入选规则我重算了一遍，完全一致。** 十组最后只用到三条规则，三组沿用每日。")
    w("- **6 条里“每日查 0.05 带”可以再删掉。** 它在 130 个组年里只过 51 个，没有一组能用。\n")
    w("[事前登记](protocol.md)。单位是整本名义的 bp：50 只的组合 1 bp 为 1.5 万元，100 只的为 3 万元。比较用的是十个组合、起息年 2017 至 2025 共 90 个组年。组年之间不独立，过关数的差别只作描述。\n")
    w("## 三种做法的样本外成绩\n")
    w("“逐年挑”指对每个起息年 Y，只用 2013 至 Y−2 年的数据，取训练期逐年全过且平均净增最高的一条，再看它在 Y 年的表现。训练期没有合格规则时沿用每日，净增和余量记 0。\n")
    w("| 做法 | 参与组年 | 过关 | 退回每日 | 测试年平均净增 | 测试年平均尾部余量 | 最差的一个尾部余量 | 训练期到测试年的缩水 | 每组用过几条规则 |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in ORDER:
        r = s.loc[k]
        shrink = f(r.shrink_bp) if pd.notna(r.shrink_bp) else "—"
        w(f"| {NAME[k]} | {int(r.taking_part)} | {int(r.passed)} | {int(r.on_daily)} | {f(r.gain_bp)} | {f(r.tail_bp)} | {f(r.worst_tail_bp)} | {shrink} | {r.rules_per_group:.1f} |")
    w("\n按起息年看过关的组合数（每年十组）：\n")
    w("| 做法 | " + " | ".join(str(y) for y in year.columns) + " |")
    w("|---|" + "---:|" * len(year.columns))
    for k in ORDER:
        w(f"| {NAME[k]} | " + " | ".join("—" if pd.isna(v) else str(int(v)) for v in year.loc[k]) + " |")
    w("\n- 从全库挑的规则 2017 年十组全部失败。那一年的规则是用 2013–2015 年的数据挑的，挑中的都是在牛市和股灾里净增最高的设置。")
    w("- 固定“周三和周末查 0.05 带”在这九年里只有 3 个组年没过。这个数字偏乐观：它失败最多的 2014 起息年不在测试窗口里，见下一节。")
    w("- 固定规则不是完全没挑过。这几条之所以在菜单里，是因为之前的研究已经看过它们的成绩。能站得住的是相对结论：五条合理的固定规则都不输给从 497 条里挑。[逐组年明细](walk_forward.csv) · [汇总](summary.csv)\n")
    w("## 6 条候选在全部 13 年里的过关年数\n")
    w("| 规则 | " + " | ".join(CN[g] for g in GROUPS) + " | 合计 / 130 |")
    w("|---|" + "---:|" * (len(GROUPS) + 1))
    p = screen.pivot(index="sid", columns="group", values="passed_years")
    for k in ORDER[2:]:
        sid = k.split()[1]
        w(f"| {NAME[k][3:]} | " + " | ".join(str(int(p.loc[sid, g])) for g in GROUPS) + f" | {int(p.loc[sid].sum())} |")
    w("\n按“13 年全过”的门槛，随机 50、随机 100、低成交额入选 R21-287，高成交额、高波动、信息技术入选 R20-500，低波动入选 R20-440，工业、原材料、可选消费没有合格规则。这和 34 号的结果相同："
      f"筛选表 {int(float(check['rows']))} 行的过关年数全部一致，净增、节费、最弱年尾差的最大差 {max(float(check['gain_gap']), float(check['saved_gap']), float(check['min_tail_gap'])):.0e} bp，十组入选规则相同。[筛选表](menu_screen.csv) · [与 34 号的比较](check_34.csv)\n")
    w("## 两条主要规则各自固定用在十组上\n")
    w("| 组合 | 规则 | 平均净增 | 节费 | 过关年数 | 没过的年份 | 同账差最差 5% | 整月重抽 13 年全过 |")
    w("|---|---|---:|---:|---:|---|---:|---:|")
    for g in GROUPS:
        for sid in ("R20-500", "R21-287"):
            r = fixed.loc[(sid, g)]
            v = table[(table.group == g) & (table.sid == sid) & ~table.ok]
            bad = "；".join(f"{int(x.year)} 年" + "，".join(([f"均值 {f(x.gain_new)}"] if x.gain_new < 0 else []) + ([f"尾部 {f(x.tail_new)}"] if x.tail_new <= 0 else [])) for x in v.itertuples()) or "—"
            w(f"| {CN[g]} | {sid} | {f(r.gain_bp)} | {f(r.saved_bp)} | {int(r.years_passed)} | {bad} | {f(r.paired_es_bp)} | {100 * r.boot_pass:.0f}% |")
    a, b = fixed.loc["R20-500"], fixed.loc["R21-287"]
    w(f"\n- **R20-500（周三和周末查 0.05 带）。** 十组平均净增 {a.gain_bp.min():.1f}–{a.gain_bp.max():.1f} bp，四组 13 年全过。没过的主要是 2014 起息年的尾部，低成交额差 103.60 bp、低波动 58.59 bp、可选消费 44.05 bp。同账差最差 5% 在 {f(a.paired_es_bp.max())} 至 {f(a.paired_es_bp.min())} bp 之间。")
    w(f"- **R21-287（15 日错峰加周末 WW 带）。** 十组平均净增 {b.gain_bp.min():.1f}–{b.gain_bp.max():.1f} bp，三组 13 年全过。同账差最差 5% 在 {f(b.paired_es_bp.max())} 至 {f(b.paired_es_bp.min())} bp 之间，比 R20-500 浅一半左右；没过的年份比较分散，2017 年最多，可选消费有四年没过，最大的尾部缺口是原材料 2025 年的 48.24 bp。")
    w("- 两条规则的平均净增在十组里都是正的，差别在哪一年的尾部没守住。按“每年都过”的门槛，它们各自只在三四组合格；按前推检验，逐组去挑并没有比固定一条更可靠。[逐组指标](fixed_rules.csv)\n")
    w("## 事前写定的三条判断\n")
    w("| 判断 | 结果 |")
    w("|---|---|")
    w(f"| 精简菜单挑的过关数不低于全库挑，且测试年平均净增低不到 5 bp，则精简没有可见代价 | 过关数更高（{int(menu.passed)} 对 {int(lib.passed)}），但净增低 {lib.gain_bp - menu.gain_bp:.2f} bp，超过 5 bp 线。按登记，这一条不成立：代价存在，来自 {int(menu.on_daily)} 个退回每日的组年 |")
    w(f"| 固定规则的过关数高于两种挑法，则挑规则本身在拟合噪声 | 成立。五条固定规则过 {int(s.loc['fixed R20-440'].passed)}–{int(wed.passed)} 个，两种挑法过 {int(lib.passed)} 和 {int(menu.passed)} 个 |")
    w("| 全库挑明显更好，则精简有代价 | 不成立。全库挑的过关数最低 |\n")
    w("## 事前预期\n")
    w("| 预期 | 结果 |")
    w("|---|---|")
    w(f"| 全库挑缩水 20 bp 以上 | 成立，{lib.shrink_bp:.1f} bp |")
    w(f"| 精简菜单挑过 65–80 个，净增与全库挑相差 10 bp 以内 | 成立，{int(menu.passed)} 个，差 {lib.gain_bp - menu.gain_bp:.2f} bp |")
    w(f"| 固定 R20-500 和 R21-287 各过 75 个以上 | 成立，{int(wed.passed)} 和 {int(s.loc['fixed R21-287'].passed)} 个 |")
    w("| 三种做法 2017 年都大面积失败 | 不成立。全库挑 0 组、菜单挑 3 组过关，但固定 R20-500 十组全过，固定 R20-440 过 9 组 |\n")
    w("## 我的看法\n")
    w("这一节是意见。\n")
    w("1. **菜单用 34 号那份，再删掉“每日查 0.05 带”，剩 5 条加每日基准。** 以后新增规则先说明交易动机，再进菜单。")
    w("2. **不要再按历史净增逐组挑最高的。** 32 号按这个办法给高成交额、高波动、信息技术、原材料、可选消费换上的规则，多出来的净增在前推里是留不住的。34 号的十组名单（三条规则加三组每日）比 32 号的更可取。")
    w("3. **“13 年每年都过”这道门槛对固定规则很严。** R20-500 和 R21-287 在十组里平均净增都是 57–76 bp，但各自只有三四组能 13 年全过，没过的常常只差一年。要不要把门槛改成“允许一年不过、但尾部缺口不超过某个数”，是业务决定；改了之后十组就可以共用一两条规则。")
    w("4. **仍然没有解决的是反转依赖。** 这些规则节费只有 12–15 bp，其余靠日收益反转（30、32 号）。菜单精简不改变这一点。\n")
    w("## 没有做的\n")
    w("- 没有另出一份菜单，没有改 34 号的文件。")
    w("- 没有检验带 ETF 的设置；用户已要求不加 ETF。")
    w("- 没有做显著性检验。同一年十个组合共用行情，90 个组年远不是 90 个独立样本。")
    w("- 没有用沪市股票或 2025 年 12 月以后的批次做真正的样本外检验。\n")
    w("## 复算\n")
    w("需要 32 号在本机生成的全库年度表缓存和 25 号修正缓存，约 3 分钟。\n")
    w("```text\npython studies/20261125_cn_menu_overfit/overfit35.py\npython studies/20261125_cn_menu_overfit/publish35.py\n```")
    (HERE / "results.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
