"""Paired net cash and risk, annual eligibility, and one-factor parameter sensitivity."""

import numpy as np
import pandas as pd
from run42 import HERE, OUT, PREV, frozen_rules, prev
from summary41 import es, name

LABELS = ("off", "1.5/0.75", "0.75/0.375", "3/1.5", "1.5/0", "1.5/1.5")


def save(rows, file):
    pd.DataFrame(rows).to_csv(
        HERE / (file + ".csv"),
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
        float_format="%.11g",
    )


def summarize():
    pick = []
    menu = []
    sensitivity = []
    annual = []
    pairs = []
    oldscreen = pd.read_csv(PREV / "screen.csv").set_index(["group", "rule"])
    fixed = frozen_rules()
    years = np.array(prev.MONTHS) // 100
    for g in prev.GROUPS:
        off = []
        on = []
        weeks = []
        stats = np.zeros((29, 3))
        n_days = 0
        unit = prev.SIZE[g] * 300.0
        for m in prev.MONTHS:
            with np.load(prev.OUT / f"{m}.npz") as f:
                off.append(f[g])
            with np.load(OUT / f"{m}.npz") as f:
                on.append(f[g])
                w = f[g + "_week"].transpose(0, 2, 1).reshape(-1, 28)
                assert np.isfinite(w).all()
                weeks.append(w)
                stats += f[g + "_stats"].sum(axis=0)
                n_days += int(f["live"]) * on[-1].shape[0]
        weekly = np.concatenate(weeks)
        del weeks
        off = np.stack(off)
        on = np.stack(on)
        data = np.concatenate((off[:, :, :24], on, off[:, :, 24:]), axis=2) / unit
        del off, on
        net = data[:, :, :, 0]
        mean = data.mean(axis=(0, 1))
        f = fixed[g]
        labels = (
            [(r, "off") for r in prev.RULES]
            + [(r, LABELS[1]) for r in prev.RULES]
            + [(prev.RULES[f], l) for l in LABELS[2:]]
            + [("daily", "off")]
        )
        wes = np.r_[
            [oldscreen.loc[(g, r), "weekend_es_bp"] for r in prev.RULES],
            [es(weekly[:, j]) for j in range(28)],
            0.0,
        ]
        nweek = len(weekly)
        del weekly
        gates = []
        yearly = []
        for y in np.unique(years):
            x = net[years == y].reshape(-1, 53)
            av = x.mean(axis=0)
            tail = es(x)
            gain = av - av[-1]
            margin = tail - tail[-1]
            passed = (gain >= 0) & (margin > 0)
            gates.append(passed)
            yearly.append(av)
            for j, (base, setting) in enumerate(labels[:-1]):
                annual.append(
                    {
                        "group": g,
                        "base": base,
                        "setting": setting,
                        "year": y,
                        "books": len(x),
                        "gain_vs_daily_bp": gain[j],
                        "own_es_bp": tail[j],
                        "daily_es_bp": tail[-1],
                        "tail_margin_bp": margin[j],
                        "passed": passed[j],
                    }
                )
        count = np.array(gates).sum(axis=0)
        yearly = np.array(yearly)
        ok = np.flatnonzero(count[:48] == 13)
        j = int(ok[np.argmax(mean[ok, 0])]) if len(ok) else 52
        for k, (base, setting) in enumerate(labels[:-1]):
            menu.append(
                {
                    "group": g,
                    "base": base,
                    "setting": setting,
                    "official": k < 48,
                    "years_passed": count[k],
                    "mean_net_bp": mean[k, 0],
                    "gain_vs_daily_bp": mean[k, 0] - mean[-1, 0],
                    "weekend_es_bp": wes[k],
                }
            )
        for k, base in enumerate(prev.RULES):
            hi = k + 24
            pairs.append(
                {
                    "group": g,
                    "base": base,
                    "net_change_bp": mean[hi, 0] - mean[k, 0],
                    "fees_change_bp": sum(mean[hi, 1:3] - mean[k, 1:3]),
                    "weekend_es_change_bp": wes[hi] - wes[k],
                    "off_passed": count[k],
                    "on_passed": count[hi],
                    "trigger_days": stats[k, 0] / 77000,
                }
            )
        for label, k, s in zip(LABELS, (f, 24 + f, 48, 49, 50, 51), (28, f, 24, 25, 26, 27)):
            terms = mean[k] - mean[f]
            assert abs(terms[0] - (terms[4] - sum(terms[1:4]))) < 1e-7
            sensitivity.append(
                {
                    "group": g,
                    "base": prev.RULES[f],
                    "setting": label,
                    "net_change_bp": terms[0],
                    "extra_fee_impact_bp": terms[1] + terms[2],
                    "stock_change_bp": terms[4],
                    "funding_change_bp": terms[3],
                    "weekend_es_bp": wes[k],
                    "weekend_es_change_bp": wes[k] - wes[f],
                    "gain_vs_daily_bp": mean[k, 0] - mean[-1, 0],
                    "years_passed": count[k],
                    "years_net_above_off": (yearly[:, k] > yearly[:, f]).sum(),
                    "trigger_days": stats[s, 0] / 77000,
                    "trigger_share": stats[s, 0] / n_days,
                    "avg_abs_beta_gap_pct": 100 * stats[s, 1] / n_days,
                    "rms_beta_gap_pct": 100 * np.sqrt(stats[s, 2] / n_days),
                    "book_days": n_days,
                    "book_weekends": nweek,
                }
            )
        base, setting = labels[j]
        original = next(r for r in sensitivity if r["group"] == g and r["setting"] == LABELS[1])
        pick.append(
            {
                "group": g,
                "name": prev.NAMES[g],
                "base": base,
                "setting": setting,
                "operation": name(base),
                "books": 77000,
                "on_qualified": sum(count[24:48] == 13),
                "off_qualified": sum(count[:24] == 13),
                "mean_net_bp": mean[j, 0],
                "gain_vs_daily_bp": mean[j, 0] - mean[-1, 0],
                "frozen": prev.RULES[f],
                "original_net_change_bp": original["net_change_bp"],
                "original_fee_change_bp": original["extra_fee_impact_bp"],
                "original_weekend_change_bp": original["weekend_es_change_bp"],
                "original_trigger_days": original["trigger_days"],
                "original_passed": original["years_passed"],
            }
        )
        print(
            g,
            base,
            setting,
            round(original["net_change_bp"], 2),
            round(original["weekend_es_change_bp"], 2),
            flush=True,
        )
    for rows, file in [
        (pick, "picks"),
        (menu, "screen"),
        (annual, "annual"),
        (sensitivity, "parameters"),
        (pairs, "pairs"),
    ]:
        save(rows, file)


def report():
    picks = pd.read_csv(HERE / "picks.csv")
    params = pd.read_csv(HERE / "parameters.csv")
    pairs = pd.read_csv(HERE / "pairs.csv")
    stress = pd.read_csv(HERE / "stress.csv")
    d = params.groupby("setting").mean(numeric_only=True)
    agg = d.loc[LABELS[1]]
    lines = [
        "# 42 · 1.5% 的整本 beta 限额是否合适",
        "",
        f"原参数在 240 对完全匹配的开关比较中，{sum(pairs.net_change_bp > 0)} 对提高全期净 P&L，{sum(pairs.weekend_es_change_bp > 0)} 对改善周末尾均。48 条正式设置按原门槛重选，{sum(picks.setting != 'off')} 组选用限额。",
        "",
        "## 十组结果",
        "",
        "正式推荐在 48 格里选。右侧开关对比固定上轮规则；上轮回每日的组用预先登记的诊断候选。正的费用差表示多付费，正的周末尾均差表示损失收窄。损益均为整本名义 bp。",
        "",
        "| 组合 | 48 格推荐 | 推荐较每日 | 固定底层规则 | 开限额较关 | 多付费税及冲击 | 周末尾均变化 | 每本触发天数 | 开限额过关年数 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in picks.itertuples():
        label = (
            "每日逐股 Delta"
            if r.base == "daily"
            else f"{r.base}（{'关' if r.setting == 'off' else '开'}）"
        )
        lines.append(
            f"| {r.name} | {label} | {r.gain_vs_daily_bp:+.2f} | {r.frozen} | {r.original_net_change_bp:+.2f} | {r.original_fee_change_bp:+.2f} | {r.original_weekend_change_bp:+.3f} | {r.original_trigger_days:.1f} | {r.original_passed}/13 |"
        )
    lines += [
        "",
        "D 为回 Delta，F 为固定 0.05 带，W 为一倍 WW 带。R 随机排班，H 高波动优先占首轮周末槽。周期以个股有效报价日计。",
        "",
        "## 触发线与调仓目标",
        "",
        "以下每项均固定同一组原有规则，十组等权。净 P&L 和周末尾均差都相对关限额。成交后敞口按当日 14:30 可观测的目标及篮子 beta 估算。",
        "",
        "| 触发线 → 目标（%） | 每本触发天数 | 成交后平均绝对 beta 敞口 | 多付费税及冲击（bp） | 净 P&L 差（bp） | 周末尾均差（bp） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag in LABELS:
        x = d.loc[tag]
        lines.append(
            f"| {tag.replace('/', ' → ') if tag != 'off' else '关'} | {x.trigger_days:.1f} | {x.avg_abs_beta_gap_pct:.3f}% | {x.extra_fee_impact_bp:+.2f} | {x.net_change_bp:+.2f} | {x.weekend_es_change_bp:+.3f} |"
        )
    lines += [
        "",
        f"原参数的平均股票持仓损益差为 {agg.stock_change_bp:+.2f} bp，额外费用与冲击为 {agg.extra_fee_impact_bp:+.2f} bp，融资成本变化为 {agg.funding_change_bp:+.2f} bp。十组平均净差等于股票损益差减去两项成本变化。",
        "",
        f"触发线是净敞口占整本名义的比例。篮子向不利方向波动 2% 时，1.5% 敞口的一阶损失为 3 bp。逐本取起息前 60 日等权篮子绝对涨跌幅的 95 分位，再按组合汇总中位数，原触发线对应的情景损失从 {stress.median_stress_loss_bp.min():.2f} 到 {stress.median_stress_loss_bp.max():.2f} bp。该情景度量只包含篮子方向风险。",
        "",
        "每周末仍按协方差逐只重排。每日 beta 限额在常规及周末订单后生效，可影响周末 WW 名单外股票。两者均受整手与当日涨跌停约束。日内无法报价的股票按原规则不进入当日 beta 限额。个股对等权篮子的 beta 用起息前 60 日估计并冻结，限制在 0.25 到 2。这些设定限制了结论的外推。",
        "",
        "样本含 154 个起息月，每组 77,000 本。逐年平均净 P&L 至少持平每日，双方各自最差 5% 的账本均值候选须严格领先，13 年全过后取全期平均净 P&L 最高。周末尾均取股票仓差（候选减每日）从周末收盘至下一开盘最差 5% 的账本周。敏感性参数单独报告。各组样本共享日期、股票，表中为样本内经济差额。",
        "",
        "[方案](protocol.md) · [十组推荐](picks.csv) · [240 对开关](pairs.csv) · [逐组参数和持仓归因](parameters.csv) · [逐年门槛](annual.csv) · [起息时的篮子风险](stress.csv) · [独立账本核对](validation.csv)",
    ]
    lines.insert(
        -1,
        "若交易台给定单次篮子不利跳动的损失预算 L，触发敞口可由 L 除以预先估计的跳幅 q 得出（两者均用小数）。回补目标另取决于换手成本和愿意保留的风险。Whalley 与 Wilmott 的单标的模型说明，在其假设下，比例成本对应调至带边，固定成本可使目标落在带内。本项目另含冲击成本，回补比例需按本账检验。[原论文](https://users.ox.ac.uk/~ofrcinfo/file_links/mf_papers/1999mf09.pdf)\n",
    )
    e = pd.read_csv(HERE / "case.csv", dtype={"largest_stock": str}).iloc[0]
    lines.insert(
        -1,
        f"**实际成交例。** 随机 100、2015 年 6 月起息、001 号账、15DR。取该本第一个触发限额的周末。{e.trade_date} 的 14:30 信号下，计划常规和周末订单后的净缺口为 {e.residual_before_overlay_pct:.2f}%，限额把计划值收至 {e.planned_residual_pct:.2f}%。收盘时 {e.planned_changed_names} 只变更订单中有 {e.blocked_sell_names} 只受跌停阻卖，只有 {e.changed_stock_orders} 只的成交仓位改变。成交后按同一信号估值，执行限额的缺口为 {e.executed_residual_pct:.2f}%，仅撤去这一次限额则为 {e.base_executed_residual_pct:.2f}%。这次收盘仓差到 {e.next_open} 开盘带来 {e.stock_weekend_pnl_change_bp:+.3f} bp 的股票损益差，其中 {e.largest_stock} 少持 {abs(e.largest_stock_share_change):,} 股，下一开盘较周末收盘上涨 {e.largest_stock_open_return:.2%}，贡献 {e.largest_stock_pnl_bp:+.3f} bp。此处固定交易前仓位，只比较当天这一次指令。[案例明细](case.csv)\n",
    )
    if (HERE / "industrial_parameters.csv").exists():
        industrial = pd.read_csv(HERE / "industrial_parameters.csv")
        passed = industrial[industrial.years_passed == 13]
        best = passed.loc[passed.gain_vs_daily_bp.idxmax()]
        on = industrial[industrial.setting == LABELS[1]].iloc[0]
        lines.insert(
            -1,
            f"**工业 50 的参数复核。** 正式入选的 10FR 在 2017 起息年关闭限额时，平均净 P&L 比每日低 1.30 bp，双方各自最差 5% 账本均值的差为 −30.23 bp。开原限额后分别达到 +12.93 和 +2.68 bp，修复了这一年的两道门槛。在看到正式结果后，把相同四个敏感性参数也应用于 10FR。含关闭对照的六种设置中，{len(passed)} 种通过全部年度门槛，其中 {best.setting} 的全期净增最高，为较每日 {best.gain_vs_daily_bp:+.2f} bp，和正式入选设置相差 {best.gain_vs_daily_bp - on.gain_vs_daily_bp:+.2f} bp。[工业 50 六项参数](industrial_parameters.csv) · [逐年复核](industrial_annual.csv)\n",
        )
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    summarize()
    report()
