"""Compare the book and CSI 300 versions of the 96-cell menu, sharing the 48 off cells."""

import numpy as np
import pandas as pd
from market44 import MARKET_LABELS, MARKET_OUT
from run44 import CELLS, HERE, LABELS, OUT, prev

# isort: split
from summary41 import es

ACTIONS = {"D": "回 Delta", "F": "固定 0.05 到边", "W": "1 倍 WW 到边"}
ALL = LABELS + MARKET_LABELS
DAILY = len(ALL)


def modules(j):
    if j == DAILY:
        return {
            "period": 1,
            "schedule": "每日",
            "action": "回 Delta",
            "weekend": False,
            "beta": False,
            "beta_factor": "关",
        }
    period, stagger, action, w, b = CELLS[j] if j < 96 else CELLS[(j - 96) * 2 + 1]
    return {
        "period": period,
        "schedule": "随机错峰" if stagger else "同步",
        "action": ACTIONS[action],
        "weekend": bool(w),
        "beta": bool(b),
        "beta_factor": "沪深300" if j >= 96 else "账本" if b else "关",
    }


def save(rows, file):
    pd.DataFrame(rows).to_csv(
        HERE / f"{file}.csv", index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.12g"
    )


def summarize_group(g, years):
    screen = []
    annual = []
    unit = 300.0 * prev.SIZE[g]
    raw = []
    pair_cash = np.zeros((len(MARKET_LABELS), 4))
    for m in prev.MONTHS:
        with np.load(OUT / f"{m}.npz") as f, np.load(MARKET_OUT / f"{m}.npz") as market:
            assert np.array_equal(f["ids"], LABELS)
            np.testing.assert_array_equal(market["ids"], MARKET_LABELS)
            np.testing.assert_array_equal(f["dates"], market["dates"])
            original_cash = f[g]
            market_cash = market[g]
            original = original_cash[:, :, 0]
            # [linear fees, impact, financing cost, stock P&L], matched book by book.
            pair_cash += (market_cash[:, :, 1:] - original_cash[:, 1:96:2, 1:]).sum(axis=0)
            raw.append(
                np.concatenate((original[:, :96], market_cash[:, :, 0], original[:, 96:]), axis=1) / unit
            )
    x = np.stack(raw)
    del raw
    full = x.reshape(-1, DAILY + 1)
    pair_cash *= np.array([-1, -1, -1, 1]) / (len(full) * unit)
    delta = full - full[:, [DAILY]]
    mean = full.mean(axis=0)
    gain = delta.mean(axis=0)
    paired = es(delta)
    own = es(full)
    yearly = []
    tails = []
    passes = []
    for y in np.unique(years):
        sample = x[years == y].reshape(-1, DAILY + 1)
        avg = sample.mean(axis=0)
        tail = es(sample)
        gains = (sample - sample[:, [DAILY]]).mean(axis=0)
        margin = tail - tail[DAILY]
        flag = (gains >= 0) & (margin > 0)
        yearly.append(gains)
        tails.append(tail)
        passes.append(flag)
        for j, label in enumerate(ALL):
            annual.append(
                {
                    "group": g,
                    "id": label,
                    "year": y,
                    "books": len(sample),
                    "mean_net_bp": avg[j],
                    "daily_mean_net_bp": avg[DAILY],
                    "gain_bp": gains[j],
                    "candidate_es_bp": tail[j],
                    "daily_es_bp": tail[DAILY],
                    "es_margin_bp": margin[j],
                    "passed": flag[j],
                }
            )
    yearly = np.stack(yearly)
    tails = np.stack(tails)
    num = np.stack(passes).sum(axis=0)
    tailmargin = tails - tails[:, [DAILY]]
    ok = np.flatnonzero(num[:DAILY] == len(np.unique(years)))
    chosen = int(ok[np.argmax(mean[ok])]) if len(ok) else DAILY

    def row(j):
        yi = np.argmin(tails[:, j])
        return dict(
            group=g,
            name=prev.NAMES[g],
            id="daily" if j == DAILY else ALL[j],
            **modules(j),
            books=len(full),
            mean_net_bp=mean[j],
            daily_mean_net_bp=mean[DAILY],
            gain_bp=gain[j],
            years_passed=int(num[j]) if j != DAILY else None,
            worst_year=np.unique(years)[yi],
            worst_year_own_es_bp=tails[yi, j],
            worst_year_daily_es_bp=tails[yi, DAILY],
            worst_year_es_margin_bp=tailmargin[yi, j],
            min_annual_es_margin_bp=tailmargin[:, j].min(),
            min_annual_gain_bp=yearly[:, j].min(),
            paired_es_bp=paired[j],
            full_own_es_bp=own[j],
            full_daily_es_bp=own[DAILY],
        )

    screen.extend(row(j) for j in range(DAILY))
    # When daily wins, disclose which near-qualifying policy anchors the paired diagnostic.
    basis = chosen if chosen != DAILY else int(np.lexsort((np.arange(DAILY), -mean[:DAILY], -num[:DAILY]))[0])
    k = basis // 2 if basis < 96 else basis - 96
    bi = 2 * k + 1
    mi = 96 + k

    def best_restricted(allowed):
        qualified = np.intersect1d(ok, allowed)
        return int(qualified[np.argmax(mean[qualified])]) if len(qualified) else DAILY

    best_book = best_restricted(np.arange(96))
    best_market = best_restricted(np.r_[np.arange(0, 96, 2), np.arange(96, 144)])
    pair_rows = []
    for k0 in range(48):
        b0 = 2 * k0 + 1
        m0 = 96 + k0
        diff = full[:, m0] - full[:, b0]
        fee, impact, funding, stock = pair_cash[k0]
        np.testing.assert_allclose(fee + impact + funding + stock, diff.mean(), atol=2e-8, rtol=0)
        pair_rows.append(
            {
                "group": g,
                "name": prev.NAMES[g],
                "book_id": ALL[b0],
                "market_id": ALL[m0],
                "book_passed": num[b0],
                "market_passed": num[m0],
                "book_gain_bp": gain[b0],
                "market_gain_bp": gain[m0],
                "market_minus_book_net_bp": diff.mean(),
                "fee_saving_bp": fee,
                "impact_saving_bp": impact,
                "financing_saving_bp": funding,
                "stock_pnl_change_bp": stock,
                "book_paired_es_bp": paired[b0],
                "market_paired_es_bp": paired[m0],
                "paired_es_change_bp": paired[m0] - paired[b0],
                "market_minus_book_own_es_bp": own[m0] - own[b0],
                "market_minus_book_difference_es_bp": es(diff),
            }
        )
    samples = {i: [] for i in {chosen, bi, mi} if i != DAILY}
    nweek = 0
    for m in prev.MONTHS:
        with np.load(OUT / f"{m}.npz") as f, np.load(MARKET_OUT / f"{m}.npz") as market:
            nweek += 500 * len(f["dates"])
            for src, lo, hi in ((f, 0, 96), (market, 96, 144)):
                block = src[g + "_week"]
                for i, values in samples.items():
                    if lo <= i < hi:
                        values.append(block[:, i - lo].ravel().copy())
    assert all(sum(map(len, v)) == nweek for v in samples.values())
    wes = {i: es(np.concatenate(v)) for i, v in samples.items()}
    wes[DAILY] = 0.0
    pick = dict(
        **row(chosen),
        qualified=len(ok),
        book_weekends=nweek,
        weekend_es_bp=wes[chosen],
        pair_basis="recommended" if chosen != DAILY else "diagnostic",
        comparison_book_id=ALL[bi],
        comparison_market_id=ALL[mi],
        comparison_book_gain_bp=gain[bi],
        comparison_market_gain_bp=gain[mi],
        comparison_book_paired_es_bp=paired[bi],
        comparison_market_paired_es_bp=paired[mi],
        comparison_book_years=int(num[bi]),
        comparison_market_years=int(num[mi]),
        market_minus_book_net_bp=gain[mi] - gain[bi],
        market_minus_book_paired_es_change_bp=paired[mi] - paired[bi],
        comparison_weekend_book_bp=wes[bi],
        comparison_weekend_market_bp=wes[mi],
        market_minus_book_weekend_es_change_bp=wes[mi] - wes[bi],
        book_menu_id=row(best_book)["id"],
        book_menu_gain_bp=gain[best_book],
        market_menu_id=row(best_market)["id"],
        market_menu_gain_bp=gain[best_market],
    )
    print(g, pick["id"], len(ok), round(gain[chosen], 3), round(paired[chosen], 3), flush=True)
    return pick, screen, annual, pair_rows


def summarize():
    picks = []
    screen = []
    annual = []
    pairs = []
    years = np.array(prev.MONTHS) // 100
    for g in prev.GROUPS:
        pick, scores, gates, contrasts = summarize_group(g, years)
        picks.append(pick)
        screen.extend(scores)
        annual.extend(gates)
        pairs.extend(contrasts)
    for rows, file in [(annual, "annual"), (screen, "screen"), (picks, "picks"), (pairs, "beta_pairs")]:
        save(rows, file)
    report(pd.DataFrame(picks))


def report(picks):
    chosen = picks[picks.id != "daily"]
    pairs = pd.read_csv(HERE / "beta_pairs.csv")
    enabled = chosen[chosen.beta]
    changes = "；".join(
        f"{r.name} 选{r.beta_factor}，同设置开沪深 300 与开账本分别通过 {r.comparison_market_years}/13、{r.comparison_book_years}/13 年"
        for r in enabled.itertuples()
    )
    fallback = "；".join(
        f"{r.name}表中配对采用 {r.comparison_market_id} 和 {r.comparison_book_id}"
        for r in picks[picks.id == "daily"].itertuples()
    )
    lines = [
        "# 44 · 四个模块，两种 beta 的同账筛选",
        "",
        f"每组 77,000 本，13 个起息年。{len(chosen)} 组有合格替代，{len(picks) - len(chosen)} 组沿用每日。合格替代中，{sum(chosen.schedule == '随机错峰')} 组取随机错峰，{int(chosen.weekend.sum())} 组开启周末逐只减险，{int(chosen.beta.sum())} 组开启每日净 beta 限额。损益均为整本名义 bp。",
        "",
        f"固定其他模块比较两种已开启的限额，沪深 300 在 {int((pairs.market_minus_book_net_bp > 0).sum())}/{len(pairs)} 对中全期平均净 P&L 较高，等权平均相差 {pairs.market_minus_book_net_bp.mean():+.3f} bp。同账差额最差 5% 的均值在 {int((pairs.paired_es_change_bp > 0).sum())}/{len(pairs)} 对中较高，平均变化 {pairs.paired_es_change_bp.mean():+.3f} bp。",
        f"换因子的平均净差可按同账现金流对平。平均股票持仓损益变化 {pairs.stock_pnl_change_bp.mean():+.3f} bp，费税节省 {pairs.fee_saving_bp.mean():+.3f} bp，冲击节省 {pairs.impact_saving_bp.mean():+.3f} bp，融资节省 {pairs.financing_saving_bp.mean():+.3f} bp。正号均表示切换至沪深 300 后增加净收益。",
        "",
        "| 组合（规则 ID） | 周期与排班 | 调仓动作 | 净 beta | 周末加查 | 平均较每日 | 最差起息年 | 该年各自最差 5%（推荐 / 每日） | 同账差额最差 5% | 周末仓差最差 5% | 同设置平均净增＊（沪深 300 / 账本） | 换成沪深 300 的尾均变化＊（同账 / 周末） |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in picks.itertuples():
        turn = "每日" if r.id == "daily" else f"{r.period} 日{r.schedule}"
        lines.append(
            f"| {r.name}（{r.id}） | {turn} | {r.action} | {r.beta_factor} | {'开' if r.weekend else '关'} | {r.gain_bp:+.2f} | {r.worst_year} | {r.worst_year_own_es_bp:+,.2f} / {r.worst_year_daily_es_bp:+,.2f} | {r.paired_es_bp:+.2f} | {r.weekend_es_bp:+.2f} | {r.comparison_market_gain_bp:+.2f} / {r.comparison_book_gain_bp:+.2f} | {r.market_minus_book_paired_es_change_bp:+.2f} / {r.market_minus_book_weekend_es_change_bp:+.2f} |"
        )
    lines += [
        "",
        "＊固定所推荐的周期、排班、条带和周末动作，让两个版本都开限额，分别计算相对同本每日对冲的平均净增。尾均变化为更换因子后两个尾均之差，正数表示亏差收窄。回每日的组合用预先定义的诊断底层作配对。原 96 格中的 48 个关闭限额设置可共用，两种口径合并共 144 项。逐组 CSV 中还保留各自 96 格独立选出的最优 ID 与净增。",
        "",
        "。".join(v for v in (changes, fallback) if v) + "。",
        "",
        "每组每年先在各自同一批账本上检查两道门槛。完整账期平均净 P&L 须至少持平每日；候选和每日各自取最差 5% 再求平均，候选须严格更高。13 年均通过后，取全期平均净 P&L 最高者。每组合格数及每年门槛差额收在明细。",
        "",
        "最差起息年按推荐规则自身年度最差 5% 的平均净 P&L 确定，表中每日取同一年。配对尾均先对每一本算推荐减每日，再取所有差额最差的 5% 求平均。周末尾均按账本周，取每周最后一个交易日收盘至下一开盘的相对每日股票仓差损益最差 5% 求平均。50 只组合每 bp 为 1.5 万元，100 只为 3 万元。",
        "",
        "常规轮次与周末加查共用同一调仓动作。周末以可执行整手订单的预计方差降幅逐只重排，最多额外调半本。每日净 beta 开启时，在常规与周末计划之后，预计净缺口超过整本名义 1.5% 就计划收至 0.75%。该风控可影响周末加查名单以外的股票。实际成交取收盘价，受整手与涨跌停约束。结果为原历史样本内择优。",
        "",
        "两种 beta 用起息日前 60 个交易日的日收益，以协方差除以因子方差，按相同规则截断在 0.25～2；样本内冻结。大盘因子取沪深 300 价格指数（000300）收盘到收盘简单收益，账本因子取当期真实入选股票等权篮子。两者使用相同名义敞口线，不同因子波动可能对应不同货币风险。沪深 300 的本地收盘与中证指数官方行情在 2012-01-01 至 2025-11-05 的 3,360 个共同日期逐日核对，最大价格差为显示精度内的 0.005 点。[中证指数行情](https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000300&startDate=20120101&endDate=20251105)",
        "",
        "各组实际持股的两种 beta 都先在每本账内按股票等权平均，再对 77,000 本账等权平均。另列逐本沪深 300 beta 的第 10、90 百分位及两种因子起息前日收益的相关系数均值。[十组实际 beta](factor_stats.csv)",
        "",
        "[方案](protocol.md) · [十行推荐与逐组配对](picks.csv) · [480 对同设置比较](beta_pairs.csv) · [1,440 条筛选结果](screen.csv) · [逐年门槛](annual.csv) · [账本与关闭限额复核](validation.csv) · [大盘规则复核](market_validation.csv) · [大盘估计窗口](market_windows.csv)",
    ]
    (HERE / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    summarize()
