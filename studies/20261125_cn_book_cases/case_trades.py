"""Trace the positive representative and the median bottom-5% loss back to their sampled names."""

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

from bridge import HERE, OUT, LEDGERS, SIZES, components, COLUMNS, write
from stock_paths import case_tape, cohorts, load_panel

REGISTRY = HERE.parent / "20261124_cn_1430_data/stock_listings.csv"


def chosen_stock(tape, kind, side):
    tape["over"] = np.where(tape.gap_value_cny > 0, tape.next_stock_cny, 0)
    tape["under"] = np.where(tape.gap_value_cny < 0, tape.next_stock_cny, 0)
    by = tape.groupby("code")[["next_stock_cny", "over", "under"]].sum().rename(columns={"next_stock_cny":"price_cny"})
    if kind == "gain":
        pos = by[by.price_cny > 0]
        code = pos[side].idxmax()
    else:
        code = by.price_cny.idxmin()
    t = tape[tape.code == code].copy()
    # A quoted, pre-expiry signal and an executed daily trade leading to the illustrated position.
    valid = t.next_date.notna() & t.mid_qfq.notna() & t.prev_close_qfq.notna() & ~t.expiry
    active = t.daily_trade_shares.abs() > 1
    positive = kind == "gain"
    in_direction = t.gap_value_cny > 0 if side == "over" else t.gap_value_cny < 0
    desired = (t.next_stock_cny > 0) & in_direction if positive else t.next_stock_cny < 0
    # Prefer dates when the gross daily order moves further than the rule in the direction creating the gap.
    diverged = (t.daily_trade_shares - t.rule_trade_shares) * t.gap_shares < -1
    for filt in (active & diverged, active, np.ones(len(t), dtype=bool)):
        choices = t[valid & desired & filt]
        if len(choices):
            break
    if choices.empty:
        raise ValueError((kind, code, side))
    row = choices.loc[choices.next_stock_cny.idxmax() if positive else choices.next_stock_cny.idxmin()].copy()
    # A whole-book statement about a common move uses only actual names with matching quote endpoints.
    interval = tape[(tape.date == row.date) & (tape.next_date == row.next_date)]
    price_move = interval.next_close_qfq - interval.close_qfq
    frac = row.next_close_qfq / row.close_qfq - 1
    matching = np.sign(price_move) == np.sign(frac)
    same_side = np.sign(interval.gap_value_cny) == np.sign(row.gap_value_cny)
    row["same_move"] = matching.sum()
    row["quoted_interval"] = len(interval)
    row["same_move_side"] = (same_side & matching).sum()
    row["aligned_pnl"] = interval.loc[same_side & matching, "next_stock_cny"].sum()
    row["interval_stock"] = interval.next_stock_cny.sum()
    after = t[t.date > row.date]
    closing_order = after[(after.rule_trade_shares * row.gap_shares < -1) & (after.rule_trade_shares.abs() > 1)]
    if len(closing_order):
        next_trade = closing_order.iloc[0]
        row["next_reducing_trade_date"] = next_trade.date
        row["next_reducing_trade_size"] = next_trade.rule_trade_shares
    return by, row


def run():
    names = pd.read_csv(REGISTRY, dtype={"code":str})
    name_map = dict(zip(names.code.str[:6], names.name))
    sources = pd.read_csv(HERE / "sources.csv").set_index("group")
    cases = pd.concat([pd.read_csv(HERE / name) for name in ("gain_cases.csv", "loss_cases.csv")], ignore_index=True)
    assert len(cases) == 20 and not cases.duplicated(["group","case"]).any()
    panel = load_panel()
    summaries, events, tickers = [], [], []
    for month, group_cases in cases.groupby("month"):
        z = cohorts.prepare(panel, month)
        with (np.load(LEDGERS / f"{month}.npz") as ledger, np.load(OUT / "stock" / f"{month}.npz") as stocks,
              np.load(OUT / "etf" / f"{month}.npz") as funds):
            for item in group_cases.itertuples():
                g, index, kind = item.group, item.book0, item.case
                key = dict(group=g, case=kind, month=month, book_number=index+1)
                components_cny, _ = components(month, g, ledger, stocks, funds)
                tape = case_tape(z, g, index)
                tape.code = tape.code.astype(str).str[:6].str.zfill(6)
                actual_codes = set(str(x)[:6].zfill(6) for x in z.p.codes[z.valid[z.books[g][index]]])
                assert set(tape.code) == actual_codes and len(actual_codes) == SIZES[g]
                totals = dict(zip(COLUMNS, components_cny[index]))
                by, e = chosen_stock(tape, kind, sources.loc[g,"side"])
                np.testing.assert_allclose(by.sum().to_numpy(), [totals[k] for k in ("stock","over","under")], atol=.002, rtol=0)
                market_move = e.next_close_qfq / e.close_qfq - 1
                np.testing.assert_allclose(e.gap_value_cny * market_move, e.next_stock_cny, atol=.00001, rtol=0)
                np.testing.assert_allclose([e.daily_after_shares - e.daily_before_shares, e.rule_after_shares-e.rule_before_shares,
                                            e.rule_after_shares-e.daily_after_shares],
                                           [e.daily_trade_shares,e.rule_trade_shares,e.gap_shares], atol=.00001, rtol=0)
                by = by.rename_axis("code").reset_index()
                by["name"] = by.code.map(name_map)
                assert by.name.notna().all()
                tickers.append(by.assign(**key))
                e["name"] = name_map[e.code]
                events.append({**key, **e.to_dict()})
                positive, negative = by[by.price_cny > 0], by[by.price_cny < 0]
                worst = negative.nsmallest(3,"price_cny")
                summaries.append({**key, **totals, "daily_net":ledger[g][index,0,0], "rule_net":ledger[g][index,1,0],
                                  "first_code":e.code, "positive_stocks":len(positive), "negative_stocks":len(negative),
                                  "negative_stock_sum":negative.price_cny.sum(), "positive_stock_sum":positive.price_cny.sum(),
                                  "worst_three":worst.price_cny.sum(), "worst_three_codes":" ".join(worst.code)})
    write(pd.DataFrame(summaries), "case_books_cny.csv")
    write(pd.DataFrame(events), "case_trades.csv")
    write(pd.concat(tickers), "case_stock_cny.csv")


if __name__ == "__main__":
    set_num_threads(3)
    with threadpool_limits(limits=1, user_api="blas"):
        run()
