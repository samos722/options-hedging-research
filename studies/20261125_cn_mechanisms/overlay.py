"""Measure what the frozen ETF orders hedge on the actual stock-book paths."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from numba import njit, prange, set_num_threads
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
S27 = HERE.parent / "20261125_cn_book_cases"
sys.path.insert(0, str(S27))
import etf_paths as etf
import stock_paths as stock


@njit(cache=True, parallel=True)
def paths(targets, tape):
    """Original ETF fills. Funding is nonzero exactly when the position enters a mark."""
    books, days = targets.shape
    gross = np.zeros((books, days))
    active = np.zeros((books, days), dtype=np.bool_)
    cash = np.zeros((books, 4))
    error = np.zeros(books)
    for b in prange(books):
        detail = np.zeros((days, 3))
        net, fee, linear = etf.old.fund_path(targets[b], tape, 1.0, 1, detail)
        gross[b] = detail[:, 0]
        active[b] = detail[:, 1] < 0.0
        cash[b] = np.array([detail[:, 0].sum(), detail[:, 1].sum(), fee, linear])
        error[b] = abs(net - (cash[b, 0] + cash[b, 1] - fee))
    assert np.max(error) < 0.00001
    return gross, active, cash


def lower(values, order=None):
    """Mean of exactly the lowest 5% probability mass, with fractional cutoff weight."""
    k, rest = divmod(len(values), 20)
    if order is None:
        order = np.argsort(values, kind="stable")
    return (values[order[:k]].sum() + rest / 20 * values[order[k]]) / (k + rest / 20)


def metrics(g, blocks):
    stacked = np.concatenate(blocks)
    x, y = stacked.T
    total = x + y
    ix = np.argsort(x, kind="stable")
    return dict(group=g, active_book_intervals=len(x), corr_xy=np.corrcoef(x, y)[0, 1],
                sd_stock_bp=x.std(), sd_with_etf_bp=total.std(), sd_ratio=total.std()/x.std(),
                stock_mean_bp=x.mean(), etf_mean_bp=y.mean(), with_etf_mean_bp=total.mean(),
                stock_tail_bp=lower(x, ix), with_etf_tail_bp=lower(total),
                added_on_stock_tail_bp=lower(y, ix), etf_tail_bp=lower(y),
                both_lose_intervals=((x < 0) & (y < 0)).sum(), stock_loss_intervals=(x < 0).sum(),
                etf_positive_on_stock_loss=((x < 0) & (y > 0)).sum())


def annual(g, a, year):
    daily, with_etf, without_etf, gross, funding, fees = a.T
    unhedged = without_etf - daily
    hedged = with_etf - daily
    daily_es = lower(daily)
    return dict(group=g, year=year, books=len(a), stock_only_mean_vs_daily_bp=unhedged.mean(),
                overlay_mean_vs_daily_bp=hedged.mean(), stock_only_net_tail_vs_daily_bp=lower(unhedged),
                overlay_net_tail_vs_daily_bp=lower(hedged), stock_only_absolute_tail_bp=lower(without_etf),
                overlay_absolute_tail_bp=lower(with_etf), daily_absolute_tail_bp=daily_es,
                stock_only_pass=(unhedged.mean()>=0 and lower(without_etf)>daily_es),
                overlay_pass=(hedged.mean()>=0 and lower(with_etf)>daily_es),
                add_on_stock_only_relative_tail_bp=lower(hedged - unhedged, np.argsort(unhedged, kind="stable")),
                etf_gross_bp=gross.mean(), etf_funding_bp=funding.mean(), etf_cost_bp=fees.mean(),
                etf_net_bp=(gross+funding-fees).mean())


def event_row(z, event, x, funded, holdings, dates, unit, df, keep, contributions):
    """Mark stock P&L on quote recognition dates; ETF exposure starts after the event close."""
    first, last = pd.Timestamp(event.date), pd.Timestamp(event.next_date)
    mask = (dates > first) & (dates <= last)
    i = event.book_number - 1
    tr = etf.trace(z, event.group, i, df).set_index("date")
    active = tr.shares_post.abs() > 1e-5
    starting = tr.loc[first]
    nearest = tr.loc[active].iloc[np.argmin(abs(tr.index[active] - first))]
    next_index = dates.get_loc(nearest.next_date)
    stock_cny = contributions[keep[i], next_index-1]
    top = abs(stock_cny).argmax()
    np.testing.assert_allclose(stock_cny.sum(), x[i, next_index], atol=0.002, rtol=0)
    return dict(group=event.group, case=event.case, month=z.m, book_number=event.book_number,
                stock_code=event.code, first=first.date(), last=last.date(),
                shares_after_start_close=starting.shares_post, etf_value_after_start_cny=starting.value_post_cny,
                active_book_intervals=funded[i, mask].sum(), market_intervals=mask.sum(),
                all_stock_difference_bp=x[i, mask].sum()/unit,
                cited_stock_bp=event.next_stock_cny/unit, etf_move_bp=holdings[i, mask].sum()/unit,
                nearest_etf_close=nearest.name.date(), nearest_etf_shares=nearest.shares_post,
                nearest_etf_next_date=nearest.next_date.date(), nearest_etf_next_move_bp=nearest.next_gross_cny/unit,
                nearest_all_stock_difference_bp=stock_cny.sum()/unit,
                nearest_largest_abs_stock_code=z.p.codes[z.valid[keep[i, top]]],
                nearest_largest_abs_stock_bp=stock_cny[top]/unit)


def month(z, df, events, active_rows, year_books, cases):
    # Details from the original round-21 stock engine include actual fills and blocked orders.
    specs = [(2, 1, 0), (0, 15, 2), (0, 3, 2)]
    _, planned, trail = etf.old.stock_run(z, specs, details=True)
    previous = stock.prior_prices(z)
    move = np.where(np.isfinite(previous) & np.isfinite(z.close), z.close - previous, 0)
    beta, tape = etf.old.fund_inputs(z, df)
    days = len(tape)
    dates = z.p.dates[z.ii[:days]]
    with (np.load(etf.LEDGERS/f"{z.m}.npz") as ledger, np.load(stock.OUT/f"{z.m}.npz") as st,
          np.load(etf.OUT/f"{z.m}.npz") as ef):
        for g in etf.ETF:
            ids = z.books[g]
            unit = ids.shape[1] * etf.old.N / 10000
            sel, period, _, mode = etf.RULE[etf.PICKS[g]].split("-")
            keep = etf.subset(z, ids, sel)
            W = csr_matrix((np.ones(keep.size), (np.repeat(np.arange(len(ids)), keep.shape[1]), keep.ravel())),
                           shape=(len(ids), len(z.valid)))
            choice = {3:2, 15:1}[int(period)]
            gap = trail[:, choice, :-1, 0] - trail[:, 0, :-1, 0]
            contributions = gap * move[:, 1:] * etf.old.N
            x = np.pad(W @ contributions, ((0, 0), (1, 0)))
            np.testing.assert_allclose(x.sum(axis=1), st[g][:, :2].sum(axis=1), atol=0.002, rtol=0)
            goals = W @ ((planned[:, 0, :days] - planned[:, choice, :days]) * (beta * etf.old.N)[:, None])
            if mode.endswith("_long"):
                np.maximum(goals, 0, out=goals)
            y, active, ec = paths(goals, tape)
            np.testing.assert_allclose(ec, ef[g], atol=0.002, rtol=0)
            assert np.max(abs(y[~active])) == 0
            active_rows[g].append(np.column_stack((x[:, :days][active], y[active])) / unit)
            daily, with_etf = ledger[g][:, :, 0].T
            gr, funding, fee, _ = ec.T
            without_etf = with_etf - (gr + funding - fee)
            reconstructed = daily + st[g][:, :5].sum(axis=1)
            np.testing.assert_allclose(without_etf, reconstructed, atol=0.002, rtol=0)
            year_books[g].append((z.m, np.column_stack((daily, with_etf, without_etf, gr, funding, fee)) / unit))
            for event in events[(events.group == g) & (events.month == z.m)].itertuples():
                cases.append(event_row(z, event, x[:, :days], active, y, dates, unit, df, keep, contributions))


def write(rows, name):
    pd.DataFrame(rows).to_csv(HERE / (name + ".csv"), index=False, float_format="%.9f", lineterminator="\n")


def main():
    set_num_threads(2)
    panel = etf.corrected_panel()
    df = etf.old.fund(etf.CODE)
    events = pd.read_csv(S27/"case_trades.csv", dtype={"code":str})
    active = {g: [] for g in etf.ETF}
    books = {g: [] for g in etf.ETF}
    cases = []
    with threadpool_limits(limits=1, user_api="blas"):
        for m in panel.starts:
            if m != 201601:
                month(etf.cohorts.prepare(panel, m), df, events, active, books, cases)
                if m % 100 == 11:
                    print(m, flush=True)
    write([metrics(g, active[g]) for g in etf.ETF], "etf_active_intervals")
    by_year, by_month = [], []
    for g in etf.ETF:
        for year in range(2013, 2026):
            by_year.append(annual(g, np.concatenate([a for m,a in books[g] if m//100 == year]), year))
        by_year.append(annual(g, np.concatenate([a for m,a in books[g]]), "all"))
        for m,a in books[g]:
            row = annual(g, a, m)
            row["month"] = row.pop("year")
            by_month.append(row)
    write(by_year, "etf_annual_books")
    write(by_month, "etf_monthly_books")
    assert len(cases) == 6
    write(cases, "etf_cases")


if __name__ == "__main__":
    main()
