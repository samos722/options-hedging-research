"""Industrial books: can the pre-issue residual autocorrelation sort predict future rho or stock-hedge cash?"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import set_num_threads
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "20261125_cn_book_cases"
sys.path.insert(0, str(PREVIOUS))
import stock_paths as sp

UNIT = 50 * sp.N / 10000
SID = "R22-590"
N_SLOW = 37
HORIZON = 60


def residual_rho(demeaned_returns, frozen_beta=None):
    """Factor is the equal-weight return of the original eligible universe, with an intercept."""
    factor = demeaned_returns.mean(axis=0)
    if frozen_beta is None:
        variance = factor @ factor
        beta = demeaned_returns @ factor / variance if variance else np.zeros(len(demeaned_returns))
    else:
        beta = frozen_beta
    resid = demeaned_returns - beta[:, None] * factor
    raw = sp.autocorr(resid)
    # Original engine sends undefined scores to the bottom of the ranking as +inf.
    return np.where(np.isfinite(raw), raw, np.nan), beta


def rank_ic(x, y):
    """Average-tie Spearman. Computes one cross-section or many book rows, with pairwise finite names."""
    valid = np.isfinite(x) & np.isfinite(y)
    rx = rankdata(np.where(valid, x, np.nan), axis=-1, nan_policy="omit")
    ry = rankdata(np.where(valid, y, np.nan), axis=-1, nan_policy="omit")
    rx -= np.nanmean(rx, axis=-1, keepdims=True)
    ry -= np.nanmean(ry, axis=-1, keepdims=True)
    return np.nansum(rx * ry, axis=-1) / np.sqrt(np.nansum(rx**2, axis=-1) * np.nansum(ry**2, axis=-1))


def returns_and_selection(z):
    pre, beta = residual_rho(z.hist)
    after = z.p.ret[z.rid + 1:z.rid + 1 + HORIZON, z.valid].T.copy()
    assert after.shape == z.hist.shape == (len(z.valid), HORIZON)
    after -= after.mean(axis=1, keepdims=True)
    future, _ = residual_rho(after)
    fixed, _ = residual_rho(after, beta)
    ids = z.books["C03"]
    codes = z.p.codes[z.valid]
    order = np.lexsort((codes[ids], np.where(np.isfinite(pre[ids]), pre[ids], np.inf)), axis=1)
    ranks = np.argsort(order, axis=1) + 1
    chosen = ranks <= N_SLOW
    np.testing.assert_array_equal(chosen, sp.assignments(z, "C03", ids) == sp.PATHS.index("A3W"))
    return pre, future, fixed, ids, ranks, chosen


def cash_comparison(z, ids, chosen):
    q, fees = sp.standard(z)
    parts = sp.attribution(z, q, fees, sp.prior_prices(z))
    slow_path = sp.PATHS.index("A3W")
    each = parts[ids, slow_path, :5]
    actual = np.sum(each * chosen[:, :, None], axis=1)
    # Under uniform selection without replacement, each of 50 contracts has inclusion prob. 37/50.
    # No ETF here. Every stock contract has its own cash ledger, so this expectation is exact.
    random = (N_SLOW / ids.shape[1]) * each.sum(axis=1)
    with np.load(sp.OUT / f"{z.m}.npz") as cached:
        official = cached["C03"][:, :5]
        np.testing.assert_allclose(actual, official, rtol=0, atol=.002)
    result = {"max_cash_error_cny": np.max(np.abs(official - actual))}
    for key, cash in [("selected", actual), ("random", random), ("advantage", actual - random)]:
        over, under, funding, linear, impact = cash.mean(axis=0) / UNIT
        result.update({key + "_" + col + "_bp": v for col, v in {
            "price": over + under, "fees": linear + impact, "funding": funding,
            "net": over + under + funding + linear + impact}.items()})
    return each, result


def month(z, featured, case_names):
    pre, future, frozen, ids, ranks, chosen = returns_and_selection(z)
    unique = np.unique(ids)
    forward_dates = z.p.ret_dates[z.rid + 1:z.rid + 1 + HORIZON]
    assert z.p.dates[z.ii[1:HORIZON + 1]].equals(forward_dates)
    # The base panel marks unavailable closes at their previous price. As a sensitivity, restrict
    # future-rho IC to the names with 60 available post-issue closes in addition to the issue close.
    complete = np.isfinite(z.close[:, 1:HORIZON + 1]).all(axis=1)
    kept = unique[complete[unique]]
    each, cash = cash_comparison(z, ids, chosen)
    result = dict(month=z.m, pre_start=z.p.ret_dates[z.rid-HORIZON].date(),
                  pre_end=z.p.ret_dates[z.rid-1].date(), future_start=forward_dates[0].date(),
                  future_end=forward_dates[-1].date(), actual_codes=len(unique),
                  finite_pre_post=int((np.isfinite(pre[unique]) & np.isfinite(future[unique])).sum()),
                  complete_codes=len(kept), rho_ic=rank_ic(pre[unique], future[unique]),
                  book_rho_ic_mean=np.mean(rank_ic(pre[ids], future[ids])),
                  frozen_beta_ic=rank_ic(pre[unique], frozen[unique]), complete_ic=rank_ic(pre[kept], future[kept]),
                  **cash)
    for grp, mask in (("slow", chosen), ("daily", ~chosen)):
        for k, rho in (("pre", pre), ("future", future), ("frozen_beta", frozen)):
            obs = rho[ids][mask]
            good = np.isfinite(obs)
            result[f"{grp}_{k}_count"] = good.sum()
            result[f"{grp}_{k}_rho"] = obs[good].mean()
            result[f"{grp}_{k}_negative"] = (obs[good] < 0).mean()
    cases = []
    for c in featured[featured.month == z.m].itertuples():
        b = c.book_number - 1
        j, = np.flatnonzero(z.p.codes[z.valid][ids[b]] == c.code)
        i = ids[b, j]
        assert chosen[b, j]
        net_stock = each[b, j, :2].sum()
        ref = case_names[(case_names.month == z.m) & (case_names.book_number == c.book_number)
                         & (case_names.code == c.code)].iloc[0]
        np.testing.assert_allclose(net_stock, ref.price_cny, rtol=0, atol=.002)
        cases.append(dict(month=z.m, book_number=c.book_number, case=c.case, code=c.code, name=c.name,
                          rank_of_50=ranks[b, j], pre_rho=pre[i], future_rho=future[i], frozen_rho=frozen[i],
                          future_start=forward_dates[0].date(), future_end=forward_dates[-1].date(),
                          trade_date=c.date, next_date=c.next_date, gap_shares=c.gap_shares, price_move=c.next_close_qfq/c.close_qfq-1,
                          interval_stock_cny=c.next_stock_cny, year_stock_cny=net_stock))
    return result, cases


def summarize(df):
    """Resample the same 12-calendar-month blocks for every monthly metric."""
    monthly = df.assign(future_gap_rho=df.slow_future_rho - df.daily_future_rho,
                        pre_gap_rho=df.slow_pre_rho - df.daily_pre_rho)
    cols = ["rho_ic", "book_rho_ic_mean", "frozen_beta_ic", "complete_ic", "pre_gap_rho",
            "future_gap_rho", "advantage_price_bp", "advantage_fees_bp", "advantage_funding_bp",
            "advantage_net_bp"]
    index = pd.PeriodIndex(monthly.month.astype(str), freq="M")
    calendar = monthly.set_index(index)[cols].reindex(pd.period_range(index.min(), index.max(), freq="M"))
    values = calendar.to_numpy()
    rng = np.random.default_rng(28137)
    n = len(calendar)
    starts = rng.integers(n, size=(5000, (n + 11) // 12, 1))
    samples = ((starts + np.arange(12)) % n).reshape(5000, -1)[:, :n]
    bounds = np.quantile(np.nanmean(values[samples], axis=1), [.025, .975], axis=0)
    out = pd.DataFrame({"metric": cols, "months": calendar.count(), "mean": calendar.mean(),
                        "median": calendar.median(), "positive_months": (calendar > 0).sum(),
                        "negative_months": (calendar < 0).sum(), "block12_p025": bounds[0], "block12_p975": bounds[1]})
    out.to_csv(HERE / "industrial_summary.csv", index=False, float_format="%.10f", lineterminator="\n")
    return out


def main():
    set_num_threads(3)
    featured = pd.read_csv(PREVIOUS / "case_trades.csv", dtype={"code":str}).query("group == 'C03'")
    case_names = pd.read_csv(PREVIOUS / "case_stock_cny.csv", dtype={"code":str}).query("group == 'C03'")
    panel = sp.load_panel()
    metrics, cases = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for m in panel.starts:
            if m == 201601:
                continue
            z = sp.cohorts.prepare(panel, m)
            result, selected = month(z, featured, case_names)
            metrics.append(result)
            cases.extend(selected)
    assert len(metrics) == 154 and len(cases) == 2
    df = pd.DataFrame(metrics)
    pd.DataFrame(cases).to_csv(HERE / "industrial_cases.csv", index=False, float_format="%.10f", lineterminator="\n")
    df.to_csv(HERE / "industrial_months.csv", index=False, float_format="%.10f", lineterminator="\n")
    print(df.mean(numeric_only=True).to_string())
    print(summarize(df).to_string(index=False))


if __name__ == "__main__":
    main()
