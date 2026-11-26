"""Run the same 48 enabled overlays with each stock's inception beta to the CSI 300."""

import hashlib
import sys
import time

import numpy as np
import pandas as pd
from run44 import HERE, LABELS, OUT, prev, run42
from threadpoolctl import threadpool_limits

PRICE = HERE.parents[1] / "data/prices/sh000300.csv"
MARKET_OUT = OUT / "csi300"
MARKET_LABELS = [s[:-1] + "M" for s in LABELS[1::2]]


def index_prices():
    frame = pd.read_csv(PRICE, usecols=["date", "close"], parse_dates=["date"]).set_index("date").sort_index()
    assert frame.index.is_unique and frame.close.notna().all() and (frame.close > 0).all()
    return frame.close


def market_window(z, price):
    dates = z.p.ret_dates[z.rid - 61 : z.rid]
    assert len(dates) == 61 and dates[-1] < z.issue
    window = price.loc[dates[0] : dates[-1]]
    np.testing.assert_array_equal(window.index.to_numpy(), dates.to_numpy())
    ret = window.to_numpy()[1:] / window.to_numpy()[:-1] - 1
    assert len(ret) == 60 and np.isfinite(ret).all()
    return ret


def stock_loadings(hist, ret):
    factor = ret - ret.mean()
    den = factor @ factor
    valid = (den > 1e-15) & (abs(hist).sum(axis=1) > 0)
    return np.clip(np.divide(hist @ factor, den, out=np.ones(len(hist)), where=valid), 0.25, 2.0)


def summarize_factors():
    """Describe the two factors on exactly the inception returns and names used for the orders."""
    panel = prev.load()
    price = index_prices()
    observations = {g: [] for g in prev.GROUPS}
    for month in prev.MONTHS:
        z = prev.prepare(panel, month)
        ret = market_window(z, price)
        market = ret - ret.mean()
        market_ss = market @ market
        weights = stock_loadings(z.hist, ret)
        for g, ids in z.books.items():
            basket = z.hist[ids].mean(axis=1)
            basket_ss = np.einsum("bt,bt->b", basket, basket)
            assert (basket_ss > 0).all() and market_ss > 0
            corr = (basket @ market) / np.sqrt(basket_ss * market_ss)
            observations[g].append(
                np.column_stack(
                    (
                        weights[ids].mean(axis=1),
                        run42.book_beta(z.hist, ids).mean(axis=1),
                        corr,
                    )
                )
            )
    rows = []
    for g, data in observations.items():
        market, book, corr = np.concatenate(data).T
        assert len(book) == 500 * len(prev.MONTHS)
        rows.append(
            {
                "group": g,
                "name": prev.NAMES[g],
                "books": len(book),
                "mean_held_stock_csi300_beta": market.mean(),
                "mean_held_stock_book_beta": book.mean(),
                "csi300_beta_p10": np.quantile(market, 0.1),
                "csi300_beta_p90": np.quantile(market, 0.9),
                "mean_book_csi300_return_correlation": corr.mean(),
            }
        )
    pd.DataFrame(rows).to_csv(
        HERE / "factor_stats.csv",
        index=False,
        encoding="utf-8-sig",
        lineterminator="\n",
    )


def run(months):
    MARKET_OUT.mkdir(parents=True, exist_ok=True)
    cp, kernels = run42.simulator(module96=True, market_only=True)
    pool = cp.get_default_memory_pool()
    # The independent basket and market runs can share one laptop GPU.
    panel = prev.load()
    price = index_prices()
    gaps = prev.overnight_prices(panel)
    diagnostics = []
    for m in months:
        z = prev.prepare(panel, m)
        ret = market_window(z, price)
        weights = stock_loadings(z.hist, ret)
        diagnostics.append(
            {
                "month": m,
                "issue": z.issue.date(),
                "first_return": z.p.ret_dates[z.rid - 60].date(),
                "last_return": z.p.ret_dates[z.rid - 1].date(),
                "observations": len(ret),
                "eligible": len(weights),
                "factor_daily_sd": ret.std(ddof=1),
                "min_beta": min(weights),
                "max_beta": max(weights),
            }
        )
        path = MARKET_OUT / f"{m}.npz"
        if path.exists():
            continue
        start = time.perf_counter()
        shared = not (OUT / "202511.npz").exists()
        batch = 12 if shared else 40
        pool.set_limit(size=int((1.9 if shared else 5.5) * 1024**3))
        data, wt, week, _ = prev.make_inputs(z, gaps)
        source = cp.asarray(np.ascontiguousarray(data.transpose(1, 2, 0)))
        cov = prev.covariance(z, wt, cp)
        week = cp.asarray(week)
        rec = {"ids": np.array(MARKET_LABELS), "dates": z.p.dates[z.ii[wt]].to_numpy()}
        for g in prev.GROUPS:
            ids = z.books[g]
            raw, w, _ = run42.replay(
                cp,
                kernels,
                source,
                cov,
                week,
                z,
                ids,
                0,
                module96=True,
                market_beta=weights,
                batch=batch,
            )
            cash = prev.cash_parts(raw, z.option[ids].sum(axis=1, keepdims=True))
            assert np.isfinite(cash).all() and np.isfinite(w).all()
            rec[g] = cash
            rec[g + "_week"] = w
            if m == months[0]:
                print(m, g, round(time.perf_counter() - start, 1), flush=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **rec)
        tmp.replace(path)
        del source, cov
        pool.free_all_blocks()
        print(m, "CSI300 complete", round(time.perf_counter() - start, 1), flush=True)
    if list(months) == list(prev.MONTHS):
        diag = pd.DataFrame(diagnostics)
        diag["prices_sha256"] = hashlib.sha256(PRICE.read_bytes()).hexdigest()
        diag.to_csv(HERE / "market_windows.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        if sys.argv[1:] == ["--factors"]:
            summarize_factors()
        else:
            run([int(v) for v in sys.argv[1:]] or prev.MONTHS)
