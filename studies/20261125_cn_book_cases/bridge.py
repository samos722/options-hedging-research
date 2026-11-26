"""Bridge every corrected book to its realised positions and choose the two cases per group."""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs" / HERE.name
LEDGERS = ROOT / "outputs/20261125_cn_portfolio_picks"
SIZES = dict(r50=50, r100=100, large=100, small=100, highvol=100, lowvol=100, C03=50, C08=50, C02=50, C04=50)
MONTHS = [int(p.stem) for p in sorted(LEDGERS.glob("??????.npz"))]
ETF_GROUPS = {"r100", "small", "C03"}
COLUMNS = ["gain", "linear_saved", "impact_saved", "stock", "over", "under", "etf", "stock_funding", "etf_funding"]


def write(frame, filename):
    frame.to_csv(HERE / filename, index=False, float_format="%.9f", lineterminator="\n")


def components(month, group, ledgers, stocks, etfs):
    base, rule = ledgers[group].transpose(1, 0, 2)
    gain = rule[:, 0] - base[:, 0]
    over, under, stock_funding, linear, impact, daily_net = stocks[group].T
    fund_pnl, fund_funding, fund_cost, fund_linear = (
        etfs[group].T if group in ETF_GROUPS else np.zeros((4, len(gain)))
    )
    lin = linear - fund_linear
    imp = impact - (fund_cost - fund_linear)
    stock = over + under
    actual = np.column_stack((daily_net, lin, lin + imp, lin + imp + stock + fund_pnl + stock_funding + fund_funding))
    expected = np.column_stack((base[:, 0], base[:, 2] - rule[:, 2], base[:, 1] - rule[:, 1], gain))
    error = np.abs(actual - expected)
    if error.max() > .025:
        row, column = np.unravel_index(error.argmax(), error.shape)
        raise ValueError((month, group, row, column, actual[row], expected[row], error.max()))
    return np.column_stack((gain, lin, imp, stock, over, under, fund_pnl, stock_funding, fund_funding)), error.max(axis=0)


def positive_weight(series, count):
    positive = series[series > 0]
    return positive.nlargest(count).sum() / positive.sum()


def near_median(values):
    return (values - values.median()).abs().idxmin()


def run():
    assert len(MONTHS) == 154
    monthly, samples, totals, checks = [], [], [], []
    codesums = {g: None for g in SIZES}
    books = {g: [] for g in SIZES}
    for m in MONTHS:
        with (np.load(LEDGERS / f"{m}.npz") as ledgers, np.load(OUT / "stock" / f"{m}.npz") as stocks,
              np.load(OUT / "etf" / f"{m}.npz") as etfs):
            for group in SIZES:
                values, err = components(m, group, ledgers, stocks, etfs)
                books[group].append(values)
                monthly.append(dict(group=group, month=m, **dict(zip(COLUMNS, values.mean(axis=0)))))
                checks.append(dict(group=group, month=m, **dict(zip(["daily", "linear", "cost", "net"], err))))
                c = pd.DataFrame(stocks[group + "_codes"], index=stocks["codes"].astype(str), columns=["over", "under"])
                np.testing.assert_allclose(c.sum(), values[:, 4:6].mean(axis=0), atol=.02, rtol=0)
                codesums[group] = c if codesums[group] is None else codesums[group].add(c, fill_value=0)
    mo = pd.DataFrame(monthly)
    write(mo, "monthly_attribution_cny.csv")
    full_codes = []
    for group, part in mo.groupby("group", sort=False):
        part = part.set_index("month")
        avg = part[COLUMNS].mean()
        stocks = codesums[group] / len(part)
        stocks["stock"] = stocks.over + stocks.under
        stocks.index.name = "code"
        full_codes.append(stocks.reset_index().assign(group=group))
        side = "over" if avg.over > avg.under else "under"
        source = avg[["stock","etf","linear_saved","impact_saved","stock_funding","etf_funding"]].idxmax()
        detail = side if source == "stock" else source
        def representative(frame):
            valid = (frame.gain > 0) & (frame[source] > 0) & (frame[detail] > 0)
            if source == "stock":
                opposite = "under" if detail == "over" else "over"
                valid &= ((frame[detail] >= frame[opposite]) & (frame.stock >= frame.etf)
                          & (frame.stock >= frame.linear_saved + frame.impact_saved))
            return frame[valid]
        pos = representative(part)
        m = near_median(pos[source])
        with (np.load(LEDGERS / f"{m}.npz") as ledgers, np.load(OUT / "stock" / f"{m}.npz") as s,
              np.load(OUT / "etf" / f"{m}.npz") as e):
            values, _ = components(m, group, ledgers, s, e)
        b = pd.DataFrame(values, columns=COLUMNS)
        valid = representative(b)
        book = near_median(valid[source])
        samples.append(dict(group=group, case="gain", month=m, book0=book))
        unit = SIZES[group] * 300.
        all_books = pd.DataFrame(np.concatenate(books[group]), columns=COLUMNS)
        tail = all_books.nsmallest(len(all_books) // 20, "gain")
        totals.append(dict(group=group, main=source, side=detail, **{k+"_bp": v/unit for k,v in avg.items()},
                           **{"tail_"+k+"_bp": v/unit for k,v in tail.mean().items()},
                           tail_over_negative=(tail.over < 0).sum(), tail_under_negative=(tail.under < 0).sum(),
                           positive_stock_months=(part.stock > 0).sum(), positive_side_months=(part[detail] > 0).sum(),
                           positive_over_months=(part.over > 0).sum(), positive_under_months=(part.under > 0).sum(),
                           pos_candidates=len(pos), positive_net_stock_codes=(stocks.stock > 0).sum(),
                           top5_stock_share=positive_weight(stocks.stock,5), top5_month_share=positive_weight(part.stock,5),
                           top5_side_codes_share=positive_weight(stocks[side],5), top5_side_months_share=positive_weight(part[side],5)))
    write(pd.concat(full_codes, ignore_index=True), "stock_contributions_cny.csv")
    write(pd.DataFrame(totals), "sources.csv")
    check = pd.DataFrame(checks).groupby("group", sort=False)[["daily","linear","cost","net"]].max().reset_index()
    write(check, "max_book_error_cny.csv")
    return pd.DataFrame(samples)


if __name__ == "__main__":
    write(run(), "gain_cases.csv")
