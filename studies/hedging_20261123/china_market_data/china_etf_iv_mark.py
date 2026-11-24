"""Revalue only the fixed short-call liability, using the published China books and original cash."""

from dataclasses import replace
import numpy as np
import pandas as pd

from china_market_data.china_index_iv_mark import liability_book
from china_market_data.china_etf_iv_source import DATES
from conditional_tail_policy import top_mean
from delta_bands import DATA
from size_execution import call_price


def run():
    baseline = pd.read_csv(DATA / "china_stress_assignment_2026_windows.csv.gz")
    cffex = pd.read_csv(DATA / "china_index_iv_summary.csv").set_index(
        ["period", "method", "quote"], verify_integrity=True
    )
    source = pd.read_csv(DATA / "china_etf_iv_source.csv").set_index(
        ["date", "mode"], verify_integrity=True
    )
    assert sorted(set(baseline.signal) | set(baseline.terminal)) == list(DATES)
    rows = []
    for start, g in baseline.groupby("signal"):
        e, p, scale, spot, age = liability_book(start)
        end = e["terminal"]
        assert end == g.terminal.unique().item()
        frozen = p.option_value(spot, age)
        per = scale / p.raw_prices[0, : len(spot)]
        raw = p.raw_prices[-1, : len(spot)]
        K = p.strike / per
        base = per * call_price(raw, p.sigma[: len(spot)], p.expiry_days - age, K)
        np.testing.assert_allclose(base.mean(), frozen, rtol=0, atol=1e-13)
        for mode in ("listed_bracket", "front_flat"):
            a, b = source.loc[(start, mode)], source.loc[(end, mode)]
            ratio = b.iv30 / a.iv30
            shift = np.nan
            if np.isfinite(ratio):
                shift = 1e4 * (
                    replace(p, sigma=p.sigma * ratio).option_value(spot, age) - frozen
                )
                revised = per * call_price(
                    raw, p.sigma[: len(spot)] * ratio, p.expiry_days - age, K
                )
                np.testing.assert_allclose(
                    1e4 * (revised - base).mean(), shift, rtol=0, atol=1e-9
                )
            for r in g.itertuples():
                d = r.daily_loss_bp + shift
                c = r.alt_loss_bp + shift
                np.testing.assert_allclose(
                    r.daily_loss_bp - r.alt_loss_bp, r.net_gain_bp, rtol=0, atol=2e-8
                )
                if np.isfinite(shift):
                    np.testing.assert_allclose(d - c, r.net_gain_bp, rtol=0, atol=2e-8)
                rows.append(
                    dict(
                        signal=start,
                        terminal=end,
                        method=r.method,
                        mode=mode,
                        status="covered" if np.isfinite(shift) else "missing_curve",
                        opening_source=a.status,
                        closing_source=b.status,
                        ratio=ratio,
                        old_daily_loss_bp=r.daily_loss_bp,
                        old_alt_loss_bp=r.alt_loss_bp,
                        new_daily_loss_bp=d,
                        new_alt_loss_bp=c,
                        liability_shift_bp=shift,
                        net_gain_bp=r.net_gain_bp,
                    )
                )
    f = pd.DataFrame(rows)
    assert len(f) == 13 * 3 * 2 and not f.duplicated(["signal", "method", "mode"]).any()
    f.to_csv(DATA / "china_etf_iv_windows.csv", index=False, float_format="%.12g")
    summary = []
    for (method, mode, nov), g in f.groupby(
        ["method", "mode", f.signal.str.startswith("2026-11")]
    ):
        scope = "november" if nov else "feb_jul"
        assert len(g) == (1 if nov else 12)
        c = cffex.loc[(scope, method, "close")]
        s = cffex.loc[(scope, method, "settlement")]
        row = dict(
            period=scope,
            method=method,
            mode=mode,
            windows=len(g),
            covered=int(g.status.eq("covered").sum()),
            mean_net_gain_bp=g.net_gain_bp.mean(),
        )
        if not nov:
            row.update(
                frozen_es_change_bp=c.old_es_change_bp,
                cffex_close_es_change_bp=c.new_es_change_bp,
                cffex_settle_es_change_bp=s.new_es_change_bp,
            )
            complete = g[g.status.eq("covered")]
            gaps = (-g.loc[~g.status.eq("covered"), "net_gain_bp"]).tolist()
            if len(complete):
                gaps.append(
                    complete.new_alt_loss_bp.max() - complete.new_daily_loss_bp.max()
                )
            row.update(
                whole_es_difference_lower=min(gaps), whole_es_difference_upper=max(gaps)
            )
            if row["covered"] == len(g):
                d, a = top_mean(
                    g[["new_daily_loss_bp", "new_alt_loss_bp"]].to_numpy().T
                )
                row.update(
                    etf_daily_es_bp=d,
                    etf_alt_es_bp=a,
                    etf_es_change_bp=a - d,
                    etf_daily_worst=g.loc[g.new_daily_loss_bp.idxmax(), "signal"],
                    etf_alt_worst=g.loc[g.new_alt_loss_bp.idxmax(), "signal"],
                )
        else:
            row.update(
                frozen_daily_loss_bp=c.old_daily_realized_loss_bp,
                frozen_alt_loss_bp=c.old_alt_realized_loss_bp,
                etf_daily_loss_bp=g.new_daily_loss_bp.item(),
                etf_alt_loss_bp=g.new_alt_loss_bp.item(),
                cffex_close_daily_loss_bp=c.new_daily_realized_loss_bp,
                cffex_close_alt_loss_bp=c.new_alt_realized_loss_bp,
                cffex_settle_daily_loss_bp=s.new_daily_realized_loss_bp,
                cffex_settle_alt_loss_bp=s.new_alt_realized_loss_bp,
            )
        summary.append(row)
    s = pd.DataFrame(summary)
    s.to_csv(DATA / "china_etf_iv_summary.csv", index=False, float_format="%.12g")
    return s


if __name__ == "__main__":
    print(run().to_string(index=False))
