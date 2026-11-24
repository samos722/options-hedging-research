"""Reproduce public Shenzhen attribution, same-calendar uncertainty and tail diagnostics."""

import numpy as np
import pandas as pd
from delta_bands import DATA

YEARS = (2020, 2024, 2025, 2026)
METHODS = ["daily", "ref02", "buy04", "sell04", "sym03"]
BASE = DATA / "china_mirror_"


def top_mean(loss):
    """Upper 5% of each empirical loss distribution, splitting its boundary atom."""
    ordered = np.sort(np.atleast_2d(loss), axis=1)[:, ::-1]
    budget = 0.05 * ordered.shape[1]
    weights = np.clip(budget - np.arange(ordered.shape[1]), 0.0, 1.0)
    return ordered @ weights / budget


def read(tag):
    return pd.concat(
        [pd.read_csv(f"{BASE}{tag}_{year}.csv.gz") for year in YEARS], ignore_index=True
    )


def save(tag, rows):
    pd.DataFrame(rows).to_csv(f"{BASE}{tag}.csv", index=False, float_format="%.10g")


def verify_outputs(w, d, cov):
    book = ["signal", "names", "method"]
    per_day = d.groupby(book)
    endpoint = w.set_index(book).sort_index()
    if len(cov) != 133 or len(endpoint) != 560 or len(d) != 5600:
        raise ValueError("Unexpected frozen calendar or account count")
    assert not w.duplicated(book).any() and not d.duplicated(book + ["k"]).any()
    assert (
        per_day.size().eq(10).all()
        and per_day.k.min().eq(1).all()
        and per_day.k.max().eq(10).all()
    )
    complete = cov.loc[cov.status.eq("complete"), ["signal", "names"]]
    assert set(map(tuple, complete.to_numpy())) == set(
        map(tuple, w[["signal", "names"]].to_numpy())
    )
    np.testing.assert_allclose(
        d.beta_exposure_bp * d.market_day_pct / 100, d.gross_market_bp, atol=2e-8
    )
    for col, source in [
        ("gross_vs_ref_bp", "gross_bp"),
        ("gross_market_bp", "gross_market_bp"),
        ("gross_residual_bp", "gross_residual_bp"),
    ]:
        np.testing.assert_allclose(endpoint[col], per_day[source].sum(), atol=2e-8)
    np.testing.assert_allclose(
        endpoint.mean_exposure_bp, per_day.exposure_bp.mean(), atol=2e-8
    )
    np.testing.assert_allclose(
        endpoint.net_vs_ref_bp,
        endpoint.gross_vs_ref_bp + endpoint.saved_vs_ref_bp,
        atol=2e-8,
    )
    cost_columns = [
        c + "_saved_bp"
        for c in ("commission", "spread", "impact", "stamp_tax", "funding")
    ]
    np.testing.assert_allclose(
        endpoint.saved_vs_ref_bp, endpoint[cost_columns].sum(axis=1), atol=2e-8
    )
    for method, col in [("daily", "net_vs_daily_bp"), ("ref02", "net_vs_ref_bp")]:
        ref = w[w.method == method].set_index(["signal", "names"]).loss_bp
        check = w.join(ref.rename("reference_loss"), on=["signal", "names"])
        np.testing.assert_allclose(
            check[col], check.reference_loss - check.loss_bp, atol=2e-8
        )
    assert (w.buy_tickets + w.sell_tickets == w.tickets).all()


def direction(w):
    measures = [
        "net_vs_ref_bp",
        "saved_vs_ref_bp",
        "gross_vs_ref_bp",
        "gross_market_bp",
        "gross_residual_bp",
        "mean_exposure_bp",
        "mean_beta_exposure_bp",
        "tickets",
        "buy_tickets",
        "sell_tickets",
        "commission_saved_bp",
        "spread_saved_bp",
        "impact_saved_bp",
        "stamp_tax_saved_bp",
        "funding_saved_bp",
    ]
    series = w.pivot(index="signal", columns="method", values=measures)

    def method(name):
        return series.xs(name, axis=1, level=1)

    ref, mid, buy, sell = map(method, ["ref02", "sym03", "buy04", "sell04"])
    parts = {
        "equal_widening": mid - ref,
        "mirror_average_minus_equal": (buy + sell) / 2 - mid,
        "direction_half_difference": (buy - sell) / 2,
    }
    np.testing.assert_allclose(sum(parts.values()), buy - ref, atol=2e-8, rtol=1e-8)
    for key, df in parts.items():
        yield key, df


def subgroups(w):
    for n in (50, 100):
        main = w.query("year in [2024,2025] and names==@n")
        yield f"2024_25_{n}", main
        for y in (2024, 2025):
            yield f"{y}_{n}", main[main.year == y]
    yield "stress_2020_50", w[w.year == 2020]
    yield "fixed_2026_12", w.query("year==2026 and signal<'2026-11'")
    yield "november_2026_1", w.query("year==2026 and signal>'2026-11'")


def report(w):
    summaries, attr, regimes, stress = [], [], [], []
    keep = [
        "loss_bp",
        "net_vs_daily_bp",
        "net_vs_ref_bp",
        "saved_vs_ref_bp",
        "gross_vs_ref_bp",
        "gross_market_bp",
        "gross_residual_bp",
        "mean_exposure_bp",
        "mean_beta_exposure_bp",
        "tickets",
        "buy_tickets",
        "sell_tickets",
        "rejected",
    ]
    for name, g in subgroups(w):
        src = g[g.method.eq("daily")].set_index("signal")
        n = len(src)
        es = {
            m: top_mean(t.loss_bp.to_numpy())[0] if n > 1 else np.nan
            for m, t in g.groupby("method")
        }
        for m, t in g.groupby("method"):
            summaries.append(
                dict(
                    scope=name,
                    method=m,
                    windows=n,
                    es95_bp=es[m],
                    es_vs_daily_bp=es[m] - es["daily"],
                    es_vs_ref_bp=es[m] - es["ref02"],
                    worst_loss_bp=t.loss_bp.max(),
                    worst_vs_ref_net_bp=t.net_vs_ref_bp.min(),
                    positive_vs_ref=int(t.net_vs_ref_bp.gt(1e-8).sum()),
                    **t[keep].mean().to_dict(),
                )
            )
        for part, df in direction(g):
            attr.append(
                dict(scope=name, part=part, windows=len(df), **df.mean().to_dict())
            )
        for reg, mask in {
            "large_down": src.fund_return_pct <= -5,
            "middle": src.fund_return_pct.abs() < 5,
            "large_up": src.fund_return_pct >= 5,
            "contains_daily_down3": src.min_fund_day_pct <= -3,
            "contains_daily_up3": src.max_fund_day_pct >= 3,
        }.items():
            ids = src[mask].index
            for m in METHODS:
                t = g[g.signal.isin(ids) & g.method.eq(m)]
                regimes.append(
                    dict(
                        scope=name,
                        regime=reg,
                        method=m,
                        windows=len(t),
                        **t[["fund_return_pct", *keep]].mean().to_dict(),
                    )
                )
        for sel, idx in [
            ("market_min", src.fund_return_pct.idxmin()),
            ("market_max", src.fund_return_pct.idxmax()),
            ("daily_worst", src.loss_bp.idxmax()),
        ]:
            for r in g[g.signal == idx].itertuples():
                stress.append(
                    dict(
                        scope=name,
                        selection=sel,
                        method=r.method,
                        signal=r.signal,
                        terminal=r.terminal,
                        fund_return_pct=r.fund_return_pct,
                        **{key: getattr(r, key) for key in keep},
                    )
                )
    for label, table in [
        ("summary", summaries),
        ("attribution", attr),
        ("regimes", regimes),
        ("stress", stress),
    ]:
        save(label, table)


def blocks(w, coverage):
    """Stratified circular blocks on the 24 *planned* dates per year with shared indices."""
    rng = np.random.default_rng(20261123)
    planned = (
        coverage.query("year in [2024,2025]").signal.drop_duplicates().sort_values()
    )
    assert len(planned) == 48
    labels = ["ref02", "buy04", "sell04", "sym03"]
    metrics = []
    candidates = []
    references = []
    for n in (50, 100):
        g = (
            w.query("year in [2024,2025] and names==@n")
            .pivot(index="signal", columns="method", values="loss_bp")
            .reindex(planned)
        )
        for ref in ("daily", "ref02"):
            for m in labels:
                if ref == m:
                    continue
                candidates.append(g[m])
                references.append(g[ref])
                metrics.append((n, m, ref))
    A = np.array(candidates).T
    B = np.array(references).T

    def metric(i):
        X, Y = A[i], B[i]
        out = []
        for x, y in zip(X.T, Y.T):
            valid = np.isfinite(x) & np.isfinite(y)
            x, y = x[valid], y[valid]
            out.extend([(y - x).mean(), top_mean(x)[0] - top_mean(y)[0]])
        return np.array(out)

    estimate = metric(np.arange(48))
    rows = []
    for block in (3, 6):

        def draw():
            starts = rng.integers(0, 24, (2, 24 // block))
            return (
                ((starts[:, :, None] + np.arange(block)) % 24)
                + np.array([0, 24])[:, None, None]
            ).ravel()

        rep = np.stack([metric(draw()) for _ in range(1999)])
        se = rep.std(axis=0, ddof=1)
        assert np.all(se > 0)
        # Common two-sided max-t critical value for both metrics, both sizes and all arm comparisons.
        critical = np.quantile(abs((rep - estimate) / se).max(axis=1), 0.95)
        for j, (n, m, ref) in enumerate(metrics):
            for h, measure in enumerate(["mean_net_gain_bp", "es95_change_bp"]):
                k = j * 2 + h
                lo, hi = np.quantile(rep[:, k], [0.025, 0.975])
                rows.append(
                    dict(
                        block=block,
                        draws=len(rep),
                        names=n,
                        method=m,
                        reference=ref,
                        metric=measure,
                        estimate=estimate[k],
                        percentile_lo=lo,
                        percentile_hi=hi,
                        family_size=len(se),
                        simultaneous_low=estimate[k] - critical * se[k],
                        simultaneous_high=estimate[k] + critical * se[k],
                    )
                )
    save("blocks", rows)


if __name__ == "__main__":
    w = read("windows")
    cov = read("coverage")
    verify_outputs(w, read("daily"), cov)
    report(w)
    blocks(w, cov)
