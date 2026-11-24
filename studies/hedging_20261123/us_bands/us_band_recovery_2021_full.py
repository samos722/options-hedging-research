"""Finite-sample inference on all 25 dates, allowing any nonnegative cash-in-lieu for GE."""

import numpy as np
import pandas as pd

from portfolio_methods.band_selection import planned
from portfolio_methods.common_mark_bounds import upper
from conditional_tail_policy import top_mean
from delta_bands import DATA
from style_calendar_bounds import simultaneous
from us_bands.us_band_recovery_2021 import METHODS, PREFIX
from us_bands.us_band_recovery_2021_summary import as_losses

GE = "2021-07-26"
GE_PREFIX = "us_band_contract_2021_"


def samples(n, block):
    rng = np.random.default_rng(23112026 + block)
    start = rng.integers(n, size=(10000, int(np.ceil(n / block))))
    return ((start[:, :, None] + np.arange(block)) % n).reshape(len(start), -1)[:, :n]


def pivot_envelope(a, b):
    """For all convex combinations of the two centered bootstrap vectors, bound the standardized pivot."""
    diff = b - a
    dc = diff - diff.mean()
    # Standard deviation is the length of a centered affine vector.
    weight = np.clip(-((a - a.mean()) @ dc) / (dc @ dc), 0, 1) if np.any(dc) else 0.0
    sdlo = np.std(a + weight * diff, ddof=1)
    sdhi = max(a.std(ddof=1), b.std(ddof=1))
    if sdhi <= 1e-10:
        return np.zeros_like(a), np.zeros_like(a), sdlo, sdhi
    assert sdlo > 1e-10
    low, high = np.minimum(a, b), np.maximum(a, b)
    return (
        np.minimum(low / sdlo, low / sdhi),
        np.maximum(high / sdlo, high / sdhi),
        sdlo,
        sdhi,
    )


def ranks(base, alt, unknown, ix):
    # At the zero-credit ceiling test whether the partially known window could
    # have positive ES weight in the observed book or any of the registered draws.
    for loss in (base, alt):
        if unknown is not None:
            need = int(np.ceil(ix.shape[1] * 0.05))
            assert np.count_nonzero(loss > loss[unknown]) >= need
            has_ge = (ix == unknown).any(axis=1)
            better = (loss[ix] > loss[unknown]).sum(axis=1)
            assert np.all(better[has_ge] >= need)
    de, ae = top_mean(np.stack([base, alt]))
    reshuffled = top_mean(alt[ix]) - top_mean(base[ix])
    return de, ae, (ae - de) - reshuffled


def one_group(x, method, n, dates, ix, ge, led, quotes):
    part = x.query("names==@n and method==@method").set_index("signal").reindex(dates)
    base = part.daily_loss_bp.to_numpy(copy=True)
    alt = part.alt_loss_bp.to_numpy(copy=True)
    lo_gain = (base - alt).copy()
    hi_gain = lo_gain.copy()
    idx = None
    if n == 100:
        idx = dates.index(GE)
        assert np.isnan(base).sum() == np.isnan(alt).sum() == 1 and np.isnan(base[idx])
        base[idx] = ge.at["daily", "zero_cil_loss_upper_bp"]
        alt[idx] = ge.at[method, "zero_cil_loss_upper_bp"]
        lo_gain[idx] = ge.at[method, "paired_all_credit_low_bp"]
        hi_gain[idx] = ge.at[method, "paired_all_credit_high_bp"]
    assert np.isfinite([base, alt, lo_gain, hi_gain]).all() and np.all(
        lo_gain <= hi_gain
    )
    de, ae, risk_pivot = ranks(base, alt, idx, ix)
    n_dates = len(dates)
    retained = np.broadcast_to(np.arange(n_dates), (n_dates, n_dates))[
        ~np.eye(n_dates, dtype=bool)
    ].reshape(n_dates, n_dates - 1)
    _, _, delete_pivot = ranks(base, alt, idx, retained)
    delete_risk = (ae - de) - delete_pivot
    delete_net = lo_gain[retained].mean(axis=1)
    lower, upper_gain = lo_gain.mean(), hi_gain.mean()
    lb, ub, sdlo, sdhi = pivot_envelope(
        lo_gain[ix].mean(axis=1) - lower, hi_gain[ix].mean(axis=1) - upper_gain
    )
    el, eu, esd, _ = pivot_envelope(risk_pivot, risk_pivot)
    half = quotes.xs(n, level="names").reindex(dates).linked_halfspread_bp.to_numpy()
    assert np.isfinite(half).all()
    # GE also stays outside either loss tail for every simultaneous choice of terminal marks.
    if idx is not None:
        for loss in (base, alt):
            assert np.count_nonzero(loss - half > loss[idx] + half[idx]) >= 2
    costs = part.cost_saved_bp.to_numpy(copy=True)
    holdings = part.holding_gain_bp.to_numpy(copy=True)
    fills = part.alt_fills.to_numpy(copy=True)
    daily_fills = part.daily_fills.to_numpy(copy=True)
    if idx is not None:
        fields = ["commission_bp", "equity_spread_bp", "slippage_bp", "funding_bp"]
        costs[idx] = led.loc["daily", fields].sum() - led.loc[method, fields].sum()
        holdings[idx] = base[idx] - alt[idx] - costs[idx]
        fills[idx] = led.at[method, "tickets"]
        daily_fills[idx] = led.at["daily", "tickets"]
    row = dict(
        names=n,
        method=method,
        windows=len(dates),
        fully_valued=len(dates) - int(idx is not None),
        daily_es95_bp=de,
        alt_es95_bp=ae,
        es_change_bp=ae - de,
        net_gain_floor_bp=lower,
        net_gain_ceiling_bp=upper_gain,
        holding_gain_bp=holdings.mean(),
        cost_saved_floor_bp=lower - holdings.mean(),
        cost_saved_ceiling_bp=upper_gain - holdings.mean(),
        cash_zero_net_gain_bp=np.mean(base - alt),
        daily_fills=daily_fills.mean(),
        alt_fills=fills.mean(),
        mark_es_lower_bp=-upper(alt, base, -half, half)[0],
        mark_es_upper_bp=upper(base, alt, -half, half)[0],
        bootstrap_draws=len(ix),
        ge_enters_any_tail_draw=False if idx is not None else None,
        min_delete_one_net_floor_bp=delete_net.min(),
        max_delete_one_es_bp=delete_risk.max(),
        delete_one_passes_all_credits=(
            (delete_net > 1e-8) & (delete_risk <= 1e-8)
        ).sum(),
        net_se_floor=sdlo,
        net_se_ceiling=sdhi,
        es_boot_se=esd,
    )
    return row, np.maximum(lb, el), np.maximum(ub, eu)


def impact_calendar():
    estimates = pd.read_csv(DATA / f"{PREFIX}impact.csv.gz")
    ge = pd.read_csv(DATA / f"{GE_PREFIX}ge_impact.csv").set_index(["eta", "method"])
    rows = []
    for (n, method, eta), group in estimates.groupby(["names", "method", "eta"]):
        assert group.verified.all() and group.start.nunique() == len(group)
        base, alt = -group[["daily_pnl_bp", "alt_pnl_bp"]].to_numpy().T
        low = high = group.net_gain_bp.sum()
        saved = group.impact_saved_bp.sum()
        if n == 100:
            cutoff = ge.loc[eta, method]
            for losses, policy in ((base, "daily"), (alt, method)):
                assert (
                    losses > ge.loc[(eta, policy), "zero_cil_loss_upper_bp"]
                ).sum() >= 2
            base = np.r_[base, ge.loc[(eta, "daily"), "zero_cil_loss_upper_bp"]]
            alt = np.r_[alt, cutoff.zero_cil_loss_upper_bp]
            low += cutoff.paired_all_credit_low_bp
            high += cutoff.paired_all_credit_high_bp
            saved += cutoff.impact_saved_bp
        assert len(base) == len(alt) == 25
        daily_es, alt_es = top_mean(np.stack([base, alt]))
        rows.append(
            dict(
                names=n,
                method=method,
                eta=eta,
                windows=len(base),
                net_gain_floor_bp=low / 25,
                net_gain_ceiling_bp=high / 25,
                daily_es95_bp=daily_es,
                alt_es95_bp=alt_es,
                es_change_bp=alt_es - daily_es,
                impact_saved_bp=saved / 25,
            )
        )
    return pd.DataFrame(rows)


def main():
    x = as_losses(pd.read_csv(DATA / f"{PREFIX}windows.csv.gz"))
    ge = pd.read_csv(DATA / f"{GE_PREFIX}ge_bounds.csv").set_index("method")
    led = (
        pd.read_csv(DATA / f"{GE_PREFIX}ledger.csv")
        .query("start==@GE")
        .set_index("method")
    )
    quotes = (
        pd.read_csv(DATA / f"{PREFIX}quotes.csv")
        .query("scope=='all_scheduled'")
        .set_index(["names", "start"])
    )
    cal = planned("us", 2021)
    dates = sorted(cal.signal)
    assert len(dates) == 25
    picks = pd.read_csv(DATA / "us_band_frozen_selection.csv")
    families = {
        "targeted": [(n, "band02") for n in (50, 100)],
        "mechanical": [(n, m) for n in (50, 100) for m in METHODS if m != "daily"],
        "frozen_selector": sorted(set(zip(picks.names, picks.selected))),
    }
    out = []
    for block in (3, 6):
        ix = samples(len(dates), block)
        groups = {
            key: one_group(x, key[1], key[0], dates, ix, ge, led, quotes)
            for key in set(sum(families.values(), []))
        }
        for label, keys in families.items():
            critical_lo = np.quantile(
                np.maximum.reduce([groups[k][1] for k in keys]), 0.95
            )
            critical_hi = np.quantile(
                np.maximum.reduce([groups[k][2] for k in keys]), 0.95
            )
            assert 0 <= critical_lo <= critical_hi
            for k in keys:
                r = groups[k][0]
                out.append(
                    r
                    | dict(
                        family=label,
                        block=block,
                        critical_floor=critical_lo,
                        critical_ceiling=critical_hi,
                        net_joint_lower_floor_bp=r["net_gain_floor_bp"]
                        - critical_hi * r["net_se_ceiling"],
                        net_joint_lower_ceiling_bp=r["net_gain_ceiling_bp"]
                        - critical_lo * r["net_se_floor"],
                        es_joint_upper_floor_bp=r["es_change_bp"]
                        + critical_lo * r["es_boot_se"],
                        es_joint_upper_ceiling_bp=r["es_change_bp"]
                        + critical_hi * r["es_boot_se"],
                    )
                )
            # Independent verification at zero credit using the original general bootstrap implementation.
            selected = []
            for n, m in keys:
                part = x.query("names==@n and method==@m")[
                    [
                        "signal",
                        "names",
                        "method",
                        "net_gain_bp",
                        "daily_loss_bp",
                        "alt_loss_bp",
                    ]
                ]
                if n == 100:
                    add = dict(
                        signal=GE,
                        names=n,
                        method=m,
                        net_gain_bp=ge.at[m, "zero_cil_net_bp"],
                        daily_loss_bp=ge.at["daily", "zero_cil_loss_upper_bp"],
                        alt_loss_bp=ge.at[m, "zero_cil_loss_upper_bp"],
                    )
                    part = pd.concat([part, pd.DataFrame([add])])
                selected.append(part)
            check = simultaneous(
                pd.concat(selected),
                cal,
                block,
                ["names", "method"],
                require_joint_coverage=True,
            )
            for r, c in zip(
                out[-len(keys) :],
                check.set_index(["names", "method"]).loc[keys].itertuples(),
            ):
                assert (
                    r["net_joint_lower_floor_bp"] - 1e-8
                    <= c.net_joint_lo
                    <= r["net_joint_lower_ceiling_bp"] + 1e-8
                )
                assert (
                    r["es_joint_upper_floor_bp"] - 1e-8
                    <= c.es_joint_hi
                    <= r["es_joint_upper_ceiling_bp"] + 1e-8
                )
    report = pd.DataFrame(out)
    report.to_csv(DATA / f"{PREFIX}full_calendar.csv", index=False)
    impacts = impact_calendar()
    zero = (
        impacts.query("eta==0 and method!='daily'")
        .set_index(["names", "method"])
        .sort_index()
    )
    reference = (
        report.query("family=='mechanical' and block==6")
        .set_index(["names", "method"])
        .sort_index()
    )
    fields = [
        "net_gain_floor_bp",
        "net_gain_ceiling_bp",
        "daily_es95_bp",
        "alt_es95_bp",
    ]
    pd.testing.assert_index_equal(zero.index, reference.index)
    np.testing.assert_allclose(zero[fields], reference[fields], atol=1e-8, rtol=0)
    impacts.to_csv(DATA / f"{PREFIX}full_impact.csv", index=False)
    chosen = (
        report[report.family.eq("frozen_selector")]
        .rename(columns={"method": "selected"})
        .merge(picks, on=["names", "selected"])
    )
    chosen["point_for_all_credits"] = (chosen.net_gain_floor_bp > 1e-8) & (
        chosen.es_change_bp <= chosen.allowance_bp + 1e-8
    )
    chosen["joint_for_all_credits"] = (chosen.net_joint_lower_floor_bp > 1e-8) & (
        chosen.es_joint_upper_ceiling_bp <= chosen.allowance_bp + 1e-8
    )
    assert len(chosen) == 2 * len(picks)
    chosen.to_csv(DATA / f"{PREFIX}full_selection.csv", index=False)
    print(
        report.query("family=='targeted'")[
            [
                "names",
                "block",
                "net_gain_floor_bp",
                "net_gain_ceiling_bp",
                "es_change_bp",
                "net_joint_lower_floor_bp",
                "es_joint_upper_ceiling_bp",
                "mark_es_upper_bp",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
