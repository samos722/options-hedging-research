"""Run stock-specific center-reset half-widths on signed US fixed books."""

from argparse import ArgumentParser
from functools import partial
from unittest.mock import patch
import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from portfolio_methods.renewal_band import band_widths
from us_band import decide
from us_bands.us_guard_study import risks
from us_joint_run import replay
from us_tail_fee import StockExecutionMarket
from us_risk.us_tail_fee_study import records

MULTIPLES = {"quarter": 0.25, "one": 1.0, "four": 4.0}
PRIMARY = ("daily", "band02", "renew_one", "renew_four", "renew_quarter")
YEARS = (2013, 2014, 2015, 2019, 2021, 2023, 2025)


def save(tag, frame):
    frame.to_csv(DATA / f"us_renewal_{tag}.csv", index=False, float_format="%.13g")
    return frame


def read(tag):
    return pd.read_csv(DATA / f"us_renewal_{tag}.csv")


def source(year):
    if year in (2013, 2014, 2015, 2023):
        if year == 2023:
            from us_market_data.us_later_source_2023 import stream

            items = stream()
        else:
            from us_market_data.us_earlier_source import stream

            items = stream(year)
        for start, n, z, qty, meta in items:
            yield (
                dict(
                    start=start,
                    names=n,
                    terminal=meta["terminal"],
                    status=meta["status"],
                ),
                z,
                qty,
            )
    else:
        yield from records(year)


def cost_inputs(m, k, info, history_gamma):
    n = m.n
    spot, _, limit, half, _ = info
    spot, limit, half = spot[:n], limit[:n], half[:n]
    sigma, adv = m.sigma[k, :n], m.adv[k - 1, :n]
    gamma = history_gamma[k - 1] * m.splits[k, :n]
    linear = spot * (half + m.costs.slippage_rate)
    ratio = np.divide(spot, adv, out=np.zeros(n), where=adv > 0)
    d = m.eta * sigma * spot * np.sqrt(ratio)
    return (
        100 * m.contracts[k],
        gamma,
        spot,
        sigma,
        m.costs.minimum,
        m.costs.per_share,
        linear,
        d,
    ), limit > 0


class RenewalPolicy:
    def __init__(self, gamma):
        self.gamma = np.asarray(gamma, float)
        self.cache = {}
        self.features = []

    def widths(self, m, k, info, tag):
        key = (k, tag)
        if key not in self.cache:
            inputs, eligible = cost_inputs(m, k, info, self.gamma)
            widths, anchor = band_widths(
                *inputs, multiple=MULTIPLES[tag], eligible=eligible
            )
            valid = np.isfinite(widths)
            lo, median, hi = (
                np.quantile(widths[valid], [0.1, 0.5, 0.9])
                if valid.any()
                else (0.0, 0.0, 0.0)
            )
            self.features.append(
                dict(
                    date=m.dates[k].date().isoformat(),
                    tag=tag,
                    n_valid=valid.sum(),
                    anchor=anchor,
                    width_p10=lo,
                    width_p50=median,
                    width_p90=hi,
                )
            )
            self.cache[key] = np.where(valid, widths, 0), np.where(valid, median, 0)
        return self.cache[key]

    def order(self, m, k, book, info, scene, budget, ref, daily, *, tag, uniform):
        widths = self.widths(m, k, info, tag)[int(uniform)]
        return decide(m, k, book, info, scene, budget, ref, daily, width=widths)


def book(z, qty, *, study_controls=True):
    from us_fixed_book import endpoint_valuations

    z.block_unknown_capacity = True
    m = StockExecutionMarket(z, qty)
    policy = RenewalPolicy(z.gamma)
    rules = {"band02": partial(decide, width=0.02)}
    for tag in MULTIPLES if study_controls else ("four",):
        for label, uniform in (
            (("renew", False), ("uniform", True))
            if study_controls
            else (("renew", False),)
        ):
            rules[f"{label}_{tag}"] = partial(policy.order, tag=tag, uniform=uniform)
    w, j, trace = replay(
        m,
        "preclose",
        debug=True,
        fallback=True,
        method_budgets=dict.fromkeys(["daily", *rules], 0),
        session_rules=rules,
    )
    w = w.merge(risks(m, j, trace), on="method", validate="one_to_one")
    mark = endpoint_valuations(m, w).query("convention == 'both_ask'").common_shift_bp
    assert mark.nunique() == 1
    w["both_ask_shift_bp"] = mark.iloc[0]
    np.testing.assert_allclose(
        w.net_gain_bp, w.gross_holding_gain_bp + w.cost_saved_bp, atol=5e-8
    )
    assert not w.etf_tickets.any()
    return w, pd.DataFrame(policy.features)


def run(year):
    coverage, windows, features = [], [], []
    with patch(
        "us_option_pilot.connect",
        side_effect=AssertionError("use audited local sources only"),
    ):
        for meta, z, qty in source(year):
            keys = dict(
                start=str(meta["start"]),
                terminal=str(meta["terminal"]),
                names=meta["names"],
                year=year,
            )
            coverage.append(keys | {"status": meta["status"]})
            if meta["status"] != "complete":
                continue
            w, f = book(z, qty)
            windows.append(w.assign(**keys))
            features.append(f.assign(**keys))
    windows = pd.concat(windows, ignore_index=True)
    c = pd.DataFrame(coverage)
    assert not c.duplicated(["start", "names"]).any()
    assert len(windows) == 8 * c.status.eq("complete").sum()
    save(f"{year}_coverage", c)
    save(f"{year}_windows", windows)
    save(f"{year}_widths", pd.concat(features, ignore_index=True))
    print(
        year,
        c.groupby("names")
        .status.agg(["size", lambda x: x.eq("complete").sum()])
        .to_string(),
    )


def summary_row(g):
    shift = g.both_ask_shift_bp
    base, alt = -g.daily_pnl_bp, -g.alt_pnl_bp
    b, a, bq, aq = top_mean(np.stack([base, alt, base + shift, alt + shift]))
    return dict(
        windows=len(g),
        net_gain_bp=g.net_gain_bp.mean(),
        saved_bp=g.cost_saved_bp.mean(),
        holding_bp=g.gross_holding_gain_bp.mean(),
        es_mid_bp=a - b,
        es_ask_bp=aq - bq,
        daily_es_mid_bp=b,
        alt_es_mid_bp=a,
        daily_es_ask_bp=bq,
        alt_es_ask_bp=aq,
        tickets_saved=(g.daily_tickets - g.tickets).mean(),
        tracking_rms_bp=np.sqrt(np.mean(g.gross_holding_gain_bp**2)),
        peak_debt_pct=g.alt_peak_debt_pct.max(),
        common_stress_bp=g.common_relative.max(),
        rejected=g.rejected.sum(),
        **{
            f"{k}_saved_bp": g[f"{k}_saved_bp"].mean()
            for k in ["commission", "equity_spread", "impact", "funding", "slippage"]
        },
    )


def train():
    w = read("2013_windows")
    rows = {m: summary_row(w[w.method.eq(m)]) for m in PRIMARY}
    out = []
    for allowance in [0.0, 1.0, 5.0]:
        feasible = [
            m
            for m in PRIMARY
            if max(rows[m]["es_mid_bp"], rows[m]["es_ask_bp"]) <= allowance + 1e-8
        ]
        chosen = max(feasible, key=lambda m: round(rows[m]["net_gain_bp"], 10))
        for name in PRIMARY:
            out.append(
                dict(
                    allowance=allowance,
                    method=name,
                    chosen=name == chosen,
                    feasible=name in feasible,
                    **rows[name],
                )
            )
    return save("selection", pd.DataFrame(out))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["replay", "train"])
    ap.add_argument("year", type=int, nargs="?", choices=YEARS)
    args = ap.parse_args()
    if args.action == "replay":
        if args.year is None:
            ap.error("replay requires a year")
        run(args.year)
    else:
        print(
            train()
            .query("chosen")[
                ["allowance", "method", "net_gain_bp", "es_mid_bp", "es_ask_bp"]
            ]
            .to_string(index=False)
        )
