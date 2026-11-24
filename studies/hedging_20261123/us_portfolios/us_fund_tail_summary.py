"""Recompute paired full-book admission results and conditional one-night forecast checks."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd
from style_calendar_bounds import simultaneous
from tail_attribution import tail_weights
from us_portfolios.us_fund_tail import METHODS
from us_portfolios.us_fund_tail_study import read, save
from us_portfolios.us_persistent_summary import read as persistent
from us_risk.us_renewal import YEARS, summary_row
from us_risk.us_renewal_summary import compare


def train():
    w = read("2013_windows")
    metrics = {m: summary_row(w[w.method.eq(m)]) for m in METHODS}
    rows = []
    for allowance in (0.0, 1.0, 5.0):
        feasible = [
            m
            for m in METHODS
            if max(metrics[m]["es_mid_bp"], metrics[m]["es_ask_bp"]) <= allowance + 1e-8
        ]
        chosen = max(feasible, key=lambda m: metrics[m]["net_gain_bp"])
        rows.extend(
            dict(method=m, allowance=allowance, chosen=m == chosen, **r)
            for m, r in metrics.items()
        )
    return save("selection", pd.DataFrame(rows))


def diagnostics(x, period, n):
    out = []
    weights = tail_weights(x.base_next_loss_bp)
    for name, mask in dict(
        all=np.ones(len(x), bool),
        admitted=x.both_pass,
        declined=~x.both_pass,
        flat_pass_only=x.flat_pass & ~x.both_pass,
    ).items():
        subset = x[mask]
        mass = weights[mask].sum()
        out.append(
            dict(
                period=period,
                names=n,
                decision=name,
                opportunities=len(subset),
                book_dates=subset.start.nunique(),
                distinct_sessions=subset.session.nunique(),
                next_net_bp=subset.fund_next_net_bp.mean(),
                next_gross_bp=subset.fund_next_gross_bp.mean(),
                next_cost_bp=subset.fund_next_cost_bp.mean(),
                unfilled=(~subset.entry_filled).sum(),
                residual_pairs=subset.remaining_difference.ne(0).sum(),
                tail_share=mass,
                net_in_common_tail_bp=(weights[mask] @ subset.fund_next_net_bp / mass)
                if mass
                else np.nan,
                flat_forecast_es_bp=subset.flat_es_bp.mean(),
                vix_forecast_es_bp=subset.vix_es_bp.mean(),
                flat_tail_gross_bp=subset.flat_tail_gross_bp.mean(),
                vix_tail_gross_bp=subset.vix_tail_gross_bp.mean(),
                flat_reordering_bp=subset.flat_reordering_bp.mean(),
                vix_reordering_bp=subset.vix_reordering_bp.mean(),
            )
        )
    return out


def summarize():
    windows, calendars, decisions = [], [], []
    for y in YEARS:
        w, c, p = read(f"{y}_windows"), read(f"{y}_coverage"), read(f"{y}_nights")
        keys = ["start", "names", "method"]
        old = persistent(f"{y}_windows")
        prev = old[old.method.isin(METHODS[:3])].set_index(keys).sort_index()
        new = w[w.method.isin(METHODS[:3])].set_index(keys).sort_index()
        pd.testing.assert_index_equal(prev.index, new.index)
        for field in [
            "net_gain_bp",
            "alt_pnl_bp",
            "cost_saved_bp",
            "etf_tickets",
            "tickets",
            "etf_gain_bp",
            "rejected",
        ]:
            np.testing.assert_allclose(prev[field], new[field], rtol=0, atol=2e-7)
        orig = persistent(f"{y}_coverage")[c.columns]
        pd.testing.assert_frame_equal(c, orig)
        assert not p.duplicated(["start", "names", "session"]).any()
        for shock in ("flat", "vix"):
            np.testing.assert_allclose(
                p[f"{shock}_es_bp"],
                p.expected_cost_bp
                - p[f"{shock}_tail_gross_bp"]
                + p[f"{shock}_reordering_bp"],
                atol=1e-7,
            )
        nominal = w[w.method.eq("daily")].set_index(["start", "names"]).nominal_usd
        capital = nominal.loc[
            pd.MultiIndex.from_frame(p[["start", "names"]])
        ].to_numpy()
        assert p.both_pass.eq(
            p.flat_pass & p.vix_es_bp.le(1e-8 * 10000 / capital)
        ).all()
        windows.append(w)
        calendars.append(c)
        decisions.append(p)
    w, c, p = (
        pd.concat(windows),
        pd.concat(calendars).rename(columns={"start": "signal"}),
        pd.concat(decisions),
    )
    periods = {str(y): [y] for y in YEARS}
    periods.update(early=[2014, 2015], late=[2019, 2021, 2023, 2025])
    sums, caps, diagnosis = [], [], []
    for period, ys in periods.items():
        g = w[w.year.isin(ys)]
        cal = c[c.year.isin(ys)]
        for (n, m), sample in g.groupby(["names", "method"]):
            score = summary_row(sample)
            sums.append(
                dict(
                    period=period,
                    names=n,
                    method=m,
                    planned=cal.names.eq(n).sum(),
                    **score,
                    proposals=sample.proposal_days.sum(),
                    admitted=sample.accepted_days.sum(),
                    books_trading=sample.etf_tickets.gt(0).sum(),
                    fund_fills=sample.etf_tickets.sum(),
                    fund_gross_bp=sample.etf_gain_bp.mean(),
                    fund_net_bp=sample.incremental_net_bp.mean(),
                    fund_trade_bp=sample.fund_trading_cost_bp.mean(),
                    fund_carry_bp=sample.incremental_funding_bp.mean(),
                    final_fund_shares=sample.terminal_fund_shares.sum(),
                )
            )
        for n, x in p[p.year.isin(ys)].groupby("names"):
            diagnosis.extend(diagnostics(x, period, n))
        if period not in ("early", "late"):
            continue
        chosen = read("selection").query("chosen and allowance==0").method.item()
        for family, method in (("primary", "gate_both"), ("training_selected", chosen)):
            tests = pd.concat(
                [
                    compare(g, method, ref, quote)
                    for ref in METHODS[:3]
                    for quote in ("ask", "mid")
                ]
            )
            for block in (3, 6):
                bounds = simultaneous(
                    tests,
                    cal,
                    block,
                    ["names", "reference", "quote"],
                    require_joint_coverage=True,
                    strata_column="year",
                )
                caps.append(bounds.assign(period=period, family=family, method=method))
    save("summary", pd.DataFrame(sums))
    save("bounds", pd.concat(caps))
    save("forecast_checks", pd.DataFrame(diagnosis))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["train", "summarize"])
    if parser.parse_args().action == "train":
        print(
            train()
            .query("chosen")[
                ["allowance", "method", "net_gain_bp", "es_mid_bp", "es_ask_bp"]
            ]
            .to_string(index=False)
        )
    else:
        summarize()
