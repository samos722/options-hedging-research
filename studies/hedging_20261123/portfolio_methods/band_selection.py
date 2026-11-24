"""Select on completed training windows; evaluate each fixed portfolio-style policy in the next year."""

from argparse import ArgumentParser
import numpy as np
import pandas as pd

from conditional_tail_policy import top_mean
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous

STYLE = ["names", "adv_band", "cap_band"]
POLICIES = ["alternate", "band02", "band05", "band10", "band05_es"]
ALLOWANCE = (0.0, 5.0, 10.0, 25.0)
EPS = 1e-8


def planned(market, year):
    if market == "us":
        raw = pd.read_csv(HERE / f"us_long_{year}_capacity.csv")
        return (
            raw[raw.horizon_within_source][["start", "terminal"]]
            .drop_duplicates()
            .rename(columns={"start": "signal"})
        )
    raw = pd.read_csv(HERE / "china_reentry_calendar.csv")
    return raw[raw.signal.str.startswith(str(year))][["signal", "terminal"]]


def ledger(market, year):
    if market == "us":
        w = pd.read_csv(DATA / f"us_band_{year}_windows.csv.gz").rename(
            columns={
                "start": "signal",
                "tickets": "alt_fills",
                "gross_holding_gain_bp": "holding_gain_bp",
                "daily_tickets": "daily_fills",
            }
        )
        w = w.assign(daily_loss_bp=-w.daily_pnl_bp, alt_loss_bp=-w.alt_pnl_bp)
    else:
        w = pd.read_csv(DATA / f"china_band_windows_{year}.csv.gz").rename(
            columns={"D_bp": "shortfall_bp"}
        )
        w["holding_gain_bp"] = -w.shortfall_bp
    w = w[w.method.isin(POLICIES)]
    assert len(w.groupby(STYLE + ["signal"])) * len(POLICIES) == len(w)
    assert not w.duplicated(STYLE + ["signal", "method"]).any()
    np.testing.assert_allclose(
        w.net_gain_bp, w.daily_loss_bp - w.alt_loss_bp, rtol=0, atol=2e-8
    )
    return w


def training(market, y0, y1):
    cutoff = planned(market, y1).signal.min()
    c = planned(market, y0).query("terminal<@cutoff")
    train = ledger(market, y0).query("terminal<@cutoff")
    assert set(train.signal) <= set(c.signal)
    groups = STYLE + ["method"]
    b3 = simultaneous(train, c, 3, groups, require_joint_coverage=True).set_index(
        groups
    )
    b6 = simultaneous(train, c, 6, groups, require_joint_coverage=True).set_index(
        groups
    )
    b = b3[["windows", "net_gain_bp", "es_change_bp"]].copy()
    b["train_tickets"] = train.groupby(groups).alt_fills.mean()
    b["lower_3"] = b3.net_joint_lo
    b["lower_6"] = b6.net_joint_lo
    b["upper_3"] = b3.es_joint_hi
    b["upper_6"] = b6.es_joint_hi
    rows = []
    for key, part in b.reset_index().groupby(STYLE):
        for allowance in ALLOWANCE:
            pts = (part.net_gain_bp > EPS) & (part.es_change_bp <= allowance + EPS)
            for name, eligible in [
                ("point", pts),
                (
                    "joint",
                    pts
                    & (part.lower_3 > EPS)
                    & (part.lower_6 > EPS)
                    & (part.upper_3 <= allowance + EPS)
                    & (part.upper_6 <= allowance + EPS),
                ),
            ]:
                choices = part.loc[eligible]
                baseline = dict(
                    selected="daily",
                    train_net_gain_bp=0.0,
                    train_es_change_bp=0.0,
                    lower_3=0.0,
                    lower_6=0.0,
                    upper_3=0.0,
                    upper_6=0.0,
                )
                if not choices.empty:
                    top = choices[
                        choices.net_gain_bp >= choices.net_gain_bp.max() - EPS
                    ]
                    r = top.sort_values(
                        ["es_change_bp", "train_tickets", "method"]
                    ).iloc[0]
                    baseline = dict(
                        selected=r.method,
                        train_net_gain_bp=r.net_gain_bp,
                        train_es_change_bp=r.es_change_bp,
                        **{
                            f: r[f]
                            for f in ("lower_3", "lower_6", "upper_3", "upper_6")
                        },
                    )
                rows.append(
                    dict(zip(STYLE, key))
                    | baseline
                    | dict(
                        market=market,
                        selector=name,
                        allowance_bp=allowance,
                        train_year=y0,
                        test_year=y1,
                        selection_cutoff=cutoff,
                        train_last_terminal=train[
                            train.names.eq(key[0])
                            & train.adv_band.eq(key[1])
                            & train.cap_band.eq(key[2])
                        ].terminal.max(),
                        train_windows=int(part.windows.iloc[0]),
                        admissible_non_daily=len(choices),
                    )
                )
    return pd.DataFrame(rows)


def evaluate(picks, raw=None):
    market = picks.market.iat[0]
    y = picks.test_year.iat[0]
    if raw is None:
        raw = ledger(market, y)
    c = planned(market, y)
    paired = []
    for choice in picks.itertuples():
        style = (
            raw.names.eq(choice.names)
            & raw.adv_band.eq(choice.adv_band)
            & raw.cap_band.eq(choice.cap_band)
        )
        use = raw.loc[
            style
            & raw.method.eq("band05" if choice.selected == "daily" else choice.selected)
        ].copy()
        if choice.selected == "daily":
            use["alt_loss_bp"] = use.daily_loss_bp
            use["alt_fills"] = use.daily_fills
            use[["net_gain_bp", "cost_saved_bp", "holding_gain_bp"]] = 0.0
        use["selector"] = choice.selector
        use["allowance_bp"] = choice.allowance_bp
        paired.append(use)
    sample = pd.concat(paired, ignore_index=True)
    keys = STYLE + ["selector", "allowance_bp"]
    report = pd.concat(
        [
            simultaneous(sample, c, length, keys, require_joint_coverage=True)
            for length in (3, 6)
        ]
    )
    report = report.drop(columns=["point_pass", "joint_pass"]).merge(
        picks, on=keys, validate="many_to_one"
    )
    report["point_within_budget"] = (report.net_gain_bp > EPS) & (
        report.es_change_bp <= report.allowance_bp + EPS
    )
    report["joint_within_budget"] = (report.net_joint_lo > EPS) & (
        report.es_joint_hi <= report.allowance_bp + EPS
    )
    metrics = (
        sample.groupby(keys)[
            ["cost_saved_bp", "holding_gain_bp", "daily_fills", "alt_fills"]
        ]
        .mean()
        .reset_index()
    )
    losses = []
    for key, part in sample.groupby(keys):
        de, ae = top_mean(part[["daily_loss_bp", "alt_loss_bp"]].to_numpy().T)
        losses.append(dict(zip(keys, key)) | dict(daily_es95_bp=de, alt_es95_bp=ae))
    out = report.merge(metrics, on=keys, validate="many_to_one").merge(
        pd.DataFrame(losses), on=keys, validate="many_to_one"
    )
    np.testing.assert_allclose(
        out.alt_es95_bp - out.daily_es95_bp, out.es_change_bp, atol=1e-8
    )
    return out


def run(market, train_only=False):
    y0, y1 = (2020, 2021) if market == "us" else (2024, 2025)
    choices = training(market, y0, y1)
    path = DATA / f"{market}_band_frozen_selection.csv"
    if path.exists():
        saved = pd.read_csv(path)
        pd.testing.assert_frame_equal(
            saved, choices, check_dtype=False, rtol=1e-12, atol=1e-12
        )
    else:
        choices.to_csv(path, index=False)
    if not train_only:
        out = evaluate(choices)
        out.to_csv(DATA / f"{market}_band_forward_selection.csv", index=False)
        print(
            market,
            out.query("block==6")
            .groupby(["allowance_bp", "selector"])[
                ["point_within_budget", "joint_within_budget"]
            ]
            .sum()
            .to_string(),
        )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("markets", choices=("us", "china"), nargs="+")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args()
    for market in args.markets:
        run(market, args.train_only)
