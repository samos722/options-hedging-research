"""Identify whole-calendar gain and ES differences from paired losses with incomplete endpoints."""

import numpy as np
import pandas as pd
from delta_bands import DATA
from split_policy import HERE
from us_calendar_fee import save
from us_risk.us_missing_tail import envelope, upper_tail_sum

LATE = (2019, 2021, 2023, 2025)


def census():
    frames = []
    for year in LATE:
        w = pd.read_csv(DATA / f"us_paired_tv_{year}_coverage.csv")
        if year == 2023:
            cap = pd.read_csv(HERE / "us_later_source_2023_coverage.csv").rename(
                columns={"formation_status": "formation"}
            )
        else:
            cap = (
                pd.read_csv(HERE / f"us_long_{year}_capacity.csv")
                .query("size_rule=='oi_10pct'")
                .rename(columns={"status": "formation"})
            )
        c = w.merge(
            cap[["start", "names", "formation"]],
            on=["start", "names"],
            how="left",
            validate="one_to_one",
        )
        assert c.formation.isin(
            ["formed", "insufficient_issuers", "outside_source_dates"]
        ).all()
        assert c.loc[c.status.eq("complete"), "formation"].eq("formed").all()
        frames.append(c)
    return pd.concat(frames, ignore_index=True)


def critical(b, a, m, allowance):
    if m == 0:
        return np.nan
    h = (len(b) + m) * 0.05
    t = np.unique(np.r_[np.arange(m + 1), h - np.arange(int(np.ceil(h)) + 1)])
    t = t[(t >= 0) & (t <= min(m, h))]
    offsets = np.array([upper_tail_sum(a, h - v) - upper_tail_sum(b, h - v) for v in t])
    if offsets[0] > h * allowance + 1e-10:
        return np.nan
    bound = np.min((h * allowance - offsets[t > 0]) / t[t > 0])
    return max(0.0, bound) if bound >= -1e-10 else np.nan


def analyze(c, w, label):
    rows = []
    for (n, unit, floor), g in w.groupby(["names", "per_share", "minimum"]):
        cc = c[c.names.eq(n)]
        observed = len(g)
        assert observed == cc.status.eq("complete").sum()
        formed = int(cc.formation.eq("formed").sum())
        potential = int(cc.formation.eq("outside_source_dates").sum())
        T = float(g.net_gain_bp.sum())
        for extra in range(potential + 1):
            total = formed + extra
            missing = total - observed
            h = total * 0.05
            for mark in ("mid", "both_ask"):
                shift = g.shift_bp.to_numpy() if mark == "both_ask" else 0.0
                b = g.daily_loss_bp.to_numpy() + shift
                a = g.alt_loss_bp.to_numpy() + shift
                caps = [critical(b, a, missing, eps) for eps in [0.0, 1.0]]
                for M in (0.0, 0.25, 0.5, 1.0, 2.0, 5.0):
                    hi, v = envelope(b, a, missing, M, h)
                    inv, _ = envelope(a, b, missing, M, h)
                    for eps, cap in zip((0.0, 1.0), caps):
                        good = hi <= eps + 1e-9
                        assert (
                            good == (np.isfinite(cap) and M <= cap + 1e-9)
                            or not missing
                        )
                        rows.append(
                            dict(
                                source_scope=label,
                                names=n,
                                per_share=unit,
                                minimum=floor,
                                valuation=mark,
                                scheduled=len(cc),
                                observed=observed,
                                known_formed=formed,
                                known_unformed=len(cc) - formed - potential,
                                unknown_formation=potential,
                                extra_assumed_formed=extra,
                                all_formed=total,
                                unvalued=missing,
                                tail_mass=h,
                                missing_abs_gain_cap_bp=M,
                                mean_lower_bp=(T - missing * M) / total,
                                mean_upper_bp=(T + missing * M) / total,
                                unknown_mean_at_break_even_bp=-T / missing
                                if missing
                                else np.nan,
                                es_lower_bp=-inv,
                                es_upper_bp=hi,
                                maximum_missing_tail_share=v / h,
                                allowance_bp=eps,
                                largest_M_preserving_es_bp=cap,
                                both_guaranteed=good and T - missing * M > 1e-8,
                            )
                        )
    return pd.DataFrame(rows)


def main():
    c = census()
    w = pd.concat(
        [pd.read_csv(DATA / f"us_calendar_fee_{y}.csv.gz") for y in LATE]
    ).query(
        "(per_share==0 and minimum==0) or (per_share==.005 and minimum==.35)",
        engine="python",
    )
    r = pd.read_csv(DATA / "us_calendar_fee_recovered.csv.gz")
    r = r[r.per_share.eq(0) | r.minimum.eq(0.35)]
    rec = (
        r[["signal", "names"]]
        .drop_duplicates()
        .rename(columns={"signal": "start"})
        .assign(recovered=True)
    )
    expanded = c.merge(rec, on=["start", "names"], how="left", validate="one_to_one")
    hit = expanded.recovered.eq(True)
    assert hit.sum() == len(rec) and expanded.loc[hit, "formation"].eq("formed").all()
    assert expanded.loc[hit, "status"].eq("stock_quote_activity").all()
    expanded.loc[hit, "status"] = "complete"
    more = pd.read_csv(DATA / "us_calendar_fee_identified.csv.gz")
    more = more[more.per_share.eq(0) | more.minimum.eq(0.35)]
    keys = set(zip(more.signal, more.names))
    flag = pd.Series(
        [(s, n) in keys for s, n in zip(expanded.start, expanded.names)],
        index=expanded.index,
    )
    assert (
        flag.sum() == len(keys)
        and expanded.loc[flag, "formation"].eq("formed").all()
        and not expanded.loc[flag, "status"].eq("complete").any()
    )
    full = expanded.copy()
    full.loc[flag, "status"] = "complete"
    result = pd.concat(
        [
            analyze(c, w, "original"),
            analyze(expanded, pd.concat([w, r]), "certified_supplement"),
            analyze(full, pd.concat([w, r, more]), "identified_endpoints"),
        ],
        ignore_index=True,
    )
    coverage = c.copy()
    coverage["endpoint_evidence"] = np.select(
        [coverage.status.eq("complete"), hit, flag],
        ["original", "closing_source", "contract_or_endpoint"],
        default="unresolved",
    )
    coverage.to_csv(DATA / "us_calendar_fee_calendar.csv", index=False)
    save(result, "missing")
    print(
        result.query(
            "extra_assumed_formed==0 and missing_abs_gain_cap_bp==1 and allowance_bp==0 and valuation=='mid'"
        )[
            [
                "names",
                "per_share",
                "minimum",
                "observed",
                "known_formed",
                "unknown_formation",
                "unknown_mean_at_break_even_bp",
                "es_upper_bp",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
