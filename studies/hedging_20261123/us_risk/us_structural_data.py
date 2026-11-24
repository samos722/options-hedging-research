"""Frozen fixed-book calendars and dual-source opening industry codes."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from delta_bands import DATA
from provider_audit import OUT
from split_policy import HERE
from us_portfolios.us_industry_study import PAIRS, instruments, raw as sector_raw
from us_option_pilot import cached
from us_risk.us_tail_fee_study import records

GROUP = ["names", "portfolio", "size_rule", "funds"]
KEY = ["year", "start", *GROUP]
SQL = """WITH want AS (
    SELECT * FROM unnest(%s::date[], %s::integer[]) AS holding(day,permno))
    SELECT w.day,w.permno,d.siccd AS daily_sic,n.siccd AS legacy_sic,n.namedt AS legacy_start,n.nameendt AS legacy_end,
           h.siccd AS history_sic,h.secinfostartdt AS namedt,h.secinfoenddt AS nameendt
    FROM want w LEFT JOIN crsp.dsf_v2 d ON w.permno=d.permno AND w.day=d.dlycaldt
    LEFT JOIN crsp.dsenames n ON w.permno=n.permno AND w.day BETWEEN n.namedt AND n.nameendt
    LEFT JOIN crsp.stksecurityinfohist h ON w.permno=h.permno AND w.day BETWEEN h.secinfostartdt AND h.secinfoenddt
    ORDER BY w.day,w.permno,n.namedt,n.nameendt,h.secinfostartdt,h.secinfoenddt"""


def sector_books():
    from us_market_data.us_style_pool import starts, dates_for

    cov = pd.read_csv(HERE / "us_industry_preclose_coverage.csv").set_index(
        ["start", "book", "names"]
    )
    for start in starts():
        _, sector, matched, *_ = sector_raw(start)
        for n in (50, 100):
            panels = {}
            info = {
                label: cov.loc[start, label, n].status
                for label in ("concentrated", "matched")
            }
            if all(s == "complete" for s in info.values()):
                for label, ids in (("concentrated", sector), ("matched", matched)):
                    for pair in PAIRS:
                        z = instruments(start, ids[:n], pair, "preclose")
                        assert (
                            z.market_status == "complete"
                            and z.preclose_ready
                            and z.etf_preclose_ready
                        )
                        # Opening and per-day valuation are held to the same threshold as the US OI books.
                        difference = (z.stock_close - z.om_stock_close).abs().to_numpy()
                        if (
                            not np.isfinite(difference).all()
                            or difference.max() > 0.01000001
                        ):
                            info[label] = "stock_close_unverified"
                        panels[label, pair] = z
            joint = all(s == "complete" for s in info.values())
            shared_fallback = joint and not all(
                p.history_complete for p in panels.values()
            )
            for label in info:
                for pair in PAIRS:
                    for sizing in ("one_contract", "existing_fixed_total"):
                        z = panels.get((label, pair)) if joint else None
                        lots = None
                        if z is not None:
                            unit = 100 * z.stock_mid.iloc[0].to_numpy()
                            lots = (
                                np.ones(n)
                                if sizing == "one_contract"
                                else np.maximum(1, np.floor(5e6 / n / unit + 0.5))
                            )
                        yield (
                            dict(
                                year=2022,
                                start=start,
                                terminal=dates_for(start)[0][-1],
                                names=n,
                                portfolio=label,
                                size_rule=sizing,
                                funds="_".join(pair),
                                original_status=info[label],
                                status=(
                                    "complete"
                                    if joint
                                    else info[label]
                                    if info[label] != "complete"
                                    else "matched_book_unavailable"
                                ),
                                shared_fallback=shared_fallback,
                            ),
                            z,
                            lots,
                        )


def books(year):
    if year == 2022:
        yield from sector_books()
        return
    common = dict(
        year=year,
        portfolio="high_large",
        size_rule="oi_10pct",
        funds="SPY_QQQ",
        shared_fallback=False,
    )
    if year == 2023:
        from us_market_data.us_later_source_2023 import stream

        for start, n, z, lots, status in stream():
            yield (
                common
                | dict(
                    start=start,
                    names=n,
                    terminal=status["terminal"],
                    status=status["status"],
                    original_status=status["strict_status"],
                ),
                z,
                lots,
            )
        return
    for meta, z, lots in records(year):
        yield common | meta, z, lots


def verified_codes(rows):
    result = (
        rows.drop_duplicates(["day", "permno"])
        .set_index(["day", "permno"])
        .sort_index()
    )
    single = ~rows.duplicated(["day", "permno"], keep=False)
    unit = rows[single].set_index(["day", "permno"]).reindex(result.index)
    day = unit.index.get_level_values("day")
    lo = pd.to_datetime(unit.namedt, errors="coerce")
    hi = pd.to_datetime(unit.nameendt, errors="coerce")
    a, b = unit.daily_sic, unit.history_sic
    valid = (
        a.between(100, 9899)
        & b.between(100, 9899)
        & (a // 100).eq(b // 100)
        & (
            unit.legacy_start.isna()
            | (
                (unit.legacy_sic // 100).eq(a // 100)
                & unit.legacy_sic.between(100, 9899)
            )
        )
        & lo.le(pd.to_datetime(day))
        & hi.ge(pd.to_datetime(day))
    )
    return (a // 100).where(valid, -1).astype(int).rename("sic2")


def classifications(year, market_books):
    wanted = sorted(
        {
            (row["start"], int(pid))
            for row, z, _ in market_books
            if row["status"] == "complete"
            for pid in z.names
        }
    )
    days, issuers = zip(*wanted)
    data = cached(
        "opening_sic_legacy_and_ciz",
        SQL,
        (list(days), list(issuers)),
        OUT / "us_structural_sic" / str(year),
    )
    assert set(zip(data.day, data.permno)) == set(wanted)
    return verified_codes(data)


def prepare(year):
    panels = list(books(year))
    codes = classifications(year, panels)
    audit = []
    for meta, z, _ in panels:
        row = dict(meta)
        if row["status"] == "complete":
            values = codes.loc[meta["start"]].reindex(z.names)
            assert values.notna().all()
            counts = values[values >= 0].value_counts()
            row.update(
                verified_sic_names=int((values >= 0).sum()),
                recognized_sic_groups=len(counts),
                within_group_names=int(counts[counts >= 2].sum()),
                largest_group=int(counts.max()) if len(counts) else 0,
            )
        audit.append(row)
    c = pd.DataFrame(audit)
    assert not c.duplicated(KEY).any()
    c.to_csv(DATA / f"us_structural_{year}_coverage.csv", index=False)
    return panels, codes


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("year", type=int)
    y = p.parse_args().year
    panels, codes = prepare(y)
    print(
        y,
        len(panels),
        "scheduled book configurations;",
        len(codes),
        "unique date-issuers;",
        sum(codes >= 0),
        "classified",
    )
