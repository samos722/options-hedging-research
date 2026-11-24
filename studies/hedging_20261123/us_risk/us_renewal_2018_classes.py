"""Exact NYSE TAQ Master root-space-suffix identities on previously unpriced rows."""

from functools import lru_cache

import pandas as pd
from us_portfolios.us_joint_data_taq import read_snapshot
from us_market_data.us_long_pool import CACHE
from us_market_data.us_long_validation import raw
from us_option_pilot import cached
from us_market_data.us_style_checks import source_csv


@lru_cache(maxsize=4)
def snapshot(start):
    base = CACHE / "2018"
    root = base / start / "taq"
    supplement = base / start / "renewal_class"
    t = read_snapshot(start, base).copy()
    original = t.mid.notna().copy()
    t["class_source"] = False
    if t.verified_map.all():
        return t
    _, _, _, _, funds, assets, _ = raw(start)
    links = source_csv(root, "link")
    for day, g in t.loc[~t.verified_map].groupby("date"):
        tag = day.replace("-", "")
        master = source_csv(root, "master_" + tag)
        info = assets.loc[assets.date.eq(day)].set_index("permno")
        candidates = []
        for i, r in g.iterrows():
            if r.permno in funds.permno.values or r.permno not in info.index:
                continue
            s = info.loc[r.permno]
            m = master[master.cusip.str[:8].eq(s.cusip)]
            if len(m) != 1:
                continue
            m = m.iloc[0]
            fields = m.symbol_15.split()
            if len(fields) != 2 or not all(f.isalpha() and f.isupper() for f in fields):
                continue
            stem, ext = fields
            if (
                m.cta_symbol != s.ticker
                or stem + ext != s.ticker
                or m.sec_type != "A"
                or m.test_symbol_flag != "N"
            ):
                continue
            link = links[links.date.eq(day) & links.permno.eq(r.permno)]
            if len(link) and not (
                len(link) == 1
                and link.iloc[0].sym_root == stem
                and link.iloc[0].sym_suffix == ext
                and link.iloc[0].ncusip == s.cusip
                and link.iloc[0].ticker == s.ticker
            ):
                continue
            candidates.append((i, stem, ext, s.ticker, s.cusip, m.cusip))
        if not candidates:
            continue
        tickers = sorted({x[3] for x in candidates})
        cusips = sorted({x[4] for x in candidates})
        mm = cached(
            "class_master_" + tag,
            f"""SELECT date,symbol_15,cta_symbol,cusip,sec_type,test_symbol_flag
            FROM taqm_2018.mastm_{tag} WHERE cta_symbol=ANY(%s) OR replace(symbol_15,' ','')=ANY(%s)
            OR left(cusip,8)=ANY(%s) ORDER BY symbol_15""",
            (tickers, tickers, cusips),
            supplement,
        )
        wanted = []
        for row in candidates:
            i, stem, ext, ticker, c8, c9 = row
            b = mm[
                mm.cta_symbol.eq(ticker)
                | mm.symbol_15.str.replace(" ", "", regex=False).eq(ticker)
                | mm.cusip.str[:8].eq(c8)
            ]
            if len(b) != 1:
                continue
            bb = b.iloc[0]
            if (
                bb.date,
                bb.cusip,
                bb.cta_symbol,
                bb.symbol_15.split(),
                bb.sec_type,
                bb.test_symbol_flag,
            ) == (day, c9, ticker, [stem, ext], "A", "N"):
                wanted.append(row)
        if not wanted:
            continue
        # SIP trades and NBBO use exact root AND suffix fields. Count all distinct
        # economic quote states at the latest admissible nanosecond before filtering.
        qt = cached(
            "class_nbbo_" + tag,
            f"""WITH recent AS (
             SELECT sym_root,sym_suffix,time_m,time_m_nano,best_bid,best_ask,best_bidsizeshares,best_asksizeshares,
             trim(qu_cond) qu_cond,trim(nbbo_qu_cond) nbbo_qu_cond,qu_source,natbbo_ind,
             dense_rank() OVER (PARTITION BY sym_root,sym_suffix ORDER BY time_m DESC,time_m_nano DESC NULLS FIRST) AS r
             FROM taqm_2018.complete_nbbo_{tag} WHERE sym_root=ANY(%s) AND sym_suffix=ANY(%s)
             AND time_m>='15:44:00' AND (time_m<'15:45:00' OR (time_m='15:45:00' AND time_m_nano=0)))
             SELECT * FROM recent WHERE r=1 ORDER BY sym_root,sym_suffix,time_m,time_m_nano,best_bid,best_ask""",
            (sorted({x[1] for x in wanted}), sorted({x[2] for x in wanted})),
            supplement,
            timeout_seconds=300,
        )
        for i, stem, ext, _, _, _ in wanted:
            q = qt[qt.sym_root.eq(stem) & qt.sym_suffix.eq(ext)].drop_duplicates()
            if len(q) != 1:
                continue
            row = q.iloc[0]
            age = (
                pd.Timedelta("15:45:00") - pd.Timedelta(row.time_m)
            ).total_seconds() - float(row.time_m_nano) * 1e-9
            mid = (row.best_ask + row.best_bid) / 2
            if not (
                0 <= age <= 60
                and row.qu_cond == "R"
                and (pd.isna(row.nbbo_qu_cond) or row.nbbo_qu_cond in ("R", "RR"))
                and row.best_ask >= row.best_bid > 0
                and min(row.best_asksizeshares, row.best_bidsizeshares) > 0
                and (row.best_ask - row.best_bid) / mid <= 0.02
            ):
                continue
            assert pd.isna(t.loc[i, "mid"])
            t.loc[i, ["age_sec", "mid", "verified_map", "class_source"]] = [
                age,
                mid,
                True,
                True,
            ]
    assert (t.mid.notna() == (original | t.class_source)).all()
    return t
