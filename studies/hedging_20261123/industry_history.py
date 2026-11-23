"""Verified CSRC publication-dated industry subset; never fill unverified periods.

API: load_industries(dates, codes) -> date x stock dataframe of CSRC-2012 major
industry codes (e.g. C39). Missing labels and dates outside verified intervals
remain pd.NA. A snapshot is usable only AFTER its official publication date and
BEFORE the next known publication; the publication day's intraday timing is
unknown. Current WRDS company labels are not substituted for historical labels.

Raw PDFs, publication-page evidence, parsed observations, SHA manifests, and the 122-date
capacity demonstration stay under the ignored OUT/industry_history directory.
Parsing requires pdfplumber, pypdf and Poppler pdftotext; this run used pdfplumber 0.11.4.
"""
from bisect import bisect_left
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from provider_audit import OUT, connect


CACHE = OUT/"industry_history"
BASE = "https://www.csrc.gov.cn/csrc/c100103/"
# The release page and consecutive entries in the official archive give both
# date boundaries. SHA-256 pins the official attachment retrieved for each.
ARCHIVES = [BASE+"common_list.shtml", BASE+"common_list_2.shtml"]
SOURCES = []
PDF_SHA256 = {}
for quarter, publication, next_publication, article, filename, digest in [
    ("2015Q3", "2015-10-27", "2016-03-04", "1452013", "1616066699533_72958.pdf",
     "3d4a86ee4121c7e069b2b72bbd1e7cd5dc16f589b98f99db8e24c9fb948aa485"),
    ("2015Q4", "2016-03-04", "2016-05-06", "1452012", "1616066698254_18672.pdf",
     "d7105e22a91b39b48fff83894350145be38a8cc1242dcc9a5cd087e517521132"),
    ("2018Q4", "2019-02-12", "2019-04-19", "1452000", "1616066681842_11369.pdf",
     "a783b90505bec4a971d3ac78ce8dba67fd9afbf0087544951642648b25276210"),
    ("2019Q4", "2020-01-10", "2020-04-14", "1451996", "1616066676808_31329.pdf",
     "c7a85040406ab9832ed6e1a531ac0ac09399c022d8aaf28a109b8aa0d6a6ea14"),
    ("2020Q1", "2020-04-14", "2020-07-14", "1451995", "1616066675411_69786.pdf",
     "88bc5dc855ec8282a9275ec92a30577d598f35db44fd36e276c7687c7636d119"),
    ("2020Q2", "2020-07-14", "2020-11-05", "1451994", "1616066674038_28028.pdf",
     "84e1e0382561a4627c6ad7076a57b1d3b51e88192f19b898db0bccaaed10a546"),
    ("2020Q3", "2020-11-05", "2021-01-25", "1447171", "1616066672849_81070.pdf",
     "8fd171823b3593fe0407fa3f8d83caf6809bff0e5a0c89af93e20743745784cb"),
    ("2020Q4", "2021-01-25", "2021-04-14", "1447170", "1616066671097_61196.pdf",
     "755f6dbaa58ecca733f9d3ed501dad12484db164bf4c5e21931e90df3feb9e97"),
    ("2021Q1", "2021-04-14", "2021-07-19", "29a6845e0d0b4912adcc1cdfa5f679eb", "1629362473789_90940.pdf",
     "5023cc4d76e81047559fdfc8042b92c7e1ea2d7bc6bfbf2ee97c8884742661b0"),
    ("2021Q2", "2021-07-19", "2021-11-10", "d627990af13041d18fac0a41daf5cb00", "1635996889420_16207.pdf",
     "54469b0d93c1721818c14adf0fdb68c1eff2443d9f31d45f2b709ee4eb6a002c"),
]:
    SOURCES.append(dict(quarter=quarter, publication=publication, next_publication=next_publication,
                        page=f"{BASE}c{article}/content.shtml", pdf=f"{BASE}c{article}/{article}/files/{filename}"))
    PDF_SHA256[quarter] = digest

PARSER_VERSION = 3
# CSRC 2012 sections A–S partition the two-digit major-industry codes.
SECTION_ENDS = (5, 12, 43, 46, 50, 52, 60, 62, 65, 69, 70, 72, 75, 78, 81, 82, 84, 89, 90)
STANDARD = "https://www.csrc.gov.cn/csrc/c100024/c1492226/1492226/files/5f2288e304bf41bc9238c19bcfbdd0af.pdf"


def _poppler_pairs(pdf):
    """Extract rows independently from word coordinates, without ruled cells."""
    xml = subprocess.check_output(["pdftotext", "-bbox", str(pdf), "-"])
    pairs = []
    for page in ET.fromstring(xml).findall(".//{*}page"):
        words = page.findall("{*}word")
        majors = [w for w in words if re.fullmatch(r"[0-9]{2}", w.text or "")
                  and 145 < float(w.get("xMin")) < 225]
        stocks = [w for w in words if re.fullmatch(r"[0-9]{6}", w.text or "")]
        ordered = sorted(stocks, key=lambda w: float(w.get("yMin")))
        first_rows = {}
        for w in majors:
            y = float(w.get("yMin"))
            closest = min(ordered, key=lambda stock: abs(float(stock.get("yMin"))-y))
            if abs(float(closest.get("yMin"))-y) > 4 or closest.text in first_rows:
                raise ValueError(f"Misaligned industry label {w.text} in {pdf.name}")
            first_rows[closest.text] = w.text
        major = None
        for stock in ordered:
            major = first_rows.get(stock.text, major)
            if major is None:
                raise ValueError(f"Missing page-start industry in {pdf.name}: {stock.text}")
            pairs.append((stock.text, major))
    return Counter(pairs)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


def _download(name, url):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE/(name+".pdf")
    metadata = CACHE/(name+"_download.json")
    if path.exists() and metadata.exists():
        m = json.loads(metadata.read_text())
        if m["url"] != url or _sha(path) != m["sha256"]:
            raise ValueError(f"Public-source cache mismatch: {path.name}")
        return path
    r = requests.get(url, timeout=(5, 25))
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError(f"Expected a PDF: {url}")
    path.write_bytes(r.content)
    _json(metadata, dict(url=url, retrieved_utc=datetime.now(timezone.utc).isoformat(),
                         sha256=_sha(path), content_type=r.headers.get("Content-Type")))
    return path


def _parse(source):
    name = source["quarter"]
    pdf = _download(name, source["pdf"])
    pdf_hash = _sha(pdf)
    if pdf_hash != PDF_SHA256[name]:
        raise ValueError(f"Official PDF bytes changed for {name}")
    output, manifest = CACHE/(name+"_parsed.csv"), CACHE/(name+"_parsed_manifest.json")
    if output.exists() and manifest.exists():
        m = json.loads(manifest.read_text())
        if m["source"] != source or m["pdf_sha256"] != pdf_hash or m["sha256"] != _sha(output):
            raise ValueError(f"Parsed-source cache mismatch: {name}")
        if m.get("parser_version") == PARSER_VERSION:
            return pd.read_csv(output, dtype={"code": str, "industry": str, "section": str})

    import pdfplumber
    from pypdf import PdfReader

    rows = []
    with pdfplumber.open(pdf) as document:
        for page_num, page in enumerate(document.pages, 1):
            previous = [None, None, None]
            tables = page.extract_tables()
            if len(tables) != 1:
                raise ValueError(f"Expected one table on {name}, page {page_num}")
            for cells in tables[0]:
                if len(cells) != 5:
                    raise ValueError(f"Unexpected column count on {name}, page {page_num}")
                cells = [None if x is None else re.sub(r"\s+", "", x) for x in cells]
                if cells[3] and "上市公司" in cells[3]:
                    continue
                if cells[1]:
                    # A new numeric code may have a name spanning a broken cell.
                    previous[2] = None
                if cells[:3] == ["居民服务、修理和", "80", "机动车、电子产品和日用"]:
                    # The official PDFs clip both printed names for O80. The
                    # intact numeric code and both prefixes agree with the 2012 standard.
                    cells[:3] = ["居民服务、修理和其他服务业(O)", "80", "机动车、电子产品和日用产品修理业"]
                for j in range(3):
                    if cells[j]:
                        previous[j] = cells[j]
                if not cells[3]:
                    continue
                if not re.fullmatch(r"\d{6}", cells[3]):
                    raise ValueError(f"Malformed stock code on {name}, page {page_num}: {cells[3]}")
                if not re.fullmatch(r"[0-9]{2}", previous[1] or "") or not previous[0]:
                    raise ValueError(f"Unresolved industry cell on {name}, page {page_num}")
                number = int(previous[1])
                section = chr(ord("A") + bisect_left(SECTION_ENDS, number))
                printed = re.search(r"[（(]([A-S])[)）]", previous[0])
                if not 1 <= number <= 90 or (printed and printed[1] != section):
                    raise ValueError(f"Major industry outside its CSRC 2012 section: {previous}")
                rows.append(dict(code=cells[3], name=cells[4], section=section,
                    section_name=previous[0], industry=section+previous[1],
                    industry_name=previous[2], page=page_num, quarter=name,
                    publication=source["publication"], next_publication=source["next_publication"]))
    data = pd.DataFrame(rows)
    if data.empty or data.code.duplicated().any():
        raise ValueError(f"Empty or duplicate stock mapping in {name}")
    # Independent text extraction must yield exactly the same multiset of all
    # six-digit stock identifiers. This guards against silently dropped rows.
    tokens = []
    reader = PdfReader(pdf)
    for page in reader.pages:
        tokens.extend(re.findall(r"(?<!\d)\d{6}(?!\d)", page.extract_text()))
    if Counter(tokens) != Counter(data.code):
        raise ValueError(f"Stock-row extraction disagrees with independent text pass: {name}")
    if Counter(zip(data.code, data.industry.str[1:])) != _poppler_pairs(pdf):
        raise ValueError(f"Independent stock/major-industry extraction disagrees: {name}")
    # One-row cells occasionally truncate a descriptive name. Each observed
    # prefix must agree with a complete name in the same release. Require
    # explicit full section letters to agree with the numeric-code standard.
    for key, label in [("section", "section_name"), ("industry", "industry_name")]:
        for code, group in data.groupby(key):
            names = group[label].dropna().unique()
            if not len(names):
                raise ValueError(f"Missing {label} for {code} in {name}")
            full = max(names, key=len)
            if not all(full.startswith(value) for value in names):
                raise ValueError(f"Conflicting {label} for {code} in {name}: {names}")
            if key == "section" and not re.search(r"[（(]" + code + r"[)）]", full):
                raise ValueError(f"Missing full section label for {code} in {name}")
            data.loc[group.index, label] = full
    data.to_csv(output, index=False)
    _json(manifest, dict(source=source, publication_archives=ARCHIVES,
        classification_standard=STANDARD, pdf_sha256=pdf_hash, parser_version=PARSER_VERSION,
        independent_stock_industry_check="Poppler word geometry: identical",
        sha256=_sha(output), parser="pdfplumber 5-column ruled tables; merged cells filled only within page",
        independent_code_multiset_check="pypdf text: identical", rows=len(data), pages=len(reader.pages),
        industries=int(data.industry.nunique()), section_count=int(data.section.nunique()),
        publication_intraday_time_known=False,
        vintage="Official current website copy of a dated publication; immutable original-release bytes not independently archived"))
    return data


@lru_cache(maxsize=1)
def _load_history():
    frames, status = [], []
    for source in SOURCES:
        try:
            frame = _parse(source)
            frames.append(frame)
            status.append(dict(**source, status="verified", rows=len(frame)))
        except requests.RequestException as e:
            # Transport failures create unknown intervals, never substitute an
            # older or current snapshot. Parser/hash/date failures remain fatal.
            status.append(dict(**source, status="download_unavailable", error=str(e)))
    if any(s["publication"] >= s["next_publication"] for s in SOURCES) or any(
        x["next_publication"] > y["publication"] for x, y in zip(SOURCES, SOURCES[1:])
    ):
        raise ValueError("Invalid or overlapping CSRC publication intervals")
    _json(CACHE/"source_status.json", status)
    if not frames:
        raise RuntimeError("No verified historical industry publication is available")
    return pd.concat(frames, ignore_index=True)


def load_history():
    """Return a copy of verified snapshots; retry unavailable URLs next process."""
    return _load_history().copy()


def load_industries(dates, codes):
    """Return CSRC-2012 major-industry labels for verified dates; else pd.NA."""
    dates = pd.DatetimeIndex(pd.to_datetime(list(dates)))
    if dates.tz is not None:
        dates = dates.tz_convert("Asia/Shanghai").tz_localize(None)
    dates = dates.normalize()
    codes = [str(x) for x in codes]
    if any(not re.fullmatch(r"[0-9]{1,6}", x) for x in codes):
        raise ValueError("Expected one to six stock-code digits")
    codes = [x.zfill(6) for x in codes]
    if dates.hasnans or not dates.is_unique or len(set(codes)) != len(codes):
        raise ValueError("Dates and stock codes must be nonmissing and unique")
    values = np.full((len(dates), len(codes)), pd.NA, dtype=object)
    if len(dates) and codes:
        for _, g in _load_history().groupby("quarter"):
            valid = (dates > pd.Timestamp(g.publication.iloc[0])) & (dates < pd.Timestamp(g.next_publication.iloc[0]))
            if valid.any():
                values[valid] = g.set_index("code").industry.reindex(codes).to_numpy()
    result = pd.DataFrame(values, index=dates, columns=codes, dtype="string")
    result.index.name, result.columns.name = "asof_date", "code"
    result.attrs.update(standard="CSRC 2012 major industries",
        availability="publication < asof_date < next known publication; day-level conservative gating",
        unknown_policy="pd.NA, no fill across unparsed announcements or unobserved stocks",
        source_manifest=str(CACHE/"source_status.json"), source_vintage="Current official website copies; see PDF hashes")
    return result


def audit_wrds():
    """Persist evidence explaining why current WRDS labels were not backfilled."""
    names = ["csmar_trade.trdnew_co", "csmar_hld.hld_copro", "csmar_funds.fund_industrystockclass",
             "csmar_ini.ini_holder_detail", "csmar_cd.cd_compofdivprofitco", "csmar_cg.cg_co"]
    queries = [
        ("permissions", """SELECT n.nspname,c.relname,has_schema_privilege(n.oid,'USAGE'),
            has_table_privilege(c.oid,'SELECT') FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname||'.'||c.relname=ANY(%s) ORDER BY 1,2""", (names,)),
        ("fields", """SELECT n.nspname||'.'||c.relname,a.attname,col_description(c.oid,a.attnum)
            FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname||'.'||c.relname=ANY(%s) AND a.attnum>0 AND NOT a.attisdropped
            ORDER BY 1,a.attnum""", (names,)),
        ("trade_grain", "SELECT count(*),count(distinct stkcd) FROM csmar_trade.trdnew_co", ()),
        ("holder_grain", "SELECT count(*),count(distinct stkcd),min(reptdt),max(reptdt) FROM csmar_hld.hld_copro", ()),
    ]
    results = {}
    c = connect()
    try:
        with c.cursor() as cursor:
            for key, sql, params in queries:
                cursor.execute(sql, params)
                results[key] = dict(query=cursor.mogrify(sql, params).decode(), rows=[list(row) for row in cursor.fetchall()])
    finally:
        c.close()
    for row in results["holder_grain"]["rows"]:
        row[2:] = [str(x) for x in row[2:]]
    _json(CACHE/"wrds_industry_source_audit.json", dict(retrieved_utc=datetime.now(timezone.utc).isoformat(), results=results,
        local_history_file_exists=(OUT.parents[1]/"data/industry_history.csv").exists(),
        conclusion="Accessible company-profile tables are one-row-per-stock snapshots; fund table aggregates industries, not stock memberships. No usable historical industry series verified in entitled schemas."))


def main():
    from asof_sources import load_caps
    from size_execution import market_panels

    history = load_history()
    if not (CACHE/"wrds_industry_source_audit.json").exists():
        audit_wrds()
    prices, active, adv, _, _, codes = market_panels()
    starts = np.arange(prices.index.searchsorted("2016-01-01"), len(prices)-9, 20)
    dates = prices.index[starts-1]
    labels = load_industries(dates, codes)
    caps = load_caps(dates, codes)
    capacity, coverage = [], []
    for j, dt in zip(starts, dates):
        past = prices[codes].iloc[j-121:j]
        eligible = ((past>0).all() & active[codes].iloc[j-120:j].sum().ge(108)
                    & active[codes].iloc[j-1] & past.pct_change(fill_method=None).std().gt(1e-7)
                    & adv.loc[dt,codes].gt(0) & caps.loc[dt].gt(0))
        lab = labels.loc[dt]
        row = dict(asof_date=str(dt.date()), decision_date=str(prices.index[j].date()),
            eligible_stocks=int(eligible.sum()), labeled_universe=int(lab.notna().sum()),
            labeled_eligible=int(lab[eligible].notna().sum()),
            historical_status="verified_dated_subset" if lab.notna().any() else "unknown_unverified_period")
        if lab.notna().any():
            counts = lab[eligible].value_counts()
            row.update(max_same_industry=int(counts.max()), industries_at_least_50=int(counts.ge(50).sum()),
                       industries_at_least_100=int(counts.ge(100).sum()))
            for industry, count in counts.items():
                capacity.append(dict(asof_date=str(dt.date()), industry=industry,
                    industry_name=history.loc[history.industry.eq(industry), "industry_name"].iloc[0],
                    eligible_stocks=int(count), can_50=bool(count>=50), can_100=bool(count>=100)))
        coverage.append(row)
    labels.to_csv(CACHE/"dated_industry_labels.csv")
    coverage = pd.DataFrame(coverage)
    capacity = pd.DataFrame(capacity)
    coverage.to_csv(CACHE/"industry_122_date_coverage.csv", index=False)
    capacity.to_csv(CACHE/"industry_capacity_by_date.csv", index=False)
    # Both strict boundaries are unknown; both immediately adjacent interior
    # dates must recover the full roster, including across adjacent releases.
    one_day = pd.Timedelta(days=1)
    for _, snapshot in history.groupby("quarter"):
        start = pd.Timestamp(snapshot.publication.iloc[0])
        end = pd.Timestamp(snapshot.next_publication.iloc[0])
        expected = snapshot.set_index("code").industry
        test = load_industries([start, start+one_day, end-one_day, end], expected.index)
        assert test.iloc[[0, 3]].isna().all().all()
        for i in [1, 2]:
            np.testing.assert_array_equal(test.iloc[i].to_numpy(), expected.to_numpy())
    assert load_industries(dates, ["999999"]).isna().all().all()
    pd.testing.assert_frame_equal(labels, load_industries(list(dates), list(codes)))
    verified = coverage[coverage.historical_status.eq("verified_dated_subset")]
    summary = dict(requested_dates=len(dates), stock_universe=len(codes), verified_dates=len(verified),
        unknown_dates=len(dates)-len(verified), snapshots=int(history.quarter.nunique()),
        dates_with_50_same_industry=int(verified.industries_at_least_50.gt(0).sum()),
        dates_with_100_same_industry=int(verified.industries_at_least_100.gt(0).sum()),
        min_eligible_labeled=int(verified.labeled_eligible.min()), max_eligible_labeled=int(verified.labeled_eligible.max()),
        public_snapshot_rows={k:len(g) for k,g in history.groupby("quarter")},
        boundary_tests="No label on release day or next known release day; no unverified-period carry",
        caveats=["Original 711-stock survivor universe; no claim about the entire market.",
            "Only the explicitly downloaded publication windows are covered, not all 2016--2025.",
            "Publication time within the day and original-release immutable copies are not verified.",
            "The 50/100 capacities refer to unmerged CSRC major industries, not custom broad sectors.",
            "Sector concentration samples are not additionally matched on size, volatility or liquidity."])
    _json(CACHE/"industry_validation.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
