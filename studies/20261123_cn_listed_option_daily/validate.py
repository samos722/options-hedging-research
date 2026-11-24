"""Measure price coverage against dated risk sheets and official daily product totals."""
import json
from collections import defaultdict

import pandas as pd

from build import archive_rows
from download import END, HERE, OUT, calendar, connect


def load_partition(name, year, columns=None):
    path = OUT / name / f"{year}.parquet"
    return pd.read_parquet(path, columns=columns) if path.exists() else pd.DataFrame(columns=columns)


def main():
    summary, reconciled = defaultdict(list), []
    with connect() as db:
        if db.execute("pragma quick_check").fetchone()[0] != "ok":
            raise ValueError("Source database integrity check failed")
        days = pd.DatetimeIndex(calendar(db))
        contracts = pd.read_csv(OUT / "contracts.csv", dtype=str)
        statuses = pd.read_sql_query("""select case kind when 'sh_bar' then 'SH' else 'SZ' end as venue,
            key as contract_id, status from source where kind in ('sh_bar','sz_bar')""", db)
        errors = pd.read_sql_query("select * from failure order by kind,key", db)
        errors.to_csv(OUT / "request_errors.csv", index=False)
        requests = contracts.merge(statuses, how="left", validate="one_to_one")
        requests["status"] = requests["status"].fillna("not_retrieved")
        requests.to_csv(OUT / "contract_price_status.csv", index=False)
        expected_reports = []
        for kind in ("sh_risk", "sh_listing", "sh_totals", "sz_risk", "sz_risk_meta", "sz_totals"):
            statuses_by_date = dict(db.execute("select key,status from source where kind=?", (kind,)))
            for day in days:
                if kind.startswith("sz_") and day < pd.Timestamp("2019-12-23"):
                    continue
                key = day.date().isoformat()
                expected_reports.append((kind, key, statuses_by_date.get(key, "not_retrieved")))
        pd.DataFrame(expected_reports, columns=["kind","date","status"]).to_csv(OUT / "date_source_status.csv", index=False)
        sz_controls = {}
        for key, status, raw in archive_rows(db, "sz_risk_meta"):
            if status == "ok":
                page = json.loads(raw)[0]
                sz_controls[pd.Timestamp(key)] = (int(page["metadata"]["recordcount"]),
                    {str(r["hybm"]): r["hydm"] for r in page["data"]})
        checked_sz_days = 0
        cf_totals = pd.read_csv(OUT / "cffex_official_totals.csv", parse_dates=["date"])
        for year in sorted(set(days.year)):
            totals = load_partition("market_totals", year, ["date","venue","underlying","volume"])
            for venue in ("SH", "SZ", "CFFEX"):
                column = "product" if venue == "CFFEX" else "underlying"
                prices = load_partition(f"daily/{venue}", year, ["date","contract_id",column,"close","volume"])
                if not prices.empty:
                    if not prices.date.isin(days).all() or prices.duplicated(["date","contract_id"]).any():
                        raise ValueError(f"Unexpected dates or repeated prices: {venue}/{year}")
                    if (prices.volume < 0).any():
                        raise ValueError(f"Negative volume: {venue}/{year}")
                if venue == "CFFEX" and year >= 2019:
                    target = days[(days.year == year) & (days >= "2019-12-23")]
                    if set(target) != set(prices.date):
                        raise ValueError(f"Missing CFFEX price session in {year}")
                risk = load_partition(f"risk/{venue}", year, ["date","contract_id","underlying","trading_code"])
                if not risk.empty:
                    if not risk.date.isin(days).all() or risk.duplicated(["date","contract_id"]).any():
                        raise ValueError(f"Unexpected dates or repeated risks: {venue}/{year}")
                    if venue == "SZ":
                        for day, rows in risk.groupby("date"):
                            if day in sz_controls:
                                expected, sample = sz_controls[day]
                                if expected != len(rows) or not sample.items() <= dict(zip(rows.contract_id,rows.trading_code)).items():
                                    raise ValueError(f"Workbook and dated report disagree: {day}")
                                checked_sz_days += 1
                products = set(prices[column]) | set(risk.underlying)
                for product in products:
                    price = prices[prices[column] == product]
                    ref = risk[risk.underlying == product]
                    matched = ref.merge(price[["date","contract_id"]], on=["date","contract_id"]) if not price.empty and not ref.empty else []
                    summary[venue,product].append((price, ref, len(matched)))
                    if venue == "CFFEX":
                        group = cf_totals[(cf_totals.date.dt.year == year) & (cf_totals["product"] == product)]
                    else:
                        group = totals[(totals.venue == venue) & (totals.underlying == product)]
                    official = group.set_index("date").volume.rename("official_volume")
                    observed = price.groupby("date").volume.sum(min_count=1).rename("price_volume")
                    counts = ref.groupby("date").size().rename("risk_rows")
                    recon = pd.concat([official, observed, counts],axis=1).astype("Float64")
                    recon["venue"], recon["underlying"] = venue, product
                    reconciled.append(recon.rename_axis("date").reset_index())
    recon = pd.concat(reconciled, ignore_index=True).sort_values(["venue","underlying","date"])
    recon["volume_difference"] = recon.price_volume - recon.official_volume
    recon.to_csv(OUT / "volume_reconciliation.csv.gz", index=False)
    records = []
    def bounds(dates):
        return (dates.min().date().isoformat(), dates.max().date().isoformat()) if len(dates) else (None,None)
    for (venue,product), parts in sorted(summary.items()):
        price_frames = [p for p,_,_ in parts if not p.empty]
        price = pd.concat(price_frames, ignore_index=True) if price_frames else parts[0][0]
        risk = pd.concat([r for _,r,_ in parts], ignore_index=True)
        sub = recon[(recon.venue == venue) & (recon.underlying == product)]
        records.append(dict(venue=venue,product=product,
            price_from=bounds(price.date)[0], price_to=bounds(price.date)[1], price_days=price.date.nunique(),
            price_contracts=price.contract_id.nunique(),price_rows=len(price),positive_volume_rows=int((price.volume>0).sum()),
            risk_from=bounds(risk.date)[0],risk_to=bounds(risk.date)[1],risk_days=risk.date.nunique(),
            risk_contracts=risk.contract_id.nunique(),risk_rows=len(risk), risk_rows_with_bar=sum(n for _,_,n in parts),
            market_total_days=int(sub.official_volume.count()), exact_volume_days=int(sub.volume_difference.eq(0).sum())))
    report = pd.DataFrame(records)
    report.to_csv(HERE / "coverage.csv", index=False, lineterminator="\n")
    print(report.to_string(index=False))
    print(f"SZ dated workbook checks: {checked_sz_days}; cutoff: {END}")


if __name__ == "__main__":
    main()
