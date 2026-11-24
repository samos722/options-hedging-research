"""Maintain navigation and a metadata-only inventory; never run research code."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import gzip
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote, unquote
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "studies/hedging_20261123/hedging_report.pdf"
REPORT_SHORTCUT = ROOT / "deliverables/01_current_research.pdf"
LOCAL_REPORTS = {
    ROOT / "deliverables/02_historical_classification.pdf": ROOT / "outputs/report_etf236/call_分类账_推荐规则报告.pdf",
    ROOT / "deliverables/03_user_supplied_classification.pdf": ROOT / "archive/imports/20261123/call_分类账_推荐规则报告.pdf",
}
DESKTOP_HOME = ROOT / "maintenance/.desktop-home.md"
DESKTOP_LINKS = {
    ROOT.parent / "README.md": DESKTOP_HOME,
    ROOT.parent / "AGENTS.md": ROOT / "AGENTS.md",
    ROOT.parent / "HANDOFF.md": ROOT / "HANDOFF.md",
    ROOT.parent / "GOAL.md": ROOT / "GOAL.md",
    ROOT.parent / "WINDOWS.md": ROOT / "WINDOWS.md",
    ROOT.parent / "reports": ROOT / "deliverables",
}
PAGES = ["HANDOFF.md", "studies/README.md", "report/exports/README.md", "GOAL.md", "README.md", "WORKSPACE.md", "WINDOWS.md", "docs/README.md",
         "docs/CURRENT_STATE.md", "deliverables/README.md", "deliverables/portfolio_decisions.md",
         "studies/hedging_20261123/README.md", "studies/hedging_20261123/results/us/us_delta_results.md",
         "studies/hedging_20261123/protocols/us/us_delta_signal_protocol.md",
         "studies/hedging_20261123/results/us/us_reentry_results.md", "studies/hedging_20261123/results/china/china_reentry_results.md",
         "studies/hedging_20261123/results/us/us_fixed_book.md", "studies/hedging_20261123/results/us/us_nested_results.md",
         "studies/hedging_20261123/results/us/us_nested_ge_results.md", "studies/hedging_20261123/us_tail_fee_results.md",
         "studies/hedging_20261123/ticket_floor_results.md", "studies/hedging_20261123/us_tail_fee_source_2019_results.md",
         "studies/hedging_20261123/results/us/us_band_recovery_2021_results.md", "studies/hedging_20261123/results/us/us_band_contract_2021_results.md",
         "studies/hedging_20261123/results/us/us_band_results.md", "studies/hedging_20261123/results/china/china_band_results.md",
         "studies/hedging_20261123/results/us/us_band_borrow_results.md", "studies/hedging_20261123/china_band_forward_results.md", "studies/hedging_20261123/delta_bands/README.md",
         "studies/hedging_20261123/us_intraday_option_source.md", "archive/README.md",
         "studies/hedging_20261123/results/us/us_structural_results.md", "studies/hedging_20261123/results/china/china_structural_results.md",
         "studies/hedging_20261123/results/portfolio/structural_tail_attribution.md", "studies/hedging_20261123/results/us/us_later_source_2023.md",
         "studies/hedging_20261123/results/portfolio/reset_depth_results.md", "studies/hedging_20261123/results/us/us_grid_complement_2023.md",
         "maintenance/README.md", "src/README.md", "report/README.md",
         "studies/20261124_audit/README.md", "studies/20261124_audit/results.md",
         "studies/20261123_cn_book_risk/README.md", "studies/20261123_cn_book_risk/results.md",
         "studies/20261124_cn_full_universe/README.md", "studies/20261124_cn_full_universe/results.md",
         "studies/20261124_cn_full_universe/protocol.md",
         "studies/20261124_cn_2025_breakdown/README.md", "studies/20261124_cn_2025_breakdown/results.md",
         "studies/20261124_cn_2025_breakdown/protocol.md"]
MARKDOWN_LINK = re.compile(r"\]\(([^)]+)\)")
EXCLUDE = {".git", "__pycache__", ".ruff_cache", ".mypy_cache", ".pytest_cache",
           ".ipynb_checkpoints", ".venv", "node_modules", ".DS_Store"}


def relative_target(path, target):
    return Path(os.path.relpath(target, path.parent)).as_posix()


def portable_alias_content(path, target):
    """Copy a document alias with links resolved from its new parent."""
    if target.suffix.lower() != ".md" or target == DESKTOP_HOME:
        return target.read_bytes()
    def rebase(match):
        ref = match.group(1)
        if ref.startswith(("#", "/", "mailto:")) or "://" in ref:
            return match.group(0)
        url, sep, anchor = ref.partition("#")
        relative = relative_target(path, target.parent / unquote(url.strip("<>")))
        return "](" + quote(relative, safe="/.%_-") + sep + anchor + ")"
    return MARKDOWN_LINK.sub(rebase, target.read_text(encoding="utf-8")).encode("utf-8")


def matches_alias(path, target):
    if path.is_symlink():
        return path.exists() and os.readlink(path) == relative_target(path, target)
    if target.is_dir():
        return path.is_dir() and all(matches_alias(path / item.name, item) for item in target.iterdir() if not item.name.startswith("."))
    if not path.is_file():
        return False
    return path.read_bytes() == portable_alias_content(path, target)


def links(workspace=False, refresh=False):
    shortcuts = {REPORT_SHORTCUT: REPORT}
    for path, target in LOCAL_REPORTS.items():
        if target.is_file():
            shortcuts[path] = target
        else:
            print(f"Local report unavailable: {target.relative_to(ROOT)}")
    if workspace:
        shortcuts.update(DESKTOP_LINKS)
    # Only this exact shortcut from the original layout can be migrated.
    desktop_link = ROOT.parent / "README.md"
    old_desktop_link = workspace and desktop_link.is_symlink() and (
        os.readlink(desktop_link) == relative_target(desktop_link, ROOT / "WORKSPACE.md"))
    for path, target in shortcuts.items():
        if path == desktop_link and old_desktop_link:
            continue
        if matches_alias(path, target):
            continue
        # A copied alias goes stale whenever its source page changes. Only regular copies are rewritten.
        if refresh and not path.is_symlink() and (path.is_file() or path.is_dir()):
            for item, source in ([(path, target)] if target.is_file() else
                                 [(path / s.name, s) for s in target.iterdir() if s.is_file() and not s.name.startswith(".")]):
                if not matches_alias(item, source):
                    item.write_bytes(portable_alias_content(item, source))
                    print(f"Refreshed copy: {item}")
            continue
        if path.exists() or path.is_symlink():
            raise ValueError(f"Will not replace existing file or shortcut: {path}; rerun with --refresh to rewrite copies")
    if workspace:
        source = (ROOT / "WORKSPACE.md").read_text(encoding="utf-8")
        # Links in the desktop copy are interpreted from the parent directory.
        prefix = quote(ROOT.name) + "/"
        home = MARKDOWN_LINK.sub(r"](" + prefix + r"\1)", source)
        if not DESKTOP_HOME.is_file() or DESKTOP_HOME.read_text(encoding="utf-8") != home:
            # Windows refuses to truncate a hidden file opened for writing; update it in place.
            with DESKTOP_HOME.open("r+" if DESKTOP_HOME.is_file() else "w", encoding="utf-8", newline="") as stream:
                stream.write(home)
                stream.truncate()
    for path, target in shortcuts.items():
        if path == desktop_link and old_desktop_link:
            path.unlink()
        if not path.exists():
            if os.name == "nt" and target.is_dir():
                path.mkdir()
                for item in target.iterdir():
                    if item.is_file() and not item.name.startswith("."):
                        (path / item.name).write_bytes(portable_alias_content(path / item.name, item))
            elif os.name == "nt" or path == REPORT_SHORTCUT:
                path.write_bytes(portable_alias_content(path, target))
            else:
                path.symlink_to(relative_target(path, target), target_is_directory=target.is_dir())
    print(f"Navigation links ready: {len(shortcuts)}")


def check_style_results():
    study = ROOT / "studies/hedging_20261123"
    with (study / "style_year_transfer.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    annual = defaultdict(dict)
    with (study / "china_intraday_styles_2025_summary.csv").open(encoding="utf-8", newline="") as source:
        for result in csv.DictReader(source):
            group = result["names"], result["adv_band"], result["cap_band"]
            annual[group][result["method"]] = result
    expected = set(product(("50", "100"), ("high", "low"), ("large", "small")))
    observed = {(r["names"], r["adv_band"], r["cap_band"]) for r in rows}
    if len(rows) != len(expected) or observed != expected:
        raise ValueError("Expected one row per stock count, turnover band and within-band size")
    passed = 0
    for row in rows:
        gain, es_change = float(row["test_net_gain_bp"]), float(row["test_es_change_bp"])
        group = row["names"], row["adv_band"], row["cap_band"]
        if row["selected"] == "daily":
            expected_gain, expected_es = 0.0, 0.0
            windows = {r["windows"] for r in annual[group].values()}
        else:
            result = annual[group][row["selected"]]
            expected_gain = float(result["net_gain_bp"])
            expected_es = float(result["alt_es95_bp"]) - float(result["daily_es95_bp"])
            windows = {result["windows"]}
        if (windows != {row["test_windows"]} or int(row["test_windows"]) <= 0
                or not math.isclose(gain, expected_gain, abs_tol=1e-8)
                or not math.isclose(es_change, expected_es, abs_tol=1e-8)):
            raise ValueError(f"Annual summary disagrees with the held-out result: {row}")
        within_budget = gain > 1e-8 and es_change <= 1e-8
        if row["outperformed_within_budget"] != str(within_budget):
            raise ValueError(f"Point-estimate decision disagrees with metrics: {row}")
        passed += within_budget
    print(f"Held-out point estimates verified: {passed}/{len(rows)} groups passed (2025).")


def es95(pnl):
    losses = sorted((-x for x in pnl), reverse=True)
    mass = len(losses) / 20
    whole = int(mass)
    return (sum(losses[:whole]) + (mass - whole) * losses[whole]) / mass


def check_us_delta_ledgers():
    """Recompute published US means and absolute-loss tails with the standard library."""
    study = REPORT.parent
    fields = ("year", "names", "signal", "method")
    def key(row):
        return tuple(row[f] for f in fields)

    with (study / "us_delta_paired_summary.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    summaries = {key(row): row for row in rows}
    if len(rows) != len(summaries):
        raise ValueError("Duplicate annual US delta result")
    groups = defaultdict(dict)
    for year in sorted({row["year"] for row in rows}):
        with gzip.open(study / f"us_delta_{year}_windows.csv.gz", "rt", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                group = groups[key(row)]
                base, alt = float(row["daily_pnl_bp"]), float(row["alt_pnl_bp"])
                gain = float(row["net_gain_bp"])
                reconstructed = float(row["cost_saved_bp"]) + float(row["gross_holding_gain_bp"])
                if (row["year"] != year or row["start"] in group
                        or not math.isclose(alt - base, gain, abs_tol=1e-7)
                        or not math.isclose(reconstructed, gain, abs_tol=1e-7)):
                    raise ValueError(f"Invalid US window ledger on {row['start']} for {key(row)}")
                group[row["start"]] = (base, alt, gain)
    if groups.keys() != summaries.keys():
        raise ValueError("US delta windows and summaries contain different groups")
    for group, windows in groups.items():
        base, alt, gains = zip(*windows.values())
        daily_es, alt_es = es95(base), es95(alt)
        calculated = dict(windows=len(gains), net_gain_bp=sum(gains)/len(gains), daily_es95_bp=daily_es,
                          alt_es95_bp=alt_es, es_change_bp=alt_es-daily_es)
        for column, value in calculated.items():
            if not math.isclose(value, float(summaries[group][column]), abs_tol=1e-7):
                raise ValueError(f"US summary differs from window ledgers for {group}, {column}")
    print(f"Verified US net P&L and whole-book ES95 for {len(summaries)} annual comparisons.")


def check_recovered_calendar(folder):
    def records(name):
        with (folder / name).open(encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    prefix = "us_band_recovery_2021_"
    cover = records(prefix + "coverage.csv")
    expected = {(r["names"], r["start"]) for r in cover}
    partial = ("100", "2021-07-26")
    if (len(cover) != 50 or len(expected) != 50
            or {r["start"] for r in cover if r["names"] == "50"} !=
               {r["start"] for r in cover if r["names"] == "100"}
            or {(r["names"], r["start"]) for r in cover if r["source_stage"] == "unresolved"} != {partial}):
        raise ValueError("Unexpected fixed-book calendar or coverage")
    ge = {r["method"]: r for r in records("us_band_contract_2021_ge_bounds.csv")}
    full = records(prefix + "full_calendar.csv")
    with gzip.open(folder / (prefix + "windows.csv.gz"), "rt", encoding="utf-8") as f:
        books = list(csv.DictReader(f))
    for r in (r for r in full if r["family"] == "mechanical" and r["block"] == "6"):
        n, m = r["names"], r["method"]
        sample = [b for b in books if (b["names"], b["method"]) == (n, m)]
        rows = {(n, b["start"]) for b in sample}
        if rows != {k for k in expected if k[0] == n} - {partial} or len(sample) != len(rows):
            raise ValueError(f"Incomplete audited calendar, {n} {m}")
        base = [float(b["daily_pnl_bp"]) for b in sample]
        alt = [float(b["alt_pnl_bp"]) for b in sample]
        gain_low = gain_high = sum(alt) - sum(base)
        if n == "100":
            for values, policy in ((base, "daily"), (alt, m)):
                floor = -float(ge[policy]["zero_cil_loss_upper_bp"])
                if sum(x < floor for x in values) < 2:
                    raise ValueError(f"GE may enter the observed 5% tail for {policy}")
                values.append(floor)
            gain_low += float(ge[m]["paired_all_credit_low_bp"])
            gain_high += float(ge[m]["paired_all_credit_high_bp"])
        for key, value in (("net_gain_floor_bp", gain_low / 25), ("net_gain_ceiling_bp", gain_high / 25),
                           ("daily_es95_bp", es95(base)), ("alt_es95_bp", es95(alt))):
            if not math.isclose(float(r[key]), value, abs_tol=1e-7):
                raise ValueError(f"Full calendar {n} {m}, {key}")
    print("Verified 25 dates at both book sizes, including GE cash bounds and absolute-loss tail ranks.")


def check_nested_ledgers(folder):
    with gzip.open(folder/"us_nested_windows.csv.gz", "rt", encoding="utf-8") as f:
        groups = defaultdict(list)
        for r in csv.DictReader(f):
            groups[(r["rule"], r["names"])].append(r)
    with (folder/"us_nested_ge_accounts.csv").open(encoding="utf-8") as f:
        partial = {(r["rule"],r["names"],r["method"]):float(r["terminal_pnl_lower_bp"]) for r in csv.DictReader(f)}
    with (folder/"us_nested_ge_paired.csv").open(encoding="utf-8") as f:
        full = list(csv.DictReader(f))
    expected = set(product(("fixed_total_oi","parent_lots"),("50","75","100")))
    if groups.keys() != expected or {(r["rule"],r["names"]) for r in full} != expected or len(full)!=6:
        raise ValueError("Missing nested portfolio configuration")
    for r in full:
        key = (r["rule"],r["names"])
        rows = groups[key]
        if len(rows)!=24 or len({x["start"] for x in rows})!=24:
            raise ValueError(f"Invalid fully valued dates, {key}")
        observed = sum(float(x["net_gain_bp"]) for x in rows)
        for side in ("lower","upper"):
            value = (observed + float(r[f"ge_paired_{side}_bp"]))/25
            if not math.isclose(value,float(r[f"annual_paired_{side}_bp"]),abs_tol=1e-8):
                raise ValueError(f"Invalid full-calendar gain {side}, {key}")
        risk = []
        for label,method in (("daily","daily"),("alt","band02")):
            pnl = [-float(x[label+"_loss_bp"]) for x in rows]
            floor = partial[(*key,method)]
            if sum(x < floor for x in pnl)<2:
                raise ValueError(f"Undetermined loss ranking, {key}, {method}")
            risk.append(es95(pnl+[floor]))
        if not all(math.isclose(risk[1]-risk[0],float(r[c]),abs_tol=1e-8)
                   for c in ("annual_delta_es_floor_bp","annual_delta_es_ceiling_bp")):
            raise ValueError(f"Invalid nested full-calendar tail, {key}")
    print("Verified six nested-book comparisons at 50, 75 and 100 stocks on the complete calendar.")


def check_band_ledgers():
    folder = REPORT.parent / "delta_bands"
    check_recovered_calendar(folder)
    check_nested_ledgers(folder)
    usa_groups = 0
    keys = ("names", "adv_band", "cap_band", "method")
    for year in (2020, 2021, 2022, 2024, 2025):
        books = defaultdict(dict)
        with gzip.open(
            folder / f"us_band_{year}_windows.csv.gz", "rt", encoding="utf-8"
        ) as f:
            for row in csv.DictReader(f):
                if row["method"] not in ("band02", "band05"):
                    continue
                key = tuple(row[c] for c in keys)
                if row["start"] in books[key]:
                    raise ValueError(f"Duplicate US band book {year}, {key}")
                daily, alt = float(row["daily_pnl_bp"]), float(row["alt_pnl_bp"])
                saved, gross = (
                    float(row["cost_saved_bp"]),
                    float(row["gross_holding_gain_bp"]),
                )
                if not math.isclose(alt - daily, saved + gross, abs_tol=1e-7):
                    raise ValueError(f"US band cost attribution, {year}, {key}")
                books[key][row["start"]] = (daily, alt)
        with (folder / f"us_band_{year}_comparisons.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if (
                    row["reference"] != "daily"
                    or row["block"] != "6"
                    or row["method"] not in ("band02", "band05")
                ):
                    continue
                key = tuple(row[c] for c in keys)
                daily, alt = zip(*books.pop(key).values())
                gain = (sum(alt) - sum(daily)) / len(alt)
                expect = (
                    (len(alt), "windows"),
                    (gain, "net_gain_bp"),
                    (es95(alt) - es95(daily), "es_change_bp"),
                )
                for value, col in expect:
                    if not math.isclose(value, float(row[col]), abs_tol=1e-7):
                        raise ValueError(f"US band comparison, {year}, {key}, {col}")
                usa_groups += 1
        if books:
            raise ValueError(f"Missing US fixed-band comparison in {year}")
    with (folder / "china_band_forward_segments.csv").open(encoding="utf-8") as f:
        pieces = defaultdict(dict)
        for row in csv.DictReader(f):
            if row["horizon"] == "20":
                key = tuple(row[c] for c in keys)
                if row["period"] in pieces[key]:
                    raise ValueError(f"Duplicate Shenzhen period, {key}")
                pieces[key][row["period"]] = row
    if len(pieces) != 48:
        raise ValueError("Expected eight 20-day Shenzhen groups under six policies")
    for key, pieces_by_time in pieces.items():
        a, b, c = (pieces_by_time[p] for p in ("first10", "last10", "full20"))
        if (
            a["end"] != b["start"]
            or a["ending_inventory_hash"] != b["opening_inventory_hash"]
            or not math.isclose(
                float(a["ending_cash_bp"]), float(b["opening_cash_bp"]), abs_tol=1e-7
            )
        ):
            raise ValueError(f"Discontinuous Shenzhen positions or cash, {key}")
        for col in (
            "net_gain_bp",
            "cost_saved_bp",
            "holding_gain_bp",
            "tickets",
            "total_fees_bp",
        ):
            if not math.isclose(
                float(a[col]) + float(b[col]), float(c[col]), abs_tol=1e-7
            ):
                raise ValueError(f"Discontinuous Shenzhen attribution, {key}, {col}")
    print(
        f"Verified {usa_groups} US fixed-band comparisons and {len(pieces)} continuous Shenzhen ledgers."
    )


def check_ticket_ledgers():
    """Recompute paired P&L, the absolute ES difference and the financed floor from published ledgers."""
    folder = REPORT.parent / "delta_bands"
    def read(name):
        path = folder / name
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def agree(actual, expected, origin):
        if not math.isclose(float(actual), expected, rel_tol=0., abs_tol=2e-7):
            raise ValueError(f"Independent cash or loss check failed, {origin}")

    groups = 0
    for year in (2019, 2021, 2025):
        for family, candidate, net_col in (("us_tail_fee", None, "mean_net_bp"), ("us_ticket_etf", "ticket_etf", "net_gain_bp")):
            prefix = f"{family}_{year}_"
            windows = read(prefix + "windows.csv.gz")
            for row in windows:
                agree(row["net_gain_bp"], float(row["gross_holding_gain_bp"])+float(row["cost_saved_bp"]), prefix)
            for row in read(prefix + "summary.csv"):
                subset = [w for w in windows if w["names"] == row["names"] and
                          (row["scope"] != "strict" or w["original_status"] == "complete")]
                reference = {w["start"]:float(w["alt_pnl_bp"]) for w in subset if w["method"]==row["reference"]}
                selected = {w["start"]:float(w["alt_pnl_bp"]) for w in subset if w["method"]==(candidate or row["method"])}
                if selected.keys() != reference.keys() or len(selected) != int(row["windows"]):
                    raise ValueError(f"Unpaired reference, {prefix}")
                diff = [v-reference[d] for d,v in selected.items()]
                agree(row[net_col], sum(diff)/len(diff), prefix)
                agree(row["es_diff_bp"], es95(selected.values())-es95(reference.values()), prefix)
                groups += 1
    china = 0
    for year in (2024, 2025):
        for row in read(f"china_ticket_floor_{year}.csv.gz"):
            funded = float(row["min_funded_bp"])
            agree(funded, float(row["no_minimum_pnl_bp"])-float(row["pnl_bp"]), year)
            agree(funded, float(row["direct_floor_bp"])+float(row["financing_floor_bp"]), year)
            if funded < -1e-8 or int(row["floor_tickets"]) > int(row["fills"]):
                raise ValueError(f"Invalid minimum commission bound, {year}")
            china += 1
    if china != 638:
        raise ValueError("The paired Shenzhen sample changed")
    print(f"Verified {groups} US whole-ticket comparisons and {china} Shenzhen fee accounts.")


def check_structural_ledgers():
    """Verify primary absolute tails using paired windows and historical-order receipts."""
    root = REPORT.parent
    def rows(path):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def agree(number, expected):
        if not math.isclose(float(number), expected, rel_tol=0, abs_tol=2e-7):
            raise ValueError(f"Structural ledger mismatch: {number} vs {expected}")

    count = 0
    attribution = rows(root / "structural_tail_attribution.csv")
    for result in attribution:
        year = result["period"]
        if result["market"] == "US":
            source = root / "delta_bands" / f"us_structural_{year}_windows.csv.gz"
            group = ("names", "portfolio", "size_rule", "funds")
            sample = [r for r in rows(source) if result["scope"] != "strict" or r["original_status"] == "complete"]
            first, second, sign = "daily_pnl_bp", "alt_pnl_bp", 1
        else:
            years = (2024, 2025) if year == "pooled" else (year,)
            sample = [r for y in years for r in rows(root / f"china_structural_windows_{y}.csv.gz")]
            group = ("names", "adv_band", "cap_band")
            first, second, sign = "daily_loss_bp", "alt_loss_bp", -1
        sample = [r for r in sample if r["method"] == "structural" and all(r[k]==result[k] for k in group)]
        assert len(sample) == int(result["windows"])
        diff = es95(sign * float(r[second]) for r in sample) - es95(sign * float(r[first]) for r in sample)
        agree(result["realized_es_change_bp"], diff)
        agree(result["realized_es_change_bp"], sum(float(result[k]) for k in (
            "daily_tail_fee_term_bp","daily_tail_holding_term_bp","tail_reselection_bp")))
        assert float(result["tail_reselection_bp"]) >= -2e-7
        count += 1
    receipts = rows(root/"china_industry_sources.csv")
    assert len(receipts)==10 and len({r["sha256"] for r in receipts})==10
    assert len({r["vintage"] for r in receipts})==5
    starts = rows(root / "us_later_source_2023_snapshots.csv")
    coverage = rows(root / "us_later_source_2023_coverage.csv")
    assert len(starts)==12 and len(coverage)==24
    assert len({r["start"] for r in starts})==12 and all(r["kind"]=="signed_taq" for r in starts)
    assert sum(int(r["regular_days"]) for r in starts)==120
    china = rows(root/"china_structural_summary.csv")
    for row in china:
        agree(row["net_gain_bp"], float(row["cost_saved_bp"]) + float(row["holding_gain_bp"]))
        agree(row["es_change_bp"], float(row["alt_es95_bp"]) - float(row["daily_es95_bp"]))
    print(f"Verified {count} realized structural tail decompositions, {len(china)} Shenzhen summaries and 12 US source snapshots.")


def check_reset_ledgers():
    """Check all registered reset tail comparisons independently of the research runtime."""
    root = REPORT.parent
    band = root / "delta_bands"

    def read(path):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", newline="", encoding="utf-8") as src:
            return list(csv.DictReader(src))

    def agree(a, b):
        if not math.isclose(float(a), float(b), rel_tol=0, abs_tol=2e-7):
            raise ValueError(f"Reset ledger mismatch: {a} vs {b}")

    def check_group(table, rows, fields, date, value, sign):
        checked = 0
        for r in table:
            party = [
                w
                for w in rows
                if all(w[k] == r[k] for k in fields)
                and (
                    r.get("scope") != "strict" or w.get("original_status") == "complete"
                )
                and (r.get("period", "pooled") == "pooled" or r["period"] == w["year"])
            ]

            def pnl(name):
                return {
                    w[date]: sign * float(w[value])
                    for w in party
                    if w["method"] == name
                }

            a, b = pnl(r["method"]), pnl(r["reference"])
            if a.keys() != b.keys() or len(a) != int(r["windows"]):
                raise ValueError("Reset books are not paired by source date")
            agree(r["realized_es_change_bp"], es95(a.values()) - es95(b.values()))
            agree(
                r["realized_es_change_bp"],
                sum(
                    float(r[k])
                    for k in (
                        "daily_tail_fee_term_bp",
                        "daily_tail_holding_term_bp",
                        "tail_reselection_bp",
                    )
                ),
            )
            checked += 1
        return checked

    total = 0
    for cohort in ("2019", "2021", "2022", "2023", "2025", "complement", "annual2023"):
        values = ("2023", "complement") if cohort == "annual2023" else (cohort,)
        windows = [
            r for v in values for r in read(band / f"us_reset_{v}_windows.csv.gz")
        ]
        total += check_group(
            read(band / f"us_reset_{cohort}_tail.csv"),
            windows,
            ("names", "funds", "size_rule", "portfolio"),
            "start",
            "alt_pnl_bp",
            1,
        )
    windows = [
        r
        for year in (2024, 2025)
        for r in read(root / f"china_reset_windows_{year}.csv.gz")
    ]
    total += check_group(
        read(root / "china_reset_tail.csv"),
        windows,
        ("names", "adv_band", "cap_band"),
        "signal",
        "alt_loss_bp",
        -1,
    )
    value = [
        r
        for year in (2024, 2025)
        for r in read(root / f"china_repair_value_windows_{year}.csv.gz")
    ]
    values_and_reference = value + [r for r in windows if r["method"] == "reset"]
    total += check_group(
        read(root / "china_repair_value_tail.csv"),
        values_and_reference,
        ("names", "adv_band", "cap_band"),
        "signal",
        "alt_loss_bp",
        -1,
    )
    print(
        f"Verified {total} paired reset-depth ES decompositions from fixed-book endpoints."
    )


def check_hedge_assignment():
    """Recompute the 71-book US and 319/12-book Shenzhen results from published endpoints."""
    folder = REPORT.parent / "delta_bands"

    def records(name):
        path = folder / name
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def agree(x, y):
        if not math.isclose(float(x), float(y), abs_tol=2e-8, rel_tol=1e-11):
            raise ValueError(f"Aggregate hedge comparison disagrees: {x} vs {y}")

    pnl = [(float(r["daily_pnl_bp"]), float(r["alt_pnl_bp"]))
           for year in (2013, 2014, 2015) for r in records(f"us_band_confirm_{year}_windows.csv")
           if r["method"] == "band02"]
    assert len(pnl) == 69
    kmr, = [r for r in records("us_kmr_recovery_window.csv")
            if r["convention"] == "economic_delta" and float(r["haircut"]) == 0]
    goog, = [r for r in records("us_goog_recovery_window.csv") if r["coordinate"] == "original_stock"]
    pnl.append((-float(kmr["daily_loss_bp"]), -float(kmr["alt_loss_bp"])))
    pnl.append((-float(goog["daily_loss_ex_claim_bp"]), -float(goog["alt_loss_ex_claim_bp"])))
    expected, = [r for r in records("us_goog_recovery_summary.csv") if r["coordinate"]=="original_stock"]
    base, alt = zip(*pnl)
    agree(sum(a-b for b,a in pnl)/71, expected["mean_net_bp"])
    for side in ("lower", "upper"):
        agree(es95(base), expected["daily_es_"+side])
        agree(es95(alt), expected["alt_es_"+side])
    assert all(sorted(x)[4] < x[-1] for x in (base, alt))

    def check_group(rows, report):
        agree(len(rows), report["windows"])
        base = [-float(r["daily_loss_bp"]) for r in rows]
        alt = [-float(r["alt_loss_bp"]) for r in rows]
        observed = [a-b for a,b in zip(alt,base)]
        for r, net in zip(rows, observed):
            agree(net, r["net_gain_bp"])
            agree(net, float(r["cost_saved_bp"])-float(r["D_bp"]))
        agree(sum(observed)/len(rows), report["net_gain_bp"])
        agree(es95(base), report["daily_es_bp"])
        agree(es95(alt), report["candidate_es_bp"])
        agree(es95(alt)-es95(base), report["es_change_bp"])

    by_style = defaultdict(list)
    for year in (2024, 2025):
        for r in records(f"china_stock_cost_{year}.csv.gz"):
            if r["method"] in ("fees_es","fees_all_tails"):
                by_style[tuple(r[k] for k in ("names","adv_band","cap_band","method"))].append(r)
    assert len(by_style)==16 and sum(map(len, by_style.values()))==638
    checks=0
    for r in records("china_stock_cost_summary.csv"):
        if r["period"]=="pooled" and r["reference"]=="daily":
            check_group(by_style[tuple(r[k] for k in ("names","adv_band","cap_band","method"))],r)
            checks+=1
    assert checks==16

    combined = records("china_stock_cost_forward_windows.csv")+records("china_stock_cost_deliveries_windows.csv")
    assert len({(r["method"],r["signal"]) for r in combined}) == len(combined) == 60
    for r in records("china_stock_cost_deliveries_summary.csv"):
        if r["scope"]=="complete":
            check_group([row for row in combined if row["method"]==r["method"]],r)
    single = records("china_stock_cost_november.csv")
    journal = records("china_stock_cost_november_days.csv.gz")
    assert len(single)==5 and len(journal)==50 and len({r["method"] for r in single})==5
    for r in single:
        days = [d for d in journal if d["method"]==r["method"]]
        assert len(days)==10 and len({d["date"] for d in days})==10
        agree(sum(float(d["net_change_bp"]) for d in days), -float(r["alt_loss_bp"]))
        agree(float(r["daily_loss_bp"])-float(r["alt_loss_bp"]), r["net_gain_bp"])
        agree(sum(float(d["tickets"]) for d in days),r["alt_fills"])
    source_books = {r["signal"]:r for r in combined+single if r["method"]=="fees_es"}
    pressure = defaultdict(list)
    for r in records("china_long_stress_paths.csv"):
        pressure[r["signal"]].append(r)
        agree(float(r["daily_loss_bp"])-float(r["fees_loss_bp"]),r["gain_bp"])
    prior = by_style[("50","high","large","fees_es")]
    threshold = sorted(float(r["daily_loss_bp"]) for r in prior)[math.ceil(.95*len(prior))-1]
    assert len(prior)==40 and max(r["terminal"] for r in prior)<min(source_books)
    covered = {r["signal"]:r for r in records("china_long_stress_coverage.csv")}
    assert set(covered)==set(source_books)==set(pressure)
    for pathfile, sumfile, accept_field, gain_field, loss_field, avgfield, esfield, hinge in (
        ("china_long_stress_windows.csv", "china_long_stress_summary.csv", "accepted", "gated_net_bp",
         "gated_loss_bp", "gated_net_bp", "gated_es_diff_bp", False),
        ("china_stress_hinge_windows.csv", "china_stress_hinge_summary.csv", "hinge_ok", "hinge_net_bp",
         "hinge_loss_bp", "net_gain_bp", "es_change_bp", True)):
        groups = defaultdict(list)
        for r in records(pathfile):
            key = r["signal"]
            old = source_books[key]
            cases = sorted(pressure[key], key=lambda x:x["first"])
            assert len(cases)==int(covered[key]["paths"])
            assert all(a["last"] < b["first"] for a,b in zip(cases,cases[1:]))
            assert all(a["last"] < covered[key]["recent_first"] <= key for a in cases)
            if hinge:
                gate = all(max(float(a["fees_loss_bp"])-threshold,0) <= max(float(a["daily_loss_bp"])-threshold,0)+1e-8 for a in cases)
            else:
                gate = all(float(a["gain_bp"])>=-1e-8 for a in cases)
            gate = gate and len(cases)==5
            assert gate==(r[accept_field]=="True")
            agree(r[gain_field], old["net_gain_bp"] if gate else 0)
            agree(r[loss_field], old["alt_loss_bp"] if gate else old["daily_loss_bp"])
            groups["november" if key.startswith("2026-11") else "feb_jul"].append((r,old,gate))
        for r in records(sumfile):
            group = groups[r["period"]]
            agree(len(group),r["windows"])
            agree(sum(ok for _,_,ok in group),r["accepted"])
            agree(sum(float(x[gain_field]) for x,_,_ in group)/len(group),r[avgfield])
            base = es95([-float(x["daily_loss_bp"]) for _,x,_ in group])
            agree(es95([-float(x[loss_field]) for x,_,_ in group])-base,r[esfield])
            if hinge:
                agree(threshold,r["attachment_bp"])
    early = records("china_early_band_previous_close_windows.csv")
    tape = defaultdict(list)
    for row in records("china_early_band_previous_close_days.csv"):
        tape[tuple(row[k] for k in ("signal","commission_rate_bp","method"))].append(row)
    for row in early:
        days = tape[tuple(row[k] for k in ("signal","commission_bp","method"))]
        assert len(days)==10 and len({d["date"] for d in days})==10
        agree(sum(float(d["net_change_bp"]) for d in days), -float(row["alt_loss_bp"]))
        agree(sum(int(d["tickets"]) for d in days), row["alt_fills"])
    for r in records("china_early_band_previous_close_summary.csv"):
        check_group([x for x in early if x["commission_bp"]==r["commission_bp"] and x["method"]=="band02"],r|{"windows":r["scored"]})
    widths = defaultdict(float)
    for r in records("china_early_band_clock_priority.csv"):
        widths[r["signal"],r["commission_bp"]] += float(r["net_interval_width_bp"])
    bounded = records("china_early_band_bounds_windows.csv")
    for r in bounded:
        agree(float(r["net_gain_hi"])-float(r["net_gain_lo"]), widths[r["signal"],r["commission_bp"]])
        agree(r["net_gain_hi"],float(r["daily_loss_hi"])-float(r["band_loss_lo"]))
        agree(r["net_gain_lo"],float(r["daily_loss_lo"])-float(r["band_loss_hi"]))
        assert float(r["max_possible_prefunding_cash_pct"])<0
    for r in records("china_early_band_bounds_summary.csv"):
        g = [x for x in bounded if x["commission_bp"]==r["commission_bp"]]
        assert len(g)==3 and sum(int(x["unknown_cells"]) for x in g)==120
        for k in ("net_gain_lo","net_gain_hi"):
            agree(sum(float(x[k]) for x in g)/len(g),r[k])
        for k in ("daily","band"):
            for side in ("lo","hi"):
                agree(es95([-float(x[k+"_loss_"+side]) for x in g]),r[k+"_es_"+side])
        agree(float(r["band_es_lo"])-float(r["daily_es_hi"]),r["es_change_lo"])
        agree(float(r["band_es_hi"])-float(r["daily_es_lo"]),r["es_change_hi"])
    cases = defaultdict(list)
    prefix = "china_stress_assignment"
    key_fields = ("signal", "names", "adv_band", "cap_band", "method")
    books = {}
    switches = defaultdict(list)
    for year in (2024, 2025, 2026):
        rows = records(f"{prefix}_{year}_windows.csv.gz")
        for r in rows:
            key = tuple(r[k] for k in key_fields)
            assert key not in books and r["archive_last"] < r["risk_history_first"] <= r["signal"] < r["terminal"]
            books[key] = r
        for r in records(f"{prefix}_{year}_stress.csv.gz"):
            key = tuple(r[k] for k in key_fields)
            agree(float(r["daily_loss_bp"]) - float(r["alt_loss_bp"]), r["net_gain_bp"])
            assert r["last"] < books[key]["risk_history_first"]
            cases[key].append(r)
        for r in records(f"{prefix}_{year}_choices.csv.gz"):
            key = tuple(r[k] for k in key_fields[:-1])
            switches[key].append(r)
    assert len(books) == (319+13)*3 and len(switches) == 332
    for key, group in switches.items():
        assert len(group) == len({r["symbol"] for r in group}) == int(key[1])
        for method in ("stress_subset", "fees_es", "veto"):
            book = books[(*key,method)]
            selected = [r for r in group if r[method] == "1"]
            agree(len(selected), book["selected_names"])
            stress = sorted(cases[(*key,method)], key=lambda r:r["first"])
            if stress:
                assert len(stress) == 5 and all(a["last"] < b["first"] for a,b in zip(stress,stress[1:]))
                agree(min(float(r["net_gain_bp"]) for r in stress), book["worst_stress_net_bp"])
            if method == "stress_subset":
                if book["reason"] == "solved":
                    assert len(stress)==5 and float(book["worst_stress_net_bp"])>=-1.01e-9
                    assert int(book["paths"])>=60 and float(book["predicted_es_diff_bp"])<=2e-8
                else:
                    assert not selected
            if key[0].startswith("2026"):
                for field in ("net_gain_bp","D_bp","cost_saved_bp","spread_saved_bp","commission_saved_bp",
                              "impact_saved_bp","funding_saved_bp","stamp_tax_saved_bp"):
                    agree(sum(float(r[field]) for r in selected), book[field])
                agree(sum(float(r["fills_saved"]) for r in selected),int(book["daily_fills"])-int(book["alt_fills"]))
    for summary in records(f"{prefix}_summary.csv"):
        style = tuple(summary[k] for k in key_fields[1:])
        group = [r for key,r in books.items() if key[1:]==style]
        period = summary["period"]
        if period=="pooled":
            group = [r for r in group if r["year"] in ("2024","2025")]
        elif period=="2026_feb_jul":
            group = [r for r in group if "2026-02" <= r["signal"] < "2026-08"]
        elif period=="2026_nov":
            row, = [r for r in group if r["signal"].startswith("2026-11")]
            for old,new in (("daily_loss_bp","daily_realized_loss_bp"),("alt_loss_bp","alt_realized_loss_bp"),
                            ("net_gain_bp","net_gain_bp")):
                agree(row[old], summary[new])
            assert not summary["es_change_bp"]
            continue
        else:
            group = [r for r in group if r["year"]==period]
        check_group(group,summary)
    paired = records("china_early_paired_windows.csv")
    for summary in records("china_early_paired_summary.csv"):
        cohort = [r for r in paired if r["commission_bp"]==summary["commission_bp"]]
        assert len(cohort)==3
        for side in ("lo","hi"):
            field = "net_gain_"+side
            agree(sum(float(r[field]) for r in cohort)/3,summary[field])
        assert float(summary["es_change_lo"]) <= float(summary["feasible_es_lo"]) < 0
        assert float(summary["es_change_hi"]) >= float(summary["feasible_es_hi"]) > 0
    index_iv = records("china_index_iv_source.csv")
    assert len(index_iv)==30 and len({r["date"] for r in index_iv})==15
    assert sum(r["monthly_match"]=="True" for r in index_iv)==26
    for row in index_iv:
        lo,hi = float(row["short_days"]),float(row["long_days"])
        assert lo<=30<=hi and row["status"]=="covered"
        weight = (30-lo)/(hi-lo) if lo != hi else 0
        agree(math.sqrt(((1-weight)*lo*float(row["short_iv"])**2 + weight*hi*float(row["long_iv"])**2)/30),row["iv30"])
    marks = records("china_index_iv_windows.csv")
    assert len(marks)==78
    for r in marks:
        assert r["status"]=="covered"
        for book in ("daily","alt"):
            agree(float(r["old_"+book+"_loss_bp"])+float(r["liability_shift_bp"]),r["new_"+book+"_loss_bp"])
        agree(float(r["new_daily_loss_bp"])-float(r["new_alt_loss_bp"]),r["net_gain_bp"])
    for s in records("china_index_iv_summary.csv"):
        group = [r for r in marks if r["method"]==s["method"] and r["quote"]==s["quote"] and
                 r["signal"].startswith("2026-11")==(s["period"]=="november")]
        agree(len(group), s["covered"])
        for book in ("daily","alt"):
            field = f"new_{book}_loss_bp"
            if len(group)==1:
                agree(group[0][field],s[f"new_{book}_realized_loss_bp"])
            else:
                agree(es95([-float(r[field]) for r in group]),s[f"new_{book}_es_bp"])
                assert max(group,key=lambda r:float(r[field]))["signal"]==s[f"new_{book}_tail"]
    signs = defaultdict(list)
    for r in records("china_index_iv_loading.csv"):
        signs[r["method"],r["quote"]].append(r)
        low,high = float(r["es_lower_bp"]),float(r["es_upper_bp"])
        assert low <= high+1e-9
        if r["sign"]=="more_loss":
            assert low>0
        elif r["sign"]=="less_loss":
            assert high<0
        elif r["sign"]=="equal":
            assert max(abs(low),abs(high))<=1e-9
        else:
            assert r["sign"]=="boundary" and float(r["right"])-float(r["left"])<=0.0001
    assert len(signs)==6
    for g in signs.values():
        assert float(g[0]["left"])==0 and float(g[-1]["right"])==1
        assert all(float(a["right"])==float(b["left"]) for a,b in zip(g,g[1:]))
    check_option_valuations(records,agree)
    check_renewal_results(records,agree)
    print("Verified US and Shenzhen hedge accounts, 332 portfolio assignments, US quote witnesses, US IV loadings and Shenzhen ETF valuations.")


def check_option_valuations(records,agree):
    observed = {r["start"]:r for year in (2013,2014,2015)
                for r in records(f"us_band_confirm_{year}_windows.csv") if r["method"]=="band02"}
    assert len(observed)==69
    responses = records("us_iv_proxy_responses.csv")
    assert len(responses)==138
    for r in responses:
        assert (r["eligible"]=="True")== (int(r["names"])>=45 and float(r["nominal_share"])>=.95)
    for r in records("us_iv_proxy_elasticity.csv"):
        g=[i for i in responses if i["target"]==r["target"] and i["eligible"]=="True" and
           (r["period"]=="pooled" or r["period"]==i["year"] or
            r["period"]=="train" and i["year"]=="2013" or r["period"]=="holdout" and i["year"]!="2013")]
        x=[float(i[r["proxy"]]) for i in g]
        y=[float(i["stock_change"]) for i in g]
        agree(sum(a*b for a,b in zip(x,y))/sum(a*a for a in x),r["slope"])
        agree(math.sqrt(sum((b-float(r["train_slope"])*a)**2 for a,b in zip(x,y))/len(g)),r["rmse_train"])
    for r in records("us_iv_proxy_windows.csv"):
        old=observed[r["start"]]
        agree(-float(old["daily_pnl_bp"]),r["observed_daily_bp"])
        agree(-float(old["alt_pnl_bp"]),r["observed_band_bp"])
        agree(old["net_gain_bp"],r["gain_bp"])
        assert int(r["iv_names"])+int(r["unchanged_missing"])==50
    cert=records("us_iv_quote_witnesses.csv")
    for r in records("us_iv_quote_summary.csv"):
        for side,stem in (("minimum","min"),("maximum","max")):
            g=[x for x in cert if (x["period"],x["ends"],x["side"])==(r["period"],r["ends"],side)]
            agree(len(g),r["books"])
            for x in g:
                agree(-float(observed[x["start"]]["daily_pnl_bp"]),x["old_daily_bp"])
                agree(-float(observed[x["start"]]["alt_pnl_bp"]),x["old_band_bp"])
            old=[-float(x["old_daily_bp"])-float(x["common_shift_bp"]) for x in g]
            band=[-float(x["old_band_bp"])-float(x["common_shift_bp"]) for x in g]
            agree(es95(band)-es95(old),r[stem+"_feasible_bp"])
            agree(r[stem+"_feasible_bp"],r[stem+"_outer_bp"])
        assert 0<float(r["positive_at"])-float(r["no_positive_up_to"])<=.005
    conventions=records("us_iv_quote_conventions.csv")
    for r in records("us_iv_quote_convention_bounds.csv"):
        g=[x for x in conventions if x["method"]==r["method"]]
        assert len({x["signal"] for x in g})==len(g)==69
        agree(es95([-float(x["alt_loss_bp"]) for x in g])-es95([-float(x["daily_loss_bp"]) for x in g]),r["es_change_bp"])
        assert (float(r["net_joint_lo"])>0 and float(r["es_joint_hi"])<=0)==(r["joint_pass"]=="True")
    gate = records("us_quote_gate_windows.csv")
    assert len(gate)==69*4
    for r in gate:
        cell = 2*int(float(r["opening_width_bp"])>float(r["spread_cut_bp"]))+int(float(r["gamma_names"])>float(r["gamma_cut"]))
        if r["eligible"] != "True":
            cell=-1
        assert int(r["cell"])==cell
        use = int(cell>=0 and bool(int(r["mask"]) & (1<<cell)))
        assert use==int(r["active"])
        source=observed[r["start"]]
        agree(use*float(source["net_gain_bp"]),r["net_gain_bp"])
        agree(use*float(source["cost_saved_bp"]),r["saving_bp"])
        agree(use*float(source["gross_holding_gain_bp"]),r["holding_bp"])
        agree(-float(source["daily_pnl_bp"])-float(r["net_gain_bp"]),r["alt_loss_bp"])
    for r in records("us_quote_gate_summary.csv"):
        g=[x for x in gate if x["method"]==r["method"] and (r["period"]==x["year"] or
             r["period"]=="train" and x["year"]=="2013" or r["period"]=="holdout" and x["year"]>"2013")]
        agree(len(g),r["books"])
        agree(sum(int(x["active"]) for x in g),r["band_books"])
        agree(sum(float(x["net_gain_bp"]) for x in g)/len(g),r["gain_bp"])
        agree(es95([-float(x["alt_loss_bp"]) for x in g])-es95([-float(x["daily_loss_bp"]) for x in g]),r["mid_es_change_bp"])
    training=records("us_quote_gate_training.csv")
    for method,key in (("robust_fit","robust_upper_bp"),("mid_fit","mid_es_change_bp")):
        candidates=[r for r in training if float(r[key])<=1e-8]
        top=max(float(r["gain_bp"]) for r in candidates)
        chosen=min((int(r["ncells"]),int(r["mask"])) for r in candidates if float(r["gain_bp"])>=top-1e-10)[1]
        assert all(int(r["mask"])==chosen for r in gate if r["method"]==method)
    etf=records("china_etf_iv_windows.csv")
    assert len(etf)==78
    for r in records("china_etf_iv_summary.csv"):
        rows=[x for x in etf if (x["method"],x["mode"])==(r["method"],r["mode"])
              and x["signal"].startswith("2026-11")==(r["period"]=="november")]
        valued=[x for x in rows if x["status"]=="covered"]
        agree(len(valued),r["covered"])
        agree(len(rows),r["windows"])
        for x in valued:
            agree(float(x["old_daily_loss_bp"])+float(x["liability_shift_bp"]),x["new_daily_loss_bp"])
            agree(float(x["new_daily_loss_bp"])-float(x["new_alt_loss_bp"]),x["net_gain_bp"])
        if len(rows)>1:
            bounds=[max(float(x["new_alt_loss_bp"]) for x in valued)-max(float(x["new_daily_loss_bp"]) for x in valued)]
            bounds.extend(-float(x["net_gain_bp"]) for x in rows if x["status"]!="covered")
            agree(min(bounds),r["whole_es_difference_lower"])
            agree(max(bounds),r["whole_es_difference_upper"])


def check_renewal_results(records, agree):
    years = (2013, 2014, 2015, 2019, 2021, 2023, 2025)
    us = []
    for year in years:
        w = records(f"us_renewal_{year}_windows.csv")
        coverage = records(f"us_renewal_{year}_coverage.csv")
        assert len(w) == 8 * sum(r["status"] == "complete" for r in coverage)
        for r in w:
            agree(float(r["alt_pnl_bp"]) - float(r["daily_pnl_bp"]), r["net_gain_bp"])
            agree(float(r["cost_saved_bp"]) + float(r["gross_holding_gain_bp"]), r["net_gain_bp"])
        us.extend(w)
    for r in records("us_renewal_summary.csv"):
        if r["period"] == "early_holdout":
            use = (2014, 2015)
        elif r["period"] == "later":
            use = (2019, 2021, 2023, 2025)
        else:
            use = (int(r["period"]),)
        g = [i for i in us if int(i["year"]) in use and i["names"] == r["names"] and i["method"] == r["method"]]
        agree(len(g), r["windows"])
        agree(sum(float(i["net_gain_bp"]) for i in g) / len(g), r["net_gain_bp"])
        for quote in ("mid", "ask"):
            for name in ("daily", "alt"):
                pnl = [float(i[f"{name}_pnl_bp"]) - (float(i["both_ask_shift_bp"]) if quote == "ask" else 0) for i in g]
                agree(es95(pnl), r[f"{name}_es_{quote}_bp"])
    selection = records("us_renewal_selection.csv")
    for r in (i for i in selection if i["chosen"] == "True"):
        feasible = [i for i in selection if i["allowance"] == r["allowance"] and
                    max(float(i["es_mid_bp"]),float(i["es_ask_bp"])) <= float(r["allowance"])+1e-8]
        agree(max(float(i["net_gain_bp"]) for i in feasible), r["net_gain_bp"])
    china = [i for year in (2024,2025,2026) for i in records(f"china_renewal_windows_{year}.csv.gz")]
    assert len(china) == 4 * 332
    for i in china:
        agree(float(i["daily_loss_bp"]) - float(i["alt_loss_bp"]), i["net_gain_bp"])
        agree(float(i["holding_gain_bp"]) + float(i["cost_saved_bp"]), i["net_gain_bp"])
    audit = records("us_renewal_source_audit.csv")
    assert sum(int(i["series_dates"]) for i in audit) == 8250
    discrete = [i for y in years for i in records(f"us_discrete_{y}_windows.csv")]
    controls = {(i["start"],i["names"],i["method"]):i for i in us}
    for i in discrete:
        agree(float(i["alt_pnl_bp"])-float(i["daily_pnl_bp"]),i["net_gain_bp"])
        if i["method"] in ("daily","band02","renew_four"):
            original=controls[(i["start"],i["names"],i["method"])]
            for col in ("alt_pnl_bp","cost_saved_bp","tickets"):
                agree(i[col],original[col])
    discrete_selection=records("us_discrete_selection.csv")
    for r in (i for i in discrete_selection if i["chosen"]=="True"):
        feasible=[i for i in discrete_selection if i["allowance"]==r["allowance"] and
                  max(float(i["es_mid_bp"]),float(i["es_ask_bp"]))<=float(r["allowance"])+1e-8]
        agree(max(float(i["net_gain_bp"]) for i in feasible),r["net_gain_bp"])
    fresh = records("us_renewal_2018_coverage.csv")
    full = {(r["start"],r["names"]) for r in fresh if r["status"]=="complete"}
    assert len(fresh)==8 and len(full)==6
    holdout = records("us_discrete_2018_windows.csv")
    assert len(holdout)==6*len(full) and {(i["start"],i["names"]) for i in holdout}==full
    for i in holdout:
        agree(float(i["cost_saved_bp"])+float(i["gross_holding_gain_bp"]),i["net_gain_bp"])
    july=records("us_renewal_2018_july_windows.csv")
    assert len(july)==12 and set(r["start"] for r in july)=={"2018-07-10"}
    for r in july:
        agree(float(r["alt_pnl_bp"])-float(r["daily_pnl_bp"]),r["net_gain_bp"])
    fee=records("us_renewal_late_fee_windows.csv")
    assert len(fee)==2*(73+61)
    for r in records("us_renewal_late_fee_summary.csv"):
        g=[i for i in fee if i["names"]==r["names"] and float(i["floor"])==float(r["floor"])]
        agree(len(g),r["windows"])
        agree(sum(float(i["net_gain_bp"]) for i in g)/len(g),r["net_gain_bp"])
        for leg in ("daily","alt"):
            pnl=[-float(i[f"{leg}_loss_bp"])-(float(i["shift_bp"]) if r["quote"]=="ask" else 0.) for i in g]
            agree(es95(pnl),r[f"{leg}_es_bp"])
    stationary=records("us_discrete_stationary_checks.csv")
    assert len(stationary)==14 and all(0<float(i["probability"])<=1 for i in stationary)
    agree(stationary[0]["mean_abs_order"],math.sqrt(2/math.pi))
    clock = records("us_renewal_clock_windows.csv")
    for r in records("us_renewal_clock_summary.csv"):
        if r["period"]!="later":
            continue
        g=[i for i in clock if i["names"]==r["names"] and int(i["year"])>2015 and
           (r["duration_bin"]=="all" or r["duration_bin"]==i["duration_bin"])]
        for col in ("cells","predicted_crossings","signal_crossings","spot_gamma_crossings"):
            agree(sum(float(i[col]) for i in g),r[col])
    print("Verified renewal and daily-clock books, ES, frozen selections, six strict 2018 holdouts and 332 Shenzhen accounts.")


def check(local=False):
    with REPORT.open("rb") as report:
        if report.read(5) != b"%PDF-":
            raise ValueError(f"Invalid PDF: {REPORT}")
    if not matches_alias(REPORT_SHORTCUT, REPORT):
        raise ValueError(f"Unexpected report copy: {REPORT_SHORTCUT}")
    manifest = json.loads((ROOT / "maintenance/organization_moves.json").read_text(encoding="utf-8"))
    for row in manifest["moves"]:
        p = ROOT / row["new_path"]
        if p.suffix == ".pdf" and not local:
            continue
        if p.stat().st_size != row["bytes"] or hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Moved source changed: {p}")
    pages = [(ROOT / page, (ROOT / page).parent) for page in PAGES]
    if local:
        for path, target in {**LOCAL_REPORTS, **DESKTOP_LINKS}.items():
            if not matches_alias(path, target):
                raise ValueError(f"Broken or unexpected local link: {path}")
        pages.append((DESKTOP_HOME, ROOT.parent))
    count = 0
    for page, base in pages:
        for target in MARKDOWN_LINK.findall(page.read_text(encoding="utf-8")):
            target = unquote(target.strip("<>").split("#", 1)[0])
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            if not (base / target).exists():
                raise ValueError(f"Broken link in {page.name}: {target}")
            count += 1
    check_style_results()
    check_us_delta_ledgers()
    check_band_ledgers()
    check_ticket_ledgers()
    check_structural_ledgers()
    check_reset_ledgers()
    check_hedge_assignment()
    print(f"Verified report, archived text and {count} document links.")


def inventory():
    rows, totals = [], defaultdict(lambda: {"files": 0, "bytes": 0, "symlinks": 0, "extensions": Counter()})
    excluded_outputs = {"maintenance/inventory.json", "docs/FILE_INVENTORY.md"}
    for base, dirs, files in os.walk(ROOT, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE)
        for name in sorted(files):
            if name in EXCLUDE:
                continue
            path = Path(base) / name
            rel = path.relative_to(ROOT).as_posix()
            if rel in excluded_outputs:
                continue
            st = path.lstat()
            row = {"path": rel, "bytes": st.st_size, "symlink": path.is_symlink()}
            if path.is_symlink():
                row["target"] = os.readlink(path)
                row["target_exists"] = path.exists()
            rows.append(row)
            group = rel.split("/")[0] if "/" in rel else "(root files)"
            total = totals[group]
            if row["symlink"]:
                total["symlinks"] += 1
            else:
                total["files"] += 1
                total["bytes"] += st.st_size
                total["extensions"][path.suffix or "no extension"] += 1
    now = datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds")
    payload = {"generated_at": now, "root": str(ROOT), "excludes": sorted(EXCLUDE),
               "notes": "Metadata only; no directory symlinks followed. Inventory outputs excluded.",
               "totals": dict(totals), "files": rows}
    (ROOT / "maintenance/inventory.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    lines = ["# 文件清点", "", f"生成时间：{now}。通过 `maintenance/workspace.py inventory` 生成。", "",
             "按全目录元数据清点；排除Git内部、Python缓存、环境、node_modules和Finder元数据。符号链接单列，不重复计算目标。", "",
             "| 目录 | 普通文件数 | 大小（GiB） | 符号链接 | 主要扩展名 |",
             "|---|---:|---:|---:|---|"]
    for name, total in sorted(totals.items()):
        ext = ", ".join(f"{k}: {v}" for k, v in total["extensions"].most_common(4))
        lines.append(f"| `{name}` | {total['files']:,} | {total['bytes']/1024**3:.3f} | {total['symlinks']} | {ext} |")
    size = sum(t["bytes"] for t in totals.values())
    count = sum(t["files"] for t in totals.values())
    lines.extend(["", f"合计：{count:,} 个普通文件，{size/1024**3:.2f} GiB。清单自身不计入。", "",
                  "完整逐文件路径和大小保存在本地 `maintenance/inventory.json`，不纳入Git。", "",
                  "大小不代表研究资格：`data_ext2/`、`data_ext3/`及含退市股票的目录属于历史存留；整理不将它们自动纳入当前样本。", "",
                  "`data/`含个股日线、分钟线、ETF日线等，但目录存在不证明覆盖完整、时间戳可用或等同于真实业务数据。", "",
                  "[返回项目首页](../README.md) · [整理记录](../maintenance/README.md)"])
    (ROOT / "docs/FILE_INVENTORY.md").write_text("\n".join(lines) + "\n")
    print(f"Inventoried {count:,} regular files, {size/1024**3:.2f} GiB; raw data contents not read.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check_command = commands.add_parser("check", help="Verify a standalone checkout")
    check_command.add_argument("--local", action="store_true", help="Also require original local reports and desktop shortcuts")
    links_command = commands.add_parser("links", help="Restore available report shortcuts")
    links_command.add_argument("--workspace", action="store_true", help="Also create shortcuts in the checkout's parent directory")
    links_command.add_argument("--refresh", action="store_true", help="Rewrite copied shortcuts whose source page has changed")
    commands.add_parser("inventory", help="Regenerate the inventory for this machine")
    args = parser.parse_args()
    if args.action == "check":
        check(local=args.local)
    elif args.action == "links":
        links(workspace=args.workspace, refresh=args.refresh)
    else:
        inventory()
