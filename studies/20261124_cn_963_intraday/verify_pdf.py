"""Check every printed foldout row, its numeric values and its live rulebook destination."""

from collections import defaultdict
import re
import pandas as pd
import pymupdf
from cohorts import GROUPS
from market_sources import HERE, ROOT
from rulebook import BOOKS, rid
from trader_pdf import cash


def main():
    doc = pymupdf.open(ROOT / "deliverables/20_cn_963_intraday.pdf")
    summaries = pd.read_csv(HERE / "all_rules.csv").set_index(["group", "rule"]).sort_index()
    years = pd.read_csv(HERE / "annual.csv")
    years["weighted_tail"] = years.tail_cny * years.books
    grouped = years.groupby(["group", "rule"])
    tails = grouped.weighted_tail.sum() / grouped.books.sum()
    pages = [n for _, t, n in doc.get_toc() if "全部规则与年度尾部" in t]
    assert len(pages) == len(GROUPS)
    table = {rid(k): k for k in BOOKS}
    destinations = {}
    for i in range(max(pages), len(doc)):
        for word in doc[i].get_text("words"):
            if word[4] in BOOKS:
                destinations.setdefault((i, word[4]), []).append(word[1])
    for g, number in zip(GROUPS, pages):
        page = doc[number - 1]
        links = page.get_links()
        words = page.get_text("words")
        assert len(links) == len(BOOKS) + 2
        by_line = defaultdict(list)
        for word in words:
            by_line[round(word[1])].append(word)
        by_origin = {(round(l["from"].x0), round(l["from"].y0)): l for l in links}
        found = set()
        for x0, y0, x1, y1, id_, *rest in words:
            if not re.fullmatch(r"R\d{3}", id_) or y0 < 539:
                continue
            k = table[id_]
            assert k not in found
            found.add(k)
            row = summaries.loc[g, k]
            expected = [
                cash(row.mean_cny),
                cash(tails.loc[g, k]),
                cash(row.gain_cny),
                cash(row.saved_cny),
                f"{row.mean_pass_years}/{row.tail_pass_years}/{row.joint_years}",
            ]
            numeric = [
                w
                for iy in range(round(y0) - 1, round(y0) + 2)
                for w in by_line[iy]
                if abs(w[1] - y0) < 1 and x0 + 331 < w[2] < x0 + 780
            ]
            assert [w[4] for w in sorted(numeric)] == expected, (g, k, numeric, expected)
            ix, iy = round(x0 - 2), round(y0 - 2)
            link = next(by_origin[ix, y] for y in (iy, iy - 1, iy + 1) if (ix, y) in by_origin)
            assert link["from"].contains(pymupdf.Point(x0 + 4, y0 + 4))
            top = link["to"].y
            assert any(top < y < top + 27 for y in destinations.get((link["page"], k), [])), (g, k, top)
        assert found == set(BOOKS)
    for page in doc:
        assert not page.get_text().count("\ufffd")
        assert all(l["kind"] == pymupdf.LINK_GOTO and 0 <= l["page"] < len(doc) for l in page.get_links())
    print(
        f"{len(doc)} pages; {len(BOOKS) * len(GROUPS)} complete numeric comparisons and rule links verified"
    )


if __name__ == "__main__":
    main()
