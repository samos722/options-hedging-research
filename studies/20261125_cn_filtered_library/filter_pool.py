"""Publish the available settings after the ETF pause and assignment exclusions."""

import csv
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
FULL = STUDIES / "20261124_cn_full_library"
AUDIT = STUDIES / "20261125_cn_library_audit"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, fields, data):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


def assignment(stage, rule):
    if stage == "21":
        if rule.split("_")[1] == "50":
            return "代码排序隔只分配慢调"
    elif stage == "22":
        if rule.startswith("even-"):
            return "代码排序隔只分配慢调"
    elif stage == "20":
        if re.fullmatch(r"b(?:015|020|025|ww)_r[23]_(?:none|corr|gamma|either)", rule):
            return "代码名次取模决定何时放宽条带"
        if rule.endswith("_spread") or re.fullmatch(r"daily(?:25|50|75)_(?:m20_b10_target|open_close)", rule):
            return "代码等距选股分配不同指令"
        if rule in {"even_A", "even_B", "bi_rotate"}:
            return "代码名次奇偶分组"
        if rule == "half5":
            return "抽样顺序前半长期慢调"
    else:
        raise ValueError(stage)
    return ""


def main():
    catalog = read(FULL / "catalog.csv")
    flags = {row["sid"]: row for row in read(AUDIT / "screen.csv")}
    aliases = {row["sid"]: row["same_results_as"] for row in read(FULL / "aliases.csv")}
    assert len(flags) == len(catalog) == len({row["sid"] for row in catalog}) == 1841
    active, excluded, seen = [], [], Counter()
    for row in catalog:
        sid, rule, stage = row["sid"], row["rule"], row["stage"]
        audit = flags[sid]
        assert (audit["rule"], audit["stage"]) == (rule, stage)
        etf = audit["etf"]
        assert etf in {"True", "False"}
        reason = assignment(stage, rule)
        selector = rule.partition("-")[0]
        autocorr = stage == "22" and selector.startswith(("raw", "res"))
        assert autocorr == ("一阶自相关" in row["instruction"]), sid
        if etf == "True":
            status = "ETF 暂停"
        elif rule == "half5":
            status = "抽样顺序分组退出"
        elif reason:
            status = "代码分组退出"
        elif autocorr:
            status = "自相关选股退出"
            reason = "原始收益一阶自相关" if selector.startswith("raw") else "残差收益一阶自相关"
        else:
            status = "保留"
        seen[stage, status] += 1
        if status == "保留":
            active.append(row)
        else:
            excluded.append(dict(sid=sid, stage=stage, rule=rule, status=status, assignment=reason))

    # Cross-check the implementations against the catalog descriptions for every non-ETF setting.
    for row in catalog:
        if flags[row["sid"]]["etf"] != "False":
            continue
        literal = "代码" in row["instruction"] or "偶数位" in row["instruction"]
        inert = "_r1_" in row["rule"]
        has_code_effect = bool(assignment(row["stage"], row["rule"])) and row["rule"] != "half5"
        assert has_code_effect == (literal and not inert), row
    assert sum(row["status"] == "ETF 暂停" for row in excluded) == 1344
    base_ids = {row["sid"] for row in active}
    menu = read(STUDIES / "20261125_cn_simple_menu/menu.csv")
    assert {row["sid"] for row in menu} | {"R20-468", "R20-462"} <= base_ids
    write(HERE / "active.csv", list(catalog[0]), active)
    write(HERE / "excluded.csv", ["sid","stage","rule","status","assignment"], excluded)
    summary = []
    for stage in ("20", "21", "22"):
        summary.append(dict(stage=stage, total=sum(n for (s,_),n in seen.items() if s==stage),
                            etf_paused=seen[stage,"ETF 暂停"], code_removed=seen[stage,"代码分组退出"],
                            order_removed=seen[stage,"抽样顺序分组退出"],
                            autocorr_removed=seen[stage,"自相关选股退出"], active=seen[stage,"保留"]))
    write(HERE / "counts.csv", list(summary[0]), summary)
    distinct = len({aliases.get(sid,sid) for sid in base_ids})
    print(summary)
    print(f"Active labels: {len(active)}. Different historical results: {distinct}.")
    print("Excluded from stock-only:", Counter(row["assignment"] for row in excluded if row["status"]!="ETF 暂停"))


if __name__ == "__main__":
    main()
