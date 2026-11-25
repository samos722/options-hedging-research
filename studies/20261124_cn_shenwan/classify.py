"""Map each issuance-date roster using the effective Shenwan classification at that time."""

import io
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sources import CACHE, HERE, OUT, ROOT

ANCHOR = pd.Timestamp("2026-11-24 15:00")
# First-level names in the institute's 2011 revision, appendix of the research note in results.md.
OLD = dict(
    zip(
        [
            "11",
            "21",
            "22",
            "23",
            "24",
            "25",
            "26",
            "27",
            "31",
            "32",
            "33",
            "34",
            "35",
            "36",
            "37",
            "41",
            "42",
            "43",
            "44",
            "45",
            "46",
            "47",
            "51",
        ],
        [
            "农林牧渔",
            "采掘",
            "化工",
            "黑色金属",
            "有色金属",
            "建筑建材",
            "机械设备",
            "电子",
            "交运设备",
            "信息设备",
            "家用电器",
            "食品饮料",
            "纺织服装",
            "轻工制造",
            "医药生物",
            "公用事业",
            "交通运输",
            "房地产",
            "金融服务",
            "商业贸易",
            "餐饮旅游",
            "信息服务",
            "综合",
        ],
        strict=True,
    )
)


def dictionary(file):
    df = pd.read_excel(CACHE / file, dtype=str)
    l1 = df.loc[df["行业代码"].str.endswith("0000"), ["行业代码", "一级行业名称"]]
    assert l1["行业代码"].is_unique
    return dict(zip(l1["行业代码"].str[:2], l1["一级行业名称"], strict=True))


def vintage(date):
    if date < pd.Timestamp("2014-02-21"):
        return "2011"
    if date < pd.Timestamp("2021-07-30"):
        return "2014"
    return "2021"


def series():
    source = pd.read_excel(CACHE / "members.xls", dtype={"股票代码": str, "行业代码": str})
    source.columns = ["source_code", "effective", "classification", "modified"]
    source["effective"] = pd.to_datetime(source.effective)
    source["modified"] = pd.to_datetime(source.modified)
    source["code"] = source.source_code + ".SZ"
    alias = source.source_code.eq("300114")
    assert (source.loc[alias, "effective"] < "2025-02-17").all()
    source.loc[alias, "code"] = "302132.SZ"
    assert not source.duplicated(["code", "effective"]).any()
    roster = pd.read_csv(HERE.parent / "20261124_cn_1430_data/stock_listings.csv")[
        ["code", "name", "ipo"]
    ]
    assert len(roster) == roster.code.nunique() == 963
    old = pd.concat(
        [
            pd.read_csv(p, usecols=["code", "ind"], dtype=str)
            for p in (ROOT / "outputs/stocks/grid711/p3/final_book314").glob("feats_*.csv")
        ]
    ).drop_duplicates()
    old["code"] = old.code + ".SZ"
    assert old.code.nunique() == len(old) == 711 and old.ind.eq("其他").sum() == 102
    roster = roster.merge(old, on="code", how="left", validate="one_to_one").rename(
        columns={"ind": "legacy"}
    )
    obs = source[source.code.isin(roster.code)].sort_values("effective")
    assert set(obs.code) == set(roster.code)
    return roster, obs


def quote_dates():
    months = pd.read_csv(
        HERE.parent / "20261124_cn_low_turnover_monthly/monthly.csv", dtype={"issued": str}
    ).issued
    calendar = pd.read_csv(HERE.parent / "20261124_cn_1430_data/market_days.csv").calendar_date
    dates = pd.to_datetime(
        calendar.groupby(calendar.str[:7].str.replace("-", "")).first().loc[months]
    ).tolist()
    assert len(dates) == len(set(dates)) == 155 and dates[-1].strftime("%Y-%m") == "2025-11"
    return dates


def read_quotes(dates):
    path = ROOT / "data/cn_963_1430_close/prices_963_qfq.parquet"
    cols = ["code", "date", "price_1430_qfq", "close_qfq"]
    field = pq.ParquetFile(path).schema_arrow.field("date").type
    d = pq.read_table(
        path, columns=cols, filters=[("date", "in", pa.array(dates, type=field))]
    ).to_pandas()
    d["code"] = d.code + ".SZ"
    assert len(d) == 963 * len(dates) and not d.duplicated(["code", "date"]).any()
    d["has_close"] = d.close_qfq.notna()
    d["has_both"] = d.has_close & d.price_1430_qfq.notna()
    return d[["date", "code", "has_close", "has_both"]]


def classify(roster, obs, dates, dicts):
    grid = roster.merge(pd.DataFrame({"date": dates}), how="cross")
    grid["asof"] = grid.date.astype("datetime64[ns]") + pd.Timedelta(hours=14, minutes=30)
    grid.loc[grid.date.eq(ANCHOR.normalize()), "asof"] = ANCHOR
    grid = pd.merge_asof(
        grid.sort_values("asof"),
        obs,
        left_on="asof",
        right_on="effective",
        by="code",
        direction="backward",
    )
    grid["version"] = grid.date.map(vintage)
    grid["l1_code"] = grid.classification.str[:2]
    grid["l1"] = pd.Series(index=grid.index, dtype=object)
    for version, ix in grid.groupby("version").groups.items():
        grid.loc[ix, "l1"] = grid.loc[ix, "l1_code"].map(dicts[version])
    pre = grid.date.lt(pd.to_datetime(grid.ipo))
    grid.loc[pre, ["classification", "l1_code", "l1", "source_code", "modified", "effective"]] = None
    grid = grid.merge(read_quotes(dates), on=["code", "date"], validate="one_to_one")
    assert not grid.loc[grid.has_close, "effective"].gt(grid.loc[grid.has_close, "asof"]).any()
    return grid


def alternate(grid):
    with ZipFile(CACHE / "shenwan_industry.zip") as z:

        def load(path):
            return pd.read_parquet(io.BytesIO(z.read("shenwan_industry/" + path + ".parquet")))

        cat = (
            load("2026-10/industry_catalog")
            .query("level==1")[["industry_index", "industry_name"]]
            .drop_duplicates()
        )
        names = cat.set_index("industry_index").industry_name
        comp = []
        for index, name in names.items():
            data = json.loads((CACHE / f"index_{index}.json").read_bytes())["data"]
            assert data["count"] == len(data["results"])
            comp.extend(
                (r["stockcode"] + ".SZ", name) for r in data["results"] if r["stockcode"][0] in "03"
            )
        idx = pd.DataFrame(comp, columns=["code", "index_l1"])
        assert idx.code.is_unique
        current = grid[grid.date.eq(ANCHOR.normalize())].merge(
            idx, how="left", on="code", validate="one_to_one"
        )
        assert current.l1.notna().all() and current.index_l1.eq(current.l1).all()
        checks = []
        for day, g in grid[grid.has_close & grid.date.between("2016-01-01", "2025-11-30")].groupby(
            "date"
        ):
            month = day.strftime("%Y-%m")
            b = load(month + "/industry_baseline").query("level==1")
            latest = load(month + "/industry_changes")
            ev = latest[(latest.level == 1) & (pd.to_datetime(latest.date) <= day)]
            pool = set(zip(b.symbol, b.industry_code, strict=True))
            for action in ["REMOVE", "ADD"]:
                changes = ev[ev.action == action]
                pairs = set(zip(changes.symbol, changes.industry_code, strict=True))
                if action == "REMOVE":
                    pool -= pairs
                else:
                    pool |= pairs
            other = pd.DataFrame(sorted(pool), columns=["code", "archive_code"])
            other = other[other.code.str.endswith(".SZ")].copy()
            if day < pd.Timestamp("2025-02-17"):
                other["code"] = other.code.replace("300114.SZ", "302132.SZ")
            sets = other.groupby("code").archive_code.agg(lambda a: "|".join(sorted(set(a.str[1:]))))
            match = g[["code", "name", "date", "l1", "l1_code"]].join(sets, on="code").copy()
            match["comparison"] = np.select(
                [match.archive_code.isna(), match.l1_code.isna(), match.archive_code.eq(match.l1_code)],
                ["比较源无记录", "主源无记录", "一致"],
                default="存异",
            )
            checks.append(match)
    return current, pd.concat(checks, ignore_index=True)


def csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    roster, obs = series()
    dicts = {
        "2011": OLD,
        "2014": dictionary("src_SwClass2021-SwClassCode_2014.xls"),
        "2021": dictionary("dictionary.xls"),
    }
    assert [len(x) for x in dicts.values()] == [23, 28, 31]
    dates = quote_dates()
    grid = classify(roster, obs, dates + [ANCHOR.normalize()], dicts)
    current, checks = alternate(grid)
    history = grid[grid.date.isin(dates)].merge(
        checks[["code", "date", "archive_code", "comparison"]],
        on=["code", "date"],
        how="left",
        validate="one_to_one",
    )
    history["comparison"] = history.comparison.fillna("未对照")
    export = current[
        [
            "code",
            "name",
            "legacy",
            "l1",
            "l1_code",
            "classification",
            "effective",
            "modified",
            "index_l1",
        ]
    ].copy()
    export["l1_code"] = export.l1_code + "0000"
    export.columns = [
        "股票代码",
        "清单名称",
        "旧711只分组",
        "申万一级行业",
        "一级行业代码",
        "申万明细行业代码",
        "该明细计入时间",
        "源表最后更新时间",
        "官网一级指数成分复核",
    ]
    export = export.sort_values(["申万一级行业", "股票代码"])
    csv(export, OUT / "963只申万行业.csv")
    csv(export[export["旧711只分组"].eq("其他")], OUT / "原其他102只去向.csv")
    counts = pd.DataFrame({"申万一级行业": list(dicts["2021"].values())})
    counts["清单股票数"] = counts["申万一级行业"].map(current.groupby("l1").size()).fillna(0).astype(int)
    counts["原其他股票数"] = (
        counts["申万一级行业"]
        .map(current[current.legacy == "其他"].groupby("l1").size())
        .fillna(0)
        .astype(int)
    )
    counts = counts.sort_values(["清单股票数", "申万一级行业"], ascending=[False, True])
    assert counts["清单股票数"].sum() == 963 and counts["原其他股票数"].sum() == 102
    csv(counts, HERE / "current_counts.csv")
    cross = (
        pd.crosstab(current.legacy.fillna("新增252只"), current.l1).rename_axis("原分组").reset_index()
    )
    csv(cross, HERE / "crosswalk.csv")
    history.to_parquet(OUT / "155个月初逐股归属.parquet", index=False)
    checks.to_parquet(OUT / "历史二源对照.parquet", index=False)
    exceptions = history[history.has_close & (history.l1.isna() | history.comparison.eq("存异"))]
    exception_cols = ["date", "code", "name", "l1", "l1_code", "archive_code", "comparison"]
    exceptions = exceptions[exception_cols].copy()
    exceptions.columns = [
        "起息日",
        "股票代码",
        "清单名称",
        "申万主表行业",
        "主表一级前缀",
        "比较源一级前缀",
        "核对结果",
    ]
    csv(exceptions.sort_values(["起息日", "股票代码"]), OUT / "历史缺失与分歧.csv")
    summary = history.groupby("date").agg(有收盘价=("has_close", "sum"), 有两价=("has_both", "sum"))
    summary["有收盘价但无行业"] = (
        history[history.has_close & history.l1.isna()]
        .groupby("date")
        .size()
        .reindex(summary.index, fill_value=0)
    )
    summary = summary.join(pd.crosstab(checks.date, checks.comparison))
    csv(summary.reset_index(), HERE / "month_checks.csv")
    capacity = []
    for day, group in history.groupby("date"):
        for cat, name in dicts[vintage(day)].items():
            eligible = group[group.l1_code.eq(cat)]
            count_clean = (eligible.has_close & eligible.comparison.ne("存异")).sum()
            capacity.append(
                [
                    day,
                    cat + "0000",
                    name,
                    int(eligible.has_close.sum()),
                    int(eligible.has_both.sum()),
                    int(count_clean),
                ]
            )
    capacity = pd.DataFrame(
        capacity,
        columns=[
            "起息日",
            "一级行业代码",
            "当期行业名称",
            "有收盘价只数",
            "14时30及收盘均有价只数",
            "剔除已知跨源分类分歧后只数",
        ],
    )
    csv(capacity, HERE / "monthly_capacity.csv")
    print(
        "Current", current.l1.nunique(), "of 31; other", current[current.legacy == "其他"].l1.nunique()
    )
    print(
        "Unclassified with close",
        summary["有收盘价但无行业"].sum(),
        "of",
        history.has_close.sum(),
        "dual",
        history.has_both.sum(),
    )
    print("Historical checks", checks.comparison.value_counts().to_dict())
    print(
        capacity.groupby("当期行业名称")
        .agg(
            months=("起息日", "size"),
            min_names=("有收盘价只数", "min"),
            months50=("有收盘价只数", lambda s: s.ge(50).sum()),
        )
        .sort_values("months50", ascending=False)
        .head(13)
    )


if __name__ == "__main__":
    main()
