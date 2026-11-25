"""Count the fixed Shenzhen roster under CNI level one and Shenwan level two."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sources import API, CACHE, HEADERS, HERE, OUT

CNI = "https://www.cnindex.com.cn/zh_information/data_resource/fljg/202605/P020260529689355943295.xlsx"


def fetch(path, url, *, shenwan=False):
    if not path.exists():
        with requests.Session() as session:
            retry = Retry(total=3, backoff_factor=0.5, status_forcelist=[429, 502, 503, 504])
            session.mount("https://", HTTPAdapter(max_retries=retry))
            response = session.get(
                url,
                headers=HEADERS if shenwan else {},
                verify=str(CACHE / "ca.pem") if shenwan else True,
                timeout=(8, 25),
            )
            response.raise_for_status()
            if shenwan:
                data = response.json()["data"]
                assert data["count"] == len(data["results"]) and data["next"] is None
            else:
                pd.read_excel(io.BytesIO(response.content), nrows=1)
            path.write_bytes(response.content)
    return path.read_bytes()


def save_counts(summary, roster, code, name):
    counts = roster.groupby(code).size()
    result = summary.assign(股票数=summary[code].map(counts).fillna(0).astype(int))
    assert len(roster) == roster["股票代码"].nunique() == 963
    assert result["股票数"].sum() == roster[code].notna().sum()
    result = result.sort_values(["股票数", code], ascending=[False, True])
    result.insert(0, "排名", result["股票数"].rank(method="min", ascending=False).astype(int))
    result.to_csv(HERE / f"{name}_counts.csv", index=False, encoding="utf-8-sig", lineterminator="\n")


def cni(roster, manifest):
    data = fetch(CACHE / "cni_202606.xlsx", CNI)
    manifest[CNI] = hashlib.sha256(data).hexdigest()
    membership = pd.read_excel(io.BytesIO(data), dtype=str)
    columns = ["一级行业编码", "一级行业名称"]
    sectors = membership[columns].drop_duplicates()
    assert len(sectors) == sectors["一级行业编码"].nunique() == 11
    assert roster["股票代码"].str.fullmatch(r"[03]\d{5}\.SZ").all()
    keys = roster[["股票代码", "清单名称"]].assign(证券代码=roster["股票代码"].str[:6])
    joined = keys.merge(
        membership[["证券代码", *columns]], on="证券代码", how="left", validate="one_to_one"
    )
    joined.to_csv(OUT / "963只国证一级_202606.csv", index=False, encoding="utf-8-sig")
    save_counts(sectors, joined, "一级行业编码", "cni_l1")


def shenwan(roster, manifest):
    with ZipFile(CACHE / "shenwan_industry.zip") as archive:
        catalog = pd.read_parquet(io.BytesIO(archive.read("shenwan_industry/2026-10/industry_catalog.parquet")))
    mapping = catalog.loc[catalog.level.eq(2), ["industry_index", "industry_code"]].drop_duplicates()
    mapping["二级行业代码"] = mapping.industry_code.str[1:] + "00"
    dictionary = pd.read_excel(CACHE / "dictionary.xls", dtype=str)
    levels = dictionary[dictionary["二级行业名称"].notna() & dictionary["三级行业名称"].isna()]
    levels = levels.rename(columns={"行业代码": "二级行业代码"}).merge(
        mapping, on="二级行业代码", validate="one_to_one"
    )
    assert len(levels) == levels.industry_index.nunique() == 134

    def constituents(row):
        url = f"{API}?swindexcode={row.industry_index}&page=1&page_size=10000"
        raw = fetch(CACHE / f"index_{row.industry_index}.json", url, shenwan=True)
        batch = json.loads(raw)["data"]
        assert batch["count"] == len(batch["results"]) and batch["next"] is None
        pairs = [(r["stockcode"], row.二级行业代码) for r in batch["results"]]
        return url, hashlib.sha256(raw).hexdigest(), pairs

    pairs = []
    with ThreadPoolExecutor(5) as pool:
        for url, digest, batch in pool.map(constituents, levels.itertuples()):
            manifest[url] = digest
            pairs.extend(batch)
    verified = pd.DataFrame(pairs, columns=["证券代码", "官网成分二级代码"])
    joined = roster.copy()
    joined["证券代码"] = joined["股票代码"].str[:6]
    joined["二级行业代码"] = joined["申万明细行业代码"].str[:4] + "00"
    cols = ["二级行业代码", "一级行业名称", "二级行业名称"]
    joined = joined.merge(levels[cols], how="left", on="二级行业代码", validate="many_to_one")
    assert (joined["申万一级行业"] == joined["一级行业名称"]).all()
    verified = verified[verified["证券代码"].isin(joined["证券代码"])]
    joined = joined.merge(verified, how="left", on="证券代码", validate="one_to_one")
    joined["官网成分一致"] = joined["二级行业代码"] == joined["官网成分二级代码"]
    joined[["股票代码", "清单名称", *cols, "官网成分二级代码", "官网成分一致"]].to_csv(
        OUT / "963只申万二级.csv", index=False, encoding="utf-8-sig"
    )
    save_counts(levels[cols], joined, "二级行业代码", "sw_l2")


if __name__ == "__main__":
    roster = pd.read_csv(OUT / "963只申万行业.csv", dtype=str)
    hashes = {}
    cni(roster, hashes)
    shenwan(roster, hashes)
    record = HERE / "industry_size_sources.json"
    if record.exists():
        assert hashes == json.loads(record.read_text(encoding="utf-8")), "Select the saved source vintage."
    else:
        record.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
