"""拉取标的清单（data/标的清单.xlsx）里全部个股的后复权日线 + 行业/市值，逐只缓存。

python -m src.fetch_stocks          # 已缓存的跳过
python -m src.fetch_stocks --refresh
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

from .config import DATA_DIR

LIST_FILE = DATA_DIR / "标的清单.xlsx"
STOCK_DIR = DATA_DIR / "stocks"
INFO_FILE = DATA_DIR / "stock_info.csv"
START, END = "20160101", "20261030"


def load_list() -> pd.DataFrame:
    df = pd.read_excel(LIST_FILE, dtype=str)
    df.columns = ["ts_code", "name"]
    df["code"] = df.ts_code.str[:6]
    return df


def _retry(fn, tries=4):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))


def fetch_one(code: str, refresh=False):
    """后复权日线：先新浪（不限流），失败再东方财富。"""
    import akshare as ak
    path = STOCK_DIR / f"{code}.csv"
    if path.exists() and not refresh:
        return code
    try:
        h = _retry(lambda: ak.stock_zh_a_daily(symbol=f"sz{code}", start_date=START, end_date=END, adjust="hfq"))
        h = h[["date", "close", "amount", "turnover"]]
    except Exception:
        h = _retry(lambda: ak.stock_zh_a_hist(symbol=code, period="daily", start_date=START,
                                              end_date=END, adjust="hfq"))
        h = h.rename(columns={"日期": "date", "收盘": "close", "成交额": "amount", "换手率": "turnover"})
        h = h[["date", "close", "amount", "turnover"]]
    h.to_csv(path, index=False)
    return code


OHLC_DIR = DATA_DIR / "stocks_ohlc"


def fetch_ohlc_one(code: str):
    """后复权开高低收（新浪），另存一份，不改动已有的收盘价数据。用于：涨跌停日封板强度、次日开盘执行。"""
    import akshare as ak
    path = OHLC_DIR / f"{code}.csv"
    if path.exists():
        return code
    h = _retry(lambda: ak.stock_zh_a_daily(symbol=f"sz{code}", start_date=START, end_date=END, adjust="hfq"))
    h[["date", "open", "high", "low", "close"]].to_csv(path, index=False)
    return code


def fetch_ohlc(workers=4):
    OHLC_DIR.mkdir(parents=True, exist_ok=True)
    todo = [c for c in load_list().code if not (OHLC_DIR / f"{c}.csv").exists()]
    fails = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_ohlc_one, c): c for c in todo}
        for n, f in enumerate(as_completed(futs)):
            try:
                f.result()
            except Exception as e:
                fails.append((futs[f], repr(e)[:80]))
            if n % 100 == 0:
                print("ohlc", n, len(todo), flush=True)
    print("ohlc done, failed", len(fails), flush=True)
    return fails


def fetch_industry() -> pd.DataFrame:
    """新浪行业分类（84 个板块，名称即证监会行业大类，按板块取成分）：行业 + 当前总市值。
    新浪部分板块成分不全（如"专用设备制造业"只有 6 只），963 只里有 105 只不在任何板块 → 用 fill_industry 从巨潮补。"""
    import akshare as ak
    sec = ak.stock_sector_spot(indicator="行业")
    rows = []
    for lab, nm in zip(sec.label, sec["板块"]):
        d = _retry(lambda: ak.stock_sector_detail(sector=lab))
        for c, mc, fmc in zip(d.code, d.mktcap, d.nmc):
            rows.append(dict(code=str(c).zfill(6), industry=nm, mktcap=float(mc) * 1e4, float_mktcap=float(fmc) * 1e4))
    return pd.DataFrame(rows).drop_duplicates("code")


def fill_industry():
    """只补 stock_info 里行业为空的股票，已有的不动。
    行业：巨潮"中国上市公司协会上市公司行业分类标准"（证监会行业分类的承接标准，大类名称与新浪板块一致）的最新一条。
    市值：巨潮最新总股本 / A 股流通股本（万股）× 新浪当日最新价，与新浪板块成分里的 mktcap / nmc 口径一致。"""
    import akshare as ak
    info = pd.read_csv(INFO_FILE, dtype={"code": str})
    if "industry_src" not in info:
        info["industry_src"] = info.industry.notna().map({True: "sina", False: None})
    todo = info.index[info.industry.isna()]
    spot = _retry(lambda: ak.stock_zh_a_spot())
    px = dict(zip(spot["代码"].str[-6:], pd.to_numeric(spot["最新价"], errors="coerce")))
    for i in todo:
        c = info.at[i, "code"]
        try:
            ind = _retry(lambda: ak.stock_industry_change_cninfo(symbol=c, start_date="20000101", end_date=END))
            ind = ind[ind["分类标准编码"] == "008001"].sort_values("变更日期")
            sh = _retry(lambda: ak.stock_share_change_cninfo(symbol=c, start_date="20200101", end_date=END))
            sh = sh.sort_values("变动日期").iloc[-1]
        except Exception as e:
            print("fail", c, repr(e)[:60])
            continue
        if len(ind):
            info.at[i, "industry"] = ind["行业大类"].iloc[-1]
            info.at[i, "industry_src"] = "cninfo"
        p = px.get(c)
        if p and p > 0:
            info.at[i, "mktcap"] = float(sh["总股本"]) * 1e4 * p
            info.at[i, "float_mktcap"] = float(sh["人民币普通股"]) * 1e4 * p
    info.to_csv(INFO_FILE, index=False, encoding="utf-8-sig")
    print("补到行业:", int((info.industry_src == "cninfo").sum()), "；仍缺:", int(info.industry.isna().sum()))
    return info


def main(refresh=False, workers=4):
    STOCK_DIR.mkdir(parents=True, exist_ok=True)
    lst = load_list()
    todo = [c for c in lst.code if refresh or not (STOCK_DIR / f"{c}.csv").exists()]
    print(f"{len(lst)} 只，待拉取行情 {len(todo)}", flush=True)
    fails = []
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fetch_one, c, True): c for c in todo}
        for n, f in enumerate(as_completed(futs)):
            try:
                f.result()
            except Exception as e:
                fails.append((futs[f], repr(e)[:80]))
            if n % 100 == 0:
                print(f"  {n}/{len(todo)} 失败 {len(fails)}", flush=True)
    ind = fetch_industry()
    info = lst[["code", "ts_code", "name"]].merge(ind, on="code", how="left")
    info.to_csv(INFO_FILE, index=False, encoding="utf-8-sig")
    print("行情失败:", len(fails), fails[:10], "；无行业:", int(info.industry.isna().sum()))


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)


EARN_FILE = DATA_DIR / "earnings_dates.csv"


def fetch_earnings():
    """巨潮：深市定期报告预约/实际披露日（预约日事先公告 → 可事先识别的事件窗口）。"""
    import akshare as ak
    rows = []
    for y in range(2017, 2027):
        for per in ("一季", "半年报", "三季", "年报"):
            name = f"{y}{per}"
            try:
                d = _retry(lambda: ak.stock_report_disclosure(market="深市", period=name))
            except Exception as e:
                print("skip", name, repr(e)[:60])
                continue
            d = d.rename(columns={"股票代码": "code", "首次预约": "scheduled", "实际披露": "actual"})
            d["period"] = name
            rows.append(d[["code", "period", "scheduled", "actual"]])
    df = pd.concat(rows)
    df["code"] = df.code.astype(str).str.zfill(6)
    df.to_csv(EARN_FILE, index=False)
    print("earnings rows", len(df))
