"""Two dated 159915 ETF option risk sheets and a small fixed sample of price observations."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from urllib.parse import parse_qsl, urlsplit
import warnings

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq
from scipy.special import ndtr

from china_market_data.china_early_clock_probe import sign
from china_market_data.china_independent_source import fund_rows
from provider_audit import OUT
from split_policy import HERE

ROOT = OUT / "china_szse_option_source"
DATES = ("2026-07-08", "2026-07-22")
RISK = "https://www.szse.cn/api/report/ShowReport"
CHART = "https://www.szse.cn/api/market/ssjjhq/getHistoryData"
SINA = "https://stock.finance.sina.com.cn/futures/api/jsonp_v2.php//StockOptionDaylineService.getSymbolInfo"
REFERER = "https://www.szse.cn/option/quotation/delay/marketprice/index.html"
EXPIRY = {"2608": pd.Timestamp("2026-08-26"), "2612": pd.Timestamp("2026-12-23")}
FIELDS = ["Delta", "Theta", "Gamma", "Vega", "Rho"]


def payload(name, url, params, referer=REFERER):
    path = ROOT / name
    dest = requests.Request("GET", url, params=params).prepare().url
    if path.is_file():
        meta = json.loads(path.with_suffix(".json").read_text())
        a, b = urlsplit(dest), urlsplit(meta["url"])
        assert (a.scheme, a.netloc, a.path, sorted(parse_qsl(a.query))) == (
            b.scheme,
            b.netloc,
            b.path,
            sorted(parse_qsl(b.query)),
        )
        data = path.read_bytes()
        assert sha256(data).hexdigest() == meta["sha256"], path
        return data
    r = requests.get(dest, headers={"Referer": referer}, timeout=(8, 25))
    r.raise_for_status()
    sign(path, r.content, dict(url=r.url))
    return r.content


def risk_sheet(day):
    params = dict(CATALOGID="option_hyfxzb", txtSearchDate=day)
    page = json.loads(
        payload(
            f"option_hyfxzb_{day}_probe.raw", RISK + "/data", params | dict(PAGENO=1)
        )
    )[0]
    meta = page["metadata"]
    assert meta["subname"] == day and meta["name"] == "合约风险指标"
    data = payload(
        f"risk_{day}.xlsx", RISK, params | dict(SHOWTYPE="xlsx", TABKEY="tab1")
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Workbook contains no default style")
        full = pd.read_excel(BytesIO(data), dtype={"合约编码": str})
    assert len(full) == meta["recordcount"] and list(full["序号"]) == list(
        range(1, len(full) + 1)
    )
    assert full["合约编码"].is_unique and full["合约代码"].is_unique
    assert page["data"] and list(full["合约编码"].head(len(page["data"]))) == [
        r["hybm"] for r in page["data"]
    ]
    assert list(full["合约代码"].head(len(page["data"]))) == [
        r["hydm"] for r in page["data"]
    ]
    for col in FIELDS:
        np.testing.assert_allclose(
            full[col].iloc[: len(page["data"])],
            [float(r[col.lower()]) for r in page["data"]],
            rtol=0,
            atol=1e-10,
        )
    row = full[full["合约代码"].str.startswith("159915")].copy()
    parsed = row["合约代码"].str.extract(
        r"^159915(?P<cp>[CP])(?P<month>[0-9]{4})(?P<mark>[A-Z])(?P<strike>[0-9]{6})$"
    )
    assert parsed.notna().all().all() and np.isfinite(row[FIELDS]).all().all()
    row = row.join(parsed)
    row.strike = row.strike.astype(int) / 1000
    assert (
        row.loc[row.cp.eq("C"), "Delta"].between(0, 1).all()
        and row.loc[row.cp.eq("P"), "Delta"].between(-1, 0).all()
    )
    return row.set_index("合约编码"), len(full)


def drhy_controls():
    # This catalogue can roll after the research date. Save the observed default snapshot
    # as a negative control; a fresh query must still demonstrate its literal report date.
    q = dict(CATALOGID="option_drhy", txtQueryDate=DATES[0])
    page = json.loads(payload("option_drhy_probe.raw", RISK + "/data", q))[0]
    m = page["metadata"]
    conditions = {r["name"]: r["label"] for r in m["conditions"]}
    assert conditions["selectDate"] == "合约到期月：" and m["subname"] != DATES[0]
    assert "qjsjg" in page["data"][0]
    for d in DATES:
        x = json.loads(
            payload(
                f"option_drhy_{d}_probe.raw",
                RISK + "/data",
                dict(CATALOGID="option_drhy", selectDate=d, PAGENO=1),
            )
        )[0]
        assert not x["data"]
    return m["subname"], pd.DataFrame(page["data"]).set_index("hybm")


@lru_cache(None)
def sina(code):
    raw = payload(
        code + ".raw",
        SINA,
        dict(symbol="CON_OP_" + code),
        "https://stock.finance.sina.com.cn/option/quotes.html",
    ).decode()
    rows = json.loads(raw[raw.index("([") + 1 : raw.rindex("])") + 1])
    f = pd.DataFrame(rows).set_index("d").astype(float)
    assert f.index.is_unique and f.index.is_monotonic_increasing
    assert (f.l <= f[["o", "c"]].min(axis=1)).all() and (
        f.h >= f[["o", "c"]].max(axis=1)
    ).all()
    return f


@lru_cache(None)
def official(code):
    raw = payload(
        f"chart_{code}_True.raw",
        CHART,
        dict(code=code, marketId=70, cycleType=32, moduleType="realoption"),
    )
    m = json.loads(raw)
    if m["code"] == "-1":
        assert m["message"] == "历史K线数据获取失败" and not m["data"]["picupdata"]
        return None, None
    data = m["data"]
    assert m["code"] == "0" and data["code"] == code
    f = (
        pd.DataFrame(
            data["picupdata"],
            columns="day open close low high change percent volume amount".split(),
        )
        .set_index("day")
        .astype(float)
    )
    vol = pd.DataFrame(
        data["picdowndata"], columns=["day", "volume", "direction"]
    ).set_index("day")
    assert (
        f.index.is_unique
        and f.index.is_monotonic_increasing
        and vol.index.equals(f.index)
    )
    np.testing.assert_array_equal(f.volume, vol.volume)
    return data["name"], f


def implied(spot, k, t, call, price, rate):
    disc = np.exp(-rate * t)
    sign_cp = 1 if call else -1

    def value(vol):
        sd = vol * np.sqrt(t)
        d1 = (np.log(spot / k) + rate * t) / sd + 0.5 * sd
        return sign_cp * (
            spot * ndtr(sign_cp * d1) - k * disc * ndtr(sign_cp * (d1 - sd))
        )

    assert price > max(0, sign_cp * (spot - k * disc))
    vol = brentq(lambda x: value(x) - price, 1e-7, 8, xtol=1e-13)
    assert abs(value(vol) - price) < 1e-9
    sd = vol * np.sqrt(t)
    d1 = (np.log(spot / k) + rate * t) / sd + 0.5 * sd
    return vol, ndtr(d1) - (not call)


def audit():
    days = {d: risk_sheet(d) for d in DATES}
    actual, listing = drhy_controls()
    funds = fund_rows("159915").set_index("date")
    start = days[DATES[0]][0]
    selected = []
    for month, expiry in EXPIRY.items():
        avail = start[start.month.eq(month) & start.mark.eq("M")]
        strike = min(
            set(avail.strike),
            key=lambda k: (abs(k - funds.at[pd.Timestamp(DATES[0]), "close"]), k),
        )
        pair = avail[avail.strike.eq(strike)]
        assert len(pair) == 2 and set(pair.cp) == {"C", "P"}
        selected.extend(pair.index)
    rows = []
    catalogue = []
    for day, (full, total) in days.items():
        ref = pd.Timestamp(day)
        spot = funds.at[ref, "close"]
        catalogue.append(
            dict(
                day=day,
                all_greeks=total,
                underlying_rows=len(full),
                calls=int(full.cp.eq("C").sum()),
                puts=int(full.cp.eq("P").sum()),
                standard=int(full.mark.eq("M").sum()),
                expiry_counts="|".join(
                    f"{m}={v}"
                    for m, v in full.month.value_counts().sort_index().items()
                ),
                current_list_control_report_date=actual,
            )
        )
        for code in selected:
            row = full.loc[code]
            m = row.month
            assert (
                row["合约代码"] == start.at[code, "合约代码"]
                and row["合约简称"] == start.at[code, "合约简称"]
            )
            name, exchange = official(code)
            sn = sina(code)
            if exchange is not None:
                assert name == row["合约简称"] and name == listing.at[code, "hyjc"]
                fixture = listing.loc[code]
                assert fixture["hydm"] == row["合约代码"] and fixture["dqrq"] == str(
                    EXPIRY[m].date()
                )
                assert (
                    int(fixture["hydw"]) == 10000
                    and fixture["tzbz"] == "否"
                    and float(fixture["xqjg"]) == row.strike
                )
                bar = exchange.loc[day]
                price = bar.close
                np.testing.assert_allclose(
                    bar[["open", "close", "low", "high"]],
                    sn.loc[day, ["o", "c", "l", "h"]],
                    rtol=0,
                    atol=1e-12,
                )
                assert (
                    bar.volume > 0
                    and bar.amount > 0
                    and bar.low <= bar.amount / (10000 * bar.volume) <= bar.high
                )
            else:
                assert m == "2608" and sn.index[-1] == str(EXPIRY[m].date())
                price = sn.at[day, "c"]
            t = (EXPIRY[m] - ref).days / 365
            v0, delta0 = implied(spot, row.strike, t, row.cp == "C", price, 0.0)
            v2, _ = implied(spot, row.strike, t, row.cp == "C", price, 0.02)
            rows.append(
                dict(
                    day=day,
                    month=m,
                    code=code,
                    cp=row.cp,
                    strike=row.strike,
                    days_to_expiry=(EXPIRY[m] - ref).days,
                    official_bar=exchange is not None,
                    iv0=v0,
                    iv2=v2,
                    model_minus_official_delta=delta0 - row.Delta,
                )
            )
    q = pd.DataFrame(rows)
    q["iv_rate_move_volpts"] = (q.iv0 - q.iv2).abs() * 100
    q["delta_abs"] = q.model_minus_official_delta.abs()
    out = q.groupby(["day", "month"], as_index=False).agg(
        contracts=("code", "size"),
        official_price_and_vendor_match=("official_bar", "sum"),
        days_to_expiry=("days_to_expiry", "first"),
        min_iv_pct=("iv0", lambda x: 100 * x.min()),
        max_iv_pct=("iv0", lambda x: 100 * x.max()),
        max_rate_sensitivity_volpts=("iv_rate_move_volpts", "max"),
        mean_absolute_delta_difference=("delta_abs", "mean"),
    )
    return pd.DataFrame(catalogue), out


if __name__ == "__main__":
    cat, iv = audit()
    cat.to_csv(HERE / "china_szse_option_source_coverage.csv", index=False)
    iv.to_csv(
        HERE / "china_szse_option_source_iv.csv", index=False, float_format="%.9g"
    )
    print(cat.to_string(index=False))
    print(iv.to_string(index=False))
