"""Offline source evidence; executes the minute feature builder with a source-only callback."""
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from china_market_data.china_independent_source import ASSETS,FUNDS,NAMES,TICK
from china_market_data.china_independent_source_nov import DATES,DAYS,END,HERE,HISTORY,ROOT,START,bao,load,minutes,tdx_file
from china_market_data.china_independent_source_nov_fetch import checked
from china_preclose_pilot import intraday_window

KEY="2026-11-02"


def trade_clock(c,d):
    ds=d.strftime("%Y%m%d");p=ROOT/"ticks"/ds/(c+".parquet")
    assert checked(p,{"source":"TongdaXin get_history_transaction_data","date":ds,"code":c})
    raw=pd.read_parquet(p)
    before=raw.loc[raw.time.lt("14:30")&raw.vol.gt(0)].copy()
    active=before[before.time.eq("14:29")]
    if active.empty:
        raise ValueError(f"No traded 14:29 minute for {c} on {ds}")
    divisor=10 if c in FUNDS else 1
    direct=tdx_file(c,d).iloc[209]
    pre=round(active.iloc[-1].price/divisor,3)
    assert abs(direct.price/divisor-pre)<TICK[c]/2
    assert abs(direct.vol-active.vol.sum())<=1e-8
    return pre,raw


def signed_result():
    e,cov,p,s=load()
    stats=[]
    for c in ASSETS:
        book=bao(c)
        mint=minutes(c)[1].set_index("timestamp")
        tick=TICK[c]
        for d in DATES:
            true,transactions=trade_clock(c,d)
            lunch=d+pd.Timedelta(minutes=870);end=d+pd.Timedelta(minutes=900)
            assert abs(true-mint.at[lunch,"close"])<tick/2 and mint.at[lunch,"volume"]>0
            end_mid=mint.at[end,"close"]
            reported=s["raw_close"].at[d,c]
            half=book.loc[lunch]
            matched=abs(half.close-true)<tick/2
            traded_price=transactions.price/(10 if c in FUNDS else 1)
            present=traded_price.sub(half.close).abs().lt(tick/2)&transactions.vol.gt(0)
            before=(present&transactions.time.lt("14:30")).any()
            during=(present&transactions.time.eq("14:30")).any()
            assert matched or before or during
            stats.append(dict(other_earlier_price=(not matched and before),first_seen_in_next_minute=(not before and during),
                asset=c,day=d,asset_type="ETF" if c in FUNDS else "stock",decision=d!=DATES[0],
                before_1430_verified=True,half_hour_traded=half.volume>0,half_hour_same=abs(half.close-true)<tick/2,
                checked_end=abs(end_mid-reported)<tick/2,half_hour_end_same=abs(book.loc[end,"close"]-reported)<tick/2))
    source=pd.DataFrame(stats)
    assert source.checked_end.all()
    def capture(entry,cov,path,scenes,next_signal,execution,rate):
        assert len(scenes)==9 and next_signal.shape[1]==52
        return next_signal.shape[0]
    scenarios=intraday_window(e,cov,p,s,last_trade=True,evaluator=capture)
    rows=[]
    for (kind,role),d in source.groupby(["asset_type","decision"]):
        rows.append(dict(start=START,end=END,assets=kind,role="order" if role else "inception",asset_dates=len(d),
                         verified_trade_minute=d.before_1430_verified.sum(),positive_bao_half_hour=d.half_hour_traded.sum(),
                         identical_half_hour_mark=d.half_hour_same.sum(),another_before_cutoff=d.other_earlier_price.sum(),
                         first_seen_in_1430_labelled_minute=d.first_seen_in_next_minute.sum(),legal_close_verified=d.checked_end.sum(),
                         bao_half_hour_close_matches_legal=d.half_hour_end_same.sum(),historical_scenarios=scenarios))
    df=pd.DataFrame(rows)
    df.to_csv(HERE/"china_independent_source_nov_coverage.csv",index=False)
    history=[]
    for label,mask in [("pinned_1min_archive",HISTORY<=pd.Timestamp("2026-08-06")),
                       ("tdx_historical_minute",HISTORY>pd.Timestamp("2026-08-06"))]:
        days=HISTORY[mask]
        pre=s["history_preclose"].loc[days]
        half=pd.DataFrame({a:bao(a).close.reindex(days+pd.Timedelta(minutes=870)).to_numpy() for a in ASSETS},index=days)
        history.append(dict(source=label,start=str(days[0].date()),end=str(days[-1].date()),days=len(days),assets=len(ASSETS),
            valid_preclose=int(pre.gt(0).sum().sum()),positive_minute=int(s["history_preclose_tradable"].loc[days].sum().sum()),
            independently_matched_legal_close=int((s["history_close"].loc[days]-s["history_minute_close"].loc[days]).abs().lt(TICK/2).sum().sum()),
            same_bao_half_hour=int((half-pre).abs().lt(TICK/2).sum().sum()),
            blocked_buy=int((~s["history_buy"].loc[days]).sum().sum()),blocked_sell=int((~s["history_sell"].loc[days]).sum().sum())))
    pd.DataFrame(history).to_csv(HERE/"china_independent_source_nov_history.csv",index=False)
    # Hash the actual source panels, clock and private receipts without disclosing licensed prices.
    dig=sha256()
    roots=[ROOT/"tdx",ROOT/"ticks",ROOT/"baostock"]
    for d in roots:
        for f in sorted(d.rglob("*.json")):
            dig.update(str(f.relative_to(ROOT)).encode()+b"\x00"+json.loads(f.read_text())["sha256"].encode()+b"\n")
    for a in [s["valuation_close"],s["adv"],s["turnover"],s["history_returns"],s["reference"],s["industry"],s["history_preclose"],s["history_buy"],s["history_sell"]]:
        dig.update(pd.util.hash_pandas_object(a,index=True).to_numpy().tobytes())
    (ROOT/"offline_source_sha256.txt").write_text(dig.hexdigest()+"\n")
    return df


if __name__=="__main__":
    print(signed_result().to_string(index=False))
