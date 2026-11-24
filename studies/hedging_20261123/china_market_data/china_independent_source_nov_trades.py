"""Verify printed trades strictly before 14:30 against the fixed native one-minute marks."""
from china_market_data.china_independent_source_nov_fetch import ASSETS,CACHE,DATES,FUNDS,HOST,ROOT,checked,sign,tdx_library
import numpy as np
import pandas as pd


def fetch_trades():
    lib=tdx_library()
    with lib(raise_exception=True).connect(HOST,7709,time_out=10) as api:
        for d in DATES:
            ds=d.strftime("%Y%m%d")
            for code in ASSETS:
                p=ROOT/"ticks"/ds/(code+".parquet")
                meta=dict(source="TongdaXin get_history_transaction_data",host=HOST,date=ds,code=code,request_limit=2000)
                if checked(p,meta):continue
                blocks=[]
                for offset in range(0,24001,2000):
                    data=api.get_history_transaction_data(int(code=="510500"),code,offset,2000,int(ds))
                    if not data:break
                    frame=pd.DataFrame(data)
                    assert frame.time.is_monotonic_increasing and frame.vol.ge(0).all()
                    blocks.insert(0,frame)
                    if frame.time.iloc[0]<"14:28" or len(frame)<2000:break
                day=pd.concat(blocks,ignore_index=True)
                assert day.time.is_monotonic_increasing and day.time.min()<"14:29" and day.time.max()>="15:00"
                # Store only the local clock neighborhood. The order within a printed
                # minute is preserved, so its final trade precedes 14:30:00.
                part=day[day.time.between("14:25","14:30")].copy()
                sign(p,part.to_parquet(index=False),meta|dict(retrieved_from=day.time.min(),retrieved_to=day.time.max()))
            print(ds,flush=True)


if __name__=="__main__":fetch_trades()
