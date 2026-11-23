"""Frozen, date-specific market membership from every Shenzhen A-share daily record."""
import pandas as pd

from provider_audit import OUT
from size_execution import market_panels
from us_option_pilot import cached


def inputs(year=None):
    if year is None:
        periods=[("2013-06-01","2013-12-31"),("2014-01-01","2014-12-31"),("2015-01-01","2015-12-31")]
    else:
        periods=[(f"{y}-01-01",f"{y}-12-31") for y in range(year-1,min(year+1,2025)+1)]
    parts=[]
    for first,last in periods:
        frame=cached(f"shenzhen_a_{first[:4]}","""SELECT stkcd,trddt,markettype,filling,dnshrtrd,dnvaltrd,
              adjprcwd,clsprc,limitdown,limitup,dretwd,dretnd,dsmvtll
            FROM csmar_trade.trdnew_dalyr WHERE trddt BETWEEN %s AND %s AND markettype IN (4,16)
            ORDER BY trddt,stkcd""",(first,last),OUT/"china_historical_universe")
        assert len(frame) and frame.trddt.between(first,last).all() and set(frame.markettype)=={4,16}
        frame["stkcd"]=frame.stkcd.astype(str).str.zfill(6)
        assert frame.stkcd.str.match(r"^(00|30)\d{4}$").all()
        if year is not None:
            frame=frame[frame.trddt.between(f"{year-1}-06-01",f"{year+1}-02-01")]
        parts.append(frame)
    data=pd.concat(parts,ignore_index=True)
    data["trddt"]=pd.to_datetime(data.trddt)
    caps=data.pivot(index="trddt",columns="stkcd",values="dsmvtll")
    panels=market_panels(cash_inputs=True,stock_rows=data)
    return dict(panels=panels,cap_history=caps,start_date="2014-01-01")
