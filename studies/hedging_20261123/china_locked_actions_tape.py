"""Audit frozen 21 books for the two pinned minute snapshots. No replacement names."""
import json
import pandas as pd
from china_historical import inputs
from china_locked_actions_sources import ROOT,target
from china_preclose_data import VERSIONS
from size_execution import prepared_books,matched_groups,FUNDS
from split_policy import HERE
from provider_audit import OUT

def paths(year,dates):
    data=inputs(year)
    def target_group(a,c,d):
        return (g for g in matched_groups(a,c,d) if g[:3]==('high','large',50))
    for e,c,p in prepared_books(cash_inputs=True,group_builder=target_group,fixed_signals=sorted(dates),**data):
        assert p is not None
        yield e,c,p,data

def minute_status():
    import china_preclose_data as minute
    from china_split_preclose import cache_links
    from unittest.mock import patch
    from concurrent.futures import ThreadPoolExecutor
    import requests
    out=[]
    booklist={}
    for y,t in target().groupby('year'):
        for e,c,p,data in paths(int(y),t.signal):
            booklist[e['signal']]=p.members
    (ROOT/'books.json').write_text(json.dumps(booklist))
    ass=sorted(set(s for v in booklist.values() for s in v)|set(FUNDS))
    cache=ROOT/'minutes'
    for source in [OUT/'china_preclose',OUT/'china_split_preclose_minute']:
        cache_links(ass,source,cache)
    def lookup(s):
        try:return s,minute.fetch_symbol(s)[1]
        except requests.HTTPError as err:
            if err.response.status_code!=404:raise
            return s,None
    with patch.object(minute,'CACHE',cache),ThreadPoolExecutor(3) as ex:
        actual=dict(ex.map(lookup,ass))
    for sig,names in booklist.items():
        out.append(dict(signal=sig,minutes_missing='|'.join(s for s in names+FUNDS if actual[s] is None),names=len(names)))
    pd.DataFrame(out).to_csv(HERE/'china_locked_actions_minutes.csv',index=False)
    return out
if __name__=='__main__':minute_status()
