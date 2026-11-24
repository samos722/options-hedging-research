"""Read only immutable minute versions; any new local extracts stay in this audit."""
import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import pandas as pd

import china_preclose_data as tape
from china_market_data.china_forward_source import CACHE
from china_split_preclose import cache_links
from provider_audit import OUT
from size_execution import FUNDS


def marks(assets,recent=False):
    local=CACHE/'minutes'
    for existing in (OUT/'china_preclose',OUT/'china_split_preclose_minute'):
        cache_links(assets,existing,local)
    with patch.object(tape,'CACHE',local),ThreadPoolExecutor(3) as ex:
        pairs=list(ex.map(tape.fetch_symbol,assets,[recent]*len(assets)))
    return {s:d.set_index('timestamp') for s,d in pairs}


def frozen(adv='low',cap='small',n=100):
    return json.loads((CACHE/'books.json').read_text())[f'{adv}_{cap}_{n}']


if __name__=='__main__':
    assets=frozen()+FUNDS
    quotes=marks(assets)
    print('verified fixed assets',len(quotes),flush=True)
    targets=[s for s in assets if (quotes[s].loc['2026-01-06':'2026-01-19'].loc[lambda z:z.index.hour==14].volume<=0).any()]
    recent=marks(targets,True)
    print('last traded fallbacks available',list(recent),flush=True)
