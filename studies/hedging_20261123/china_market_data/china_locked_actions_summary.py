"""Pooled descriptive results for the 93 original plus 20 restored single-group windows."""
import numpy as np
import pandas as pd
from conditional_tail_policy import top_mean
from china_locked_actions_sources import YEARS
from split_policy import HERE

def summary():
    previous=pd.concat([pd.read_csv(HERE/f'china_locked_eras_{y}.csv.gz') for y in YEARS])
    previous=previous.query("adv_band=='high' and cap_band=='large' and names==50 and status=='complete'")
    extended=pd.read_csv(HERE/'china_locked_actions_windows.csv')
    assert len(previous)==93 and not previous.duplicated(['signal']).any()
    rows=[]
    for b in ('floor','ceil'):
        for v in ('floor','ceil'):
            new=extended[extended.baseline_round.eq('exact')|(extended.baseline_round.eq(b)&extended.candidate_round.eq(v))]
            full=pd.concat([previous,new]).sort_values('signal')
            assert len(new)==20 and len(full)==113 and full.signal.is_unique
            for tag,group in [('prior93',previous),('added20',new),('pooled113',full)]:
                for era,g in [('all',group)]+list(group.groupby('year')):
                    es=top_mean(g[['daily_loss_bp','alt_loss_bp']].to_numpy().T)
                    assert np.allclose(g.net_gain_bp,g.cost_saved_bp-g.D_bp,atol=1e-8)
                    rows.append(dict(sample=tag,year=era,baseline_round=b,candidate_round=v,windows=len(g),
                        cost_saved_bp=g.cost_saved_bp.mean(),holding_gain_bp=-g.D_bp.mean(),net_gain_bp=g.net_gain_bp.mean(),
                        daily_es95_bp=es[0],candidate_es95_bp=es[1],es_change_bp=es[1]-es[0],worst_relative_bp=g.net_gain_bp.min(),
                        worst_relative_window=g.loc[g.net_gain_bp.idxmin(),'signal'] if g.index.is_unique else g.sort_values('net_gain_bp').signal.iloc[0]))
    pd.DataFrame(rows).to_csv(HERE/'china_locked_actions_summary.csv',index=False)
if __name__=='__main__':summary()
