"""Co-dated absolute book losses, paired costs and joint full-calendar block bounds."""
import numpy as np
import pandas as pd

from china_band import COSTS, METHODS
from china_portfolios.china_band_run import save
from china_reentry_run import KEY
from conditional_tail_policy import top_mean
from delta_bands import DATA
from split_policy import HERE
from style_calendar_bounds import simultaneous

STYLES=["names","adv_band","cap_band"]
PAIRS=([(m,"daily") for m in (*METHODS,"mean_es")]
       +[("mean_es",m) for m in METHODS]+[("band05_es","band05")])


def main():
    def read(prefix):
        root = DATA if prefix.startswith("china_band_") else HERE
        return pd.concat([pd.read_csv(root/f"{prefix}_{y}.csv.gz") for y in (2024,2025)])
    coverage=pd.read_csv(HERE/"china_reentry_coverage.csv.gz")
    calendar=pd.read_csv(HERE/"china_reentry_calendar.csv")
    old=read("china_reentry_windows").query("method in ['daily','mean_es']")
    w=read("china_band_windows")
    assert not w.duplicated(KEY+["method"]).any() and len(w)==5*319
    w=pd.concat([w,old],ignore_index=True)
    summaries,all_pairs=[],[]
    decisions=read("china_band_decisions")
    assert len(decisions)==5*319*10 and not decisions.duplicated(KEY+["k","method"]).any()
    for method,base in PAIRS:
        a=w[w.method.eq(method)].set_index(KEY).sort_index()
        b=w[w.method.eq(base)].set_index(KEY).sort_index()
        assert len(a)==319 and a.index.equals(b.index) and (a.terminal==b.terminal).all()
        panel=a[["terminal"]].copy()
        panel["daily_loss_bp"]=b.alt_loss_bp
        panel["alt_loss_bp"]=a.alt_loss_bp
        panel["net_gain_bp"]=a.net_gain_bp-b.net_gain_bp
        for c in ["cost_saved_bp",*[x+"_saved_bp" for x in COSTS]]:
            panel[c]=a[c].fillna(0)-b[c].fillna(0)
        panel["gross_gain_bp"]=b.D_bp-a.D_bp
        panel["tickets_saved"]=b.alt_fills-a.alt_fills
        panel["candidate_tickets"]=a.alt_fills
        panel["reference_tickets"]=b.alt_fills
        panel["candidate_rejected"]=a.alt_rejected
        panel["reference_rejected"]=b.alt_rejected
        np.testing.assert_allclose(panel.net_gain_bp,panel.daily_loss_bp-panel.alt_loss_bp,rtol=0,atol=1e-8)
        np.testing.assert_allclose(panel.net_gain_bp,panel.cost_saved_bp+panel.gross_gain_bp,rtol=0,atol=1e-8)
        np.testing.assert_allclose(panel.cost_saved_bp,panel[[x+"_saved_bp" for x in COSTS]].sum(axis=1),rtol=0,atol=1e-8)
        panel=coverage.merge(panel.reset_index(),on=KEY,how="left",validate="one_to_one")
        assert np.array_equal(panel.status.eq("complete"),panel.alt_loss_bp.notna())
        panel["method"],panel["reference"]=method,base
        all_pairs.append(panel)
        for scope in ("pooled",2024,2025):
            sample=panel if scope=="pooled" else panel.loc[panel.year.eq(scope)]
            for style,g in sample.groupby(STYLES):
                h=g.loc[g.status.eq("complete")]
                es=top_mean(h[["daily_loss_bp","alt_loss_bp"]].to_numpy().T)
                fields=["net_gain_bp","cost_saved_bp","gross_gain_bp","tickets_saved","candidate_tickets","reference_tickets",
                        *[x+"_saved_bp" for x in COSTS]]
                summaries.append(dict(zip(STYLES,style))|dict(scope=scope,method=method,reference=base,scheduled=len(g),
                    windows=len(h),tail_mass=len(h)*.05,reference_es95_bp=es[0],candidate_es95_bp=es[1],
                    es_change_bp=es[1]-es[0],positive=int(h.net_gain_bp.gt(1e-8).sum()),
                    min_net_gain_bp=h.net_gain_bp.min(),worst_book_loss_bp=h.alt_loss_bp.max(),
                    candidate_rejected=int(h.candidate_rejected.sum()),reference_rejected=int(h.reference_rejected.sum()),
                    **h[fields].mean().to_dict()))
    q=pd.concat(all_pairs,ignore_index=True)
    save(q,"paired")
    summary=pd.DataFrame(summaries)
    summary.to_csv(DATA/"china_band_summary.csv",index=False)
    cols=STYLES+["method","reference"]
    bounds=[]
    assert len(calendar)==48 and calendar.shared_boundary.sum()==47 and calendar.overlapping_return_days.sum()==0
    for block in (3,6):
        b=simultaneous(q[q.status.eq("complete")],calendar,block,group_columns=cols,require_joint_coverage=True)
        assert len(b)==96 and b.bootstrap_retained.eq(10000).all()
        expected=summary[summary.scope.eq("pooled")].set_index(cols).loc[b.set_index(cols).index]
        np.testing.assert_allclose(b.es_change_bp,expected.es_change_bp)
        np.testing.assert_allclose(b.net_gain_bp,expected.net_gain_bp)
        bounds.append(b)
    pd.concat(bounds).to_csv(DATA/"china_band_bounds.csv",index=False)
    print(pd.concat(bounds).groupby("block")[["point_pass","joint_pass"]].sum().to_string())


if __name__=="__main__":
    main()
