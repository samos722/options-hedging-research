"""Paired aggregation and visual comparison on the same WRDS windows."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from split_policy import HERE


def draws(n):
    r = np.random.default_rng(26112318)
    return ((r.integers(n,size=(1999,(n+5)//6))[:,:,None]+np.arange(6))%n).reshape(1999,-1)[:,:n]


def main():
    d = pd.read_csv(HERE/"paired_theory_wrds_windows.csv")
    rows = []
    for (n,h),g in d.groupby(["names","H"]):
        p = g.pivot(index="start",columns="etf",values="D_bp").sort_index()
        assert p.notna().all().all()
        a,b = p[False].to_numpy(),p[True].to_numpy()
        j = draws(len(p))
        diff = np.sqrt((b[j]**2).mean(1))-np.sqrt((a[j]**2).mean(1))
        rows.append(dict(names=n,H=h,windows=len(a),rms_diff_bp=np.sqrt((b*b).mean())-np.sqrt((a*a).mean()),
            lo=np.percentile(diff,2.5),hi=np.percentile(diff,97.5)))
    pd.DataFrame(rows).to_csv(HERE/"paired_etf_effect.csv",index=False)
    layers = []
    for prefix,label in [("paired_policy","All or none"),("paired_fractional","Fractional")]:
        s = pd.read_csv(HERE/(prefix+"_results.csv"))
        s["model"] = label
        layers.append(s)
    s = pd.concat(layers)
    fig, panels = plt.subplots(1,2,figsize=(8.8,3.45),sharey=True,constrained_layout=True)
    for ax,(n,g) in zip(panels,s.groupby("names")):
        for label,color,offset in [("All or none","#216778",-.09),("Fractional","#b44f2b",.09)]:
            group = g[g.model.eq(label)].sort_values("budget_bp")
            x = np.arange(2)+offset
            y = group.realized_rms_bp.to_numpy()
            ax.errorbar(x,y,yerr=np.vstack((y-group.rms_lo,group.rms_hi-y)),fmt="o",
                color=color,capsize=3,label=label)
        ax.scatter(np.arange(2),[10,25],marker="_",s=600,color="#272727",label="Budget",zorder=1)
        ax.set(xticks=np.arange(2),xticklabels=["10 bp","25 bp"],xlim=(-.35,1.35),xlabel="Assumed ten-day risk budget",title=f"{n} stocks")
        ax.grid(axis="y",alpha=.2); ax.spines[["top","right"]].set_visible(False)
    panels[0].set_ylabel("Historical tracking RMS (bp)")
    panels[0].legend(frameon=False,fontsize=8)
    fig.suptitle("Choosing the cheapest feasible hedge with a forecast risk budget",fontsize=12)
    fig.savefig(HERE/"paired_policy_risk.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    main()
