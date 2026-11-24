"""Plot individual held-out ten-session US book outcomes with coverage and fallback visible."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from us_joint_run import HERE


def main():
    data = pd.read_csv(HERE/"us_joint_reconciled_windows.csv", parse_dates=["start"])
    data = data[(~data.development) & data.method.eq("joint")]
    clocks = [("prior", -.12, "#386aa2", "Previous-close decision"),
              ("preclose", .12, "#a13f26", "15:45 decision")]
    months = [1,2,3,4,5,7,8,9,10,11,12]
    xloc = {m:i for i,m in enumerate(months)}
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 5.1), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("US listed calls  |  Ten-session net P&L versus daily hedging",
                 x=.07, ha="left", weight="bold", fontsize=15)
    for ax, n in zip(axes, (50,100)):
        ax.axhline(0, color="#53565b", lw=.8)
        for clock, offset, color, label in clocks:
            series = data[(data.names==n) & (data.clock==clock) & ~data.fallback]
            x = [xloc[m] + offset for m in series.start.dt.month]
            ax.scatter(x, series.net_gain_bp, s=43, color=color, zorder=3)
        subset = data[data.names.eq(n)]
        for y in months:
            g = subset[subset.start.dt.month.eq(y)]
            if g.empty:
                ax.axvspan(xloc[y]-.34, xloc[y]+.34, color="#e4e5e7", zorder=0)
            elif g.fallback.all():
                ax.scatter(xloc[y], 0, marker="D", facecolors="white", edgecolors="#424955", s=35, zorder=3)
        ax.set_title(f"{n} issuers", loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel("Net gain (bp)")
        ax.grid(axis="y", alpha=.19)
        ax.spines[["top","right"]].set_visible(False)
    axes[-1].set_xticks(np.arange(len(months)), [pd.Timestamp(2024,m,1).strftime("%b") for m in months])
    axes[-1].set_xlabel("2024 opening month   ·   June development window excluded")
    handles = [Line2D([],[],ls="none",marker="o",color=c,label=l) for _,_,c,l in clocks]
    handles += [Line2D([],[],ls="none",marker="D",mfc="white",mec="#424955",label="Daily fallback"),
                Line2D([],[],ls="none",marker="s",color="#d8dade",label="Unpriced fixed book")]
    fig.legend(handles=handles,ncol=4,frameon=False,fontsize=8,loc="outside lower center")
    fig.savefig(HERE/"us_joint_windows.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
