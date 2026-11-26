"""Plot all four series without smoothing or suppressing failed parameter settings."""

from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd

HERE = Path(__file__).resolve().parent


def main():
    for family in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "Arial Unicode MS"):
        if family in font_manager.get_font_names():
            mpl.rcParams["font.family"] = family
            break
    mpl.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                        "font.size":10,"axes.unicode_minus":False})
    frame = pd.read_csv(HERE / "grid_summary.csv")
    fig, axes = plt.subplots(2, 1, figsize=(8.7, 5.9), sharex=True, constrained_layout=True)
    lines = []
    for ax,key,title in zip(axes,("net","paired_es"),("平均每本比每日多赚多少（bp）","同本跑输最深的 5%，平均落后多少（bp）")):
        ax.set_title(title,loc="left",fontsize=12,color="#12354a",weight="bold",pad=6)
        for w,e,label,color,style,marker in [(0,0,"仅按周期","#96621a",":","s"),(0,1,"仅加 ETF","#a74739","--","^"),
                                               (1,0,"仅查 WW","#326899","-.","D"),(1,1,"WW 和 ETF 同开","#197264","-","o")]:
            subset = frame[(frame.ww==w) & (frame.etf==e)]
            line, = ax.plot(subset.period,subset[key],color=color,ls=style,marker=marker,
                            lw=1.65,ms=2.5,label=label)
            if key=="net":
                lines.append(line)
        ax.grid(axis="y",color="#dde4e6",lw=.7)
        ax.set_axisbelow(True)
        ax.set_xlim(.6,30.4)
        ax.tick_params(color="#a3aeb6",labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#a3aeb6")
    axes[-1].set_xticks([1,3,5,7,10,12,15,18,20,23,25,28,30])
    axes[-1].set_xlabel("每只股票的错峰周期（有效报价日）")
    axes[0].legend(handles=lines,ncol=4,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.35),
                   handlelength=2.6,columnspacing=1.3,fontsize=9)
    fig.savefig(HERE / "cadence.png",dpi=180,facecolor="white",bbox_inches="tight",pad_inches=.06)
    plt.close(fig)


if __name__=="__main__":
    main()
