"""Plot published US and Shenzhen fees, net P&L and absolute ES on separate bp scales."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
us = (
    pd.read_csv(HERE / "us_reentry_summary.csv")
    .query("names==100 and year in [2020,2025] and method in ['expanded_es','expanded_es_no_shock']")
    .sort_values(["year", "method"])
)
cn = (
    pd.read_csv(HERE / "china_reentry_summary.csv")
    .query("scope=='pooled' and method=='mean_es'")
    .sort_values(["names", "adv_band", "cap_band"])
)
labels = [
    f"{r.year}   {'With' if r.method == 'expanded_es' else 'Without'} interim shock   ({r.windows})"
    for r in us.itertuples()
]
labels += [f"{r.names} stocks   {r.adv_band} ADV, {r.cap_band} cap   ({r.windows})" for r in cn.itertuples()]
values = np.vstack(
    (
        us[["cost_saved_bp", "net_gain_bp", "es_change_bp"]].to_numpy(),
        cn[["cost_bp", "net_bp", "es_change_bp"]].to_numpy(),
    )
)
y = np.r_[np.arange(len(us)), np.arange(len(cn)) + len(us) + 1.8]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(1, 3, figsize=(10.7, 6.9), sharey=True)
fig.subplots_adjust(left=0.32, right=0.975, top=0.84, bottom=0.14, wspace=0.27)
for k, (axis, title) in enumerate(zip(ax, ["Costs saved (bp)", "Net P&L gain (bp)", "ES95 change (bp)"])):
    axis.axvline(0, color="#45576a", lw=0.9)
    for yi, value in zip(y, values[:, k]):
        color = "#167466" if (value >= 0 if k != 2 else value <= 0) else "#a4402c"
        axis.plot([0, value], [yi, yi], color=color, lw=1.4)
        axis.plot(value, yi, "o", color=color, ms=4)
    axis.set_title(title, loc="left", fontweight="bold", pad=8)
    axis.tick_params(axis="y", length=0, pad=12)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.grid(axis="x", alpha=0.12)
    axis.spines[["left", "top", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#adb5bd")
    axis.axhline(4.0, color="#c9cfd4", lw=0.65)
    axis.margins(x=0.13)
ax[0].set_yticks(y, labels)
ax[0].set_ylim(y.max() + 0.6, -0.65)
fig.text(0.035, 0.949, "Can a one-session hedge deferral pay for itself?", fontsize=18, fontweight="bold")
fig.text(
    0.035,
    0.907,
    "Paired ten-session books against each market’s executable daily delta hedge. Parentheses show valued windows.",
    fontsize=9.4,
)
ax[0].text(
    -0.04,
    -0.83,
    "US  /  100 stocks",
    transform=ax[0].get_yaxis_transform(),
    ha="right",
    fontweight="bold",
    color="#213549",
)
ax[0].text(
    -0.04,
    4.75,
    "Shenzhen  /  2024–25",
    transform=ax[0].get_yaxis_transform(),
    ha="right",
    fontweight="bold",
    color="#213549",
)
fig.text(
    0.035,
    0.061,
    "Each column has its own horizontal scale. Green indicates improvement. Higher costs saved and P&L, and lower ES, are favorable.",
    fontsize=9,
)
fig.text(
    0.035,
    0.032,
    "US listed calls use the expanded menu and two-session ES. Shenzhen uses model calls and the local mean / ES rule.",
    fontsize=9,
    color="#495969",
)
fig.savefig(HERE / "reentry_outcomes.png", dpi=170, facecolor="white")
plt.close(fig)
