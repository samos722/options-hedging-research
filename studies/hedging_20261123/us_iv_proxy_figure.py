"""Plot book-level IV changes and the effect of observable option valuation conventions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from delta_bands import DATA


def plot():
    responses = pd.read_csv(DATA / "us_iv_proxy_responses.csv").query(
        "target=='contract' and eligible"
    )
    fitted = (
        pd.read_csv(DATA / "us_iv_proxy_elasticity.csv")
        .query("target=='contract' and proxy=='spx' and period=='train'")
        .iloc[0]
    )
    bounds = pd.read_csv(DATA / "us_iv_quote_convention_bounds.csv")
    ranges = bounds.groupby("method").agg(
        point=("es_change_bp", "first"), upper=("es_joint_hi", "max")
    )
    teal = "#086e71"
    warm = "#ad4f1b"
    ink = "#20343c"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.3, 4.4), layout="constrained")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=ink)
    for train, color, name in (
        (True, "#85909a", "2013 fit (20)"),
        (False, teal, "2014–15 test (41)"),
    ):
        part = responses[(responses.year == 2013) == train]
        left.scatter(
            part.spx * 100,
            part.stock_change * 100,
            s=24,
            c=color,
            alpha=0.85,
            label=name,
            zorder=3,
        )
    lim = np.array(
        [
            np.floor(100 * responses.spx.min() / 5) * 5,
            np.ceil(100 * responses.spx.max() / 5) * 5,
        ]
    )
    left.plot(
        lim,
        lim * fitted.slope,
        c=warm,
        lw=1.7,
        label=f"2013 slope = {fitted.slope:.2f}",
    )
    left.axhline(0, color="#bec8cb", lw=0.7)
    left.axvline(0, color="#bec8cb", lw=0.7)
    left.set(
        title="Stock IV moves with market IV",
        xlabel="SPX 30-day IV change (100 × log ratio)",
        ylabel="50-stock book IV change (100 × log ratio)",
    )
    left.xaxis.set_major_locator(MaxNLocator(6))
    left.legend(loc="upper left", frameon=False, fontsize=8.5)
    labels = [
        "Mid at both dates",
        "Mid to bid",
        "Mid to ask",
        "Bid at both dates",
        "Ask at both dates",
    ]
    keys = ["mid", "terminal_bid", "terminal_ask", "both_bid", "both_ask"]
    for i, k in enumerate(keys):
        row = ranges.loc[k]
        right.hlines(i, row.point, row.upper, color="#8f9c9e", lw=1.3)
        right.plot(row.point, i, "o", color=teal, ms=6)
        right.plot(row.upper, i, marker="|", ms=11, mew=2, color=warm)
    right.axvline(0, ls="--", lw=1, color=ink)
    right.set(
        yticks=range(5),
        yticklabels=labels,
        xlim=(-0.73, 0.12),
        ylim=(4.8, -0.6),
        title="Tail risk depends on the option mark",
        xlabel="Band minus daily ES95 (bp per ten sessions)",
    )
    right.legend(
        handles=[
            Line2D([], [], color=teal, marker="o", ls="", label="69-book estimate"),
            Line2D(
                [],
                [],
                color=warm,
                marker="|",
                ls="",
                ms=10,
                mew=2,
                label="Joint one-sided 95% upper bound",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(0, -0.02),
        fontsize=8.5,
        frameon=False,
    )
    fig.savefig(DATA / "us_iv_proxy_valuation.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
