"""Plot the trading-clock implication and the paired late-period accounts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from us_risk.us_discrete_width import read
from delta_bands import DATA


def main():
    curve = read("stationary_checks")
    s = read("summary").query("period=='later'").set_index(["method", "names"])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(11.3, 4.6), gridspec_kw={"width_ratios": [1, 1.35]}
    )
    ab = np.geomspace(0.12, 5, 200)
    a.plot(ab, 1 / ab**2, color="#9c5427", ls="--", label="Continuous monitoring")
    g = curve.query("0.12 <= a <= 5")
    a.plot(
        g.a,
        g.probability,
        color="#175866",
        marker="o",
        ms=3.5,
        label="One decision per day",
    )
    a.axhline(1, color="#777", lw=0.6)
    a.set(
        xscale="log",
        yscale="log",
        xlabel="Half-width / daily target-share volatility",
        ylabel="Expected resets per trading day",
        title="The trading clock changes turnover",
    )
    a.set_xticks([0.2, 0.5, 1, 2, 5], [0.2, 0.5, 1, 2, 5])
    a.legend(frameon=False, loc="upper right", fontsize=9)
    b.axhline(0, color="#333", lw=0.8)
    b.axvline(0, color="#aaa", lw=0.6)
    names = [
        ("band02", "Fixed 0.02", "#185464"),
        ("renew_four", "Continuous, 4×", "#675b9a"),
        ("grid_quarter", "Daily model, ¼×", "#9b502b"),
        ("grid_one", "Daily model, 1×", "#72802f"),
        ("grid_four", "Daily model, 4×", "#666666"),
    ]
    for method, label, color in names:
        g = s.loc[method]
        b.plot(g.net_gain_bp, g.es_mid_bp, color=color, lw=0.9, alpha=0.6)
        for n, m in ((50, "o"), (100, "^")):
            b.scatter(
                g.at[n, "net_gain_bp"],
                g.at[n, "es_mid_bp"],
                marker=m,
                color=color,
                s=45,
                zorder=3,
            )
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=color, lw=2, label=label) for _, label, color in names
    ]
    b.legend(handles=handles, fontsize=8, frameon=False, loc="upper left", ncol=2)
    b.set(
        xlim=(-0.03, 0.62),
        ylim=(-0.9, 2.6),
        xlabel="Mean net gain vs daily (bp / 10 trading days)",
        ylabel="Change in whole-book ES95 (bp)",
        title="More net P&L can require more tail risk",
    )
    b.yaxis.set_major_locator(MultipleLocator(0.5))
    b.grid(axis="y", alpha=0.14)
    b.text(
        0.99,
        0.03,
        "● 50 stocks     ▲ 100 stocks",
        transform=b.transAxes,
        ha="right",
        fontsize=9,
    )
    fig.subplots_adjust(wspace=0.35, bottom=0.22, top=0.89, left=0.08, right=0.98)
    fig.text(
        0.08,
        0.055,
        "US listed calls, 2019 / 2021 / 2023 / 2025. Midpoint option marks. Positive ES change = larger seller losses.",
        fontsize=9,
        color="#474747",
    )
    fig.savefig(DATA / "us_discrete_clock.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
