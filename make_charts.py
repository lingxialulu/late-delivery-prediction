"""Draw the capacity and monthly-trend charts for the webpage.

Run after late_delivery.py: .venv/bin/python make_charts.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import late_delivery as L

OUT = Path(__file__).parent / "outputs" / "charts"

# Reference palette (light mode)
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
PERIOD_FILL = "#f2f2f2"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "svg.fonttype": "none",
})


def save(fig, name):
    """Save a figure as PNG and SVG, then close it.

    Args:
        fig (matplotlib.figure.Figure): Figure to save.
        name (str): File name without extension.

    Returns:
        None. Writes ``<name>.png`` and ``<name>.svg`` to
            ``outputs/charts/``.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def capacity_chart():
    """Draw recall at each flagged share for validation and test.

    Reads ``outputs/capacity_results.csv``, so run late_delivery.py
    first.

    Args:
        None.

    Returns:
        None. Writes ``capacity_comparison.png`` and ``.svg``.
    """
    cap = pd.read_csv(Path(__file__).parent / "outputs" / "capacity_results.csv")
    series = [  # (method in csv, label, color, style)
        ("Rule: short promised window", "Promised-window rule", BLUE, "-"),
        ("Logistic regression (base)", "Logistic regression", ORANGE, "-"),
        ("Gradient boosting (base)", "Gradient boosting", AQUA, "-"),
        ("Random (reference)", "Random", GRAY, "--"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (split, title) in zip(axes, [("val", "Validation · Apr–May 2018"), ("test", "Test · Jun–Aug 2018")]):
        for method, label, color, ls in series:
            d = cap[(cap["split"] == split) & (cap["method"] == method)].sort_values("share")
            x, y = d["share"] * 100, d["recall"] * 100
            ax.plot(x, y, ls, color=color, lw=2, marker="o", ms=7,
                    markeredgecolor=SURFACE, markeredgewidth=2, label=label, zorder=3)
        ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=8)
        ax.set_xticks([5, 10, 20], ["5%", "10%", "20%"])
        ax.set_xlim(3, 22)
        ax.set_xlabel("Share of orders flagged as risky")
        ax.tick_params(length=0)
    axes[0].set_ylabel("Late orders caught (recall, %)")
    axes[0].set_ylim(0, 60)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=4, frameon=False,
               handlelength=2.2)
    fig.suptitle("Share of late orders caught when each method flags the same share of orders",
                 x=0.0, y=1.10, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "capacity_comparison")


def monthly_chart():
    """Draw the monthly late rate above the median promised window.

    Rebuilds the dataset from the raw CSV files.

    Args:
        None.

    Returns:
        None. Writes ``monthly_late_rate_promised_days.png`` and
            ``.svg``.
    """
    df = L.build_dataset()
    df["month"] = df["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    m = df.groupby("month").agg(late=("late", "mean"), promised=("promised_days", "median"))
    m["late"] *= 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1], "hspace": 0.35})
    periods = [("2017-01-01", "2018-04-01", "Train"), ("2018-04-01", "2018-06-01", "Val"),
               ("2018-06-01", "2018-09-01", "Test")]
    for ax in (ax1, ax2):
        for i, (a, b, _) in enumerate(periods):
            if i:  # shade val and test only
                ax.axvspan(pd.Timestamp(a) - pd.Timedelta(days=15), pd.Timestamp(b) - pd.Timedelta(days=15),
                           color=PERIOD_FILL, zorder=0, lw=0)
        # thin divider between validation and test
        ax.axvline(pd.Timestamp("2018-06-01") - pd.Timedelta(days=15), color=SURFACE, lw=3, zorder=1)
        ax.tick_params(length=0)
    for a, b, name in periods:
        mid = pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2 - pd.Timedelta(days=15)
        ax1.text(mid, 21.5, name, ha="center", va="bottom", color=TEXT2, fontsize=10)

    for ax, col, color, title, fmt, ylim in [
        (ax1, "late", BLUE, "Late-delivery rate by purchase month", lambda v, _: f"{v:.0f}%", (0, 21)),
        (ax2, "promised", ORANGE, "Median promised delivery window (days)", lambda v, _: f"{v:.0f}", (0, m["promised"].max() * 1.1)),
    ]:
        ax.plot(m.index, m[col], color=color, lw=2, marker="o", ms=6,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=3)
        ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=18 if ax is ax1 else 8)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_ylim(*ylim)

    # Selective direct labels: the spike and the last two months.
    for d, va in [("2018-03-01", "bottom"), ("2018-08-01", "bottom")]:
        v = m.loc[d, "late"]
        ax1.annotate(f"{v:.0f}%", (pd.Timestamp(d), v), xytext=(0, 8), textcoords="offset points",
                     ha="center", va=va, color=TEXT, fontsize=10)
    for d, dy, va in [("2018-06-01", 8, "bottom"), ("2018-08-01", -10, "top")]:
        v = m.loc[d, "promised"]
        ax2.annotate(f"{v:.0f} days", (pd.Timestamp(d), v), xytext=(0, dy), textcoords="offset points",
                     ha="center", va=va, color=TEXT, fontsize=10)

    ax2.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b\n%Y"))
    ax2.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
    fig.suptitle("Late deliveries and promised delivery windows, Jan 2017 – Aug 2018",
                 x=0.0, y=1.0, ha="left", fontsize=13, fontweight="bold")
    save(fig, "monthly_late_rate_promised_days")


if __name__ == "__main__":
    capacity_chart()
    monthly_chart()
    print(f"Saved charts to {OUT}")
