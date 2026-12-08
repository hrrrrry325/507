"""Figures for the quarterly first-purchase study. Input rates are per 100 prospects."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def quarterly_figure(backtest):
    """Plot realized rates using an equal weight for each selected state."""
    rates = backtest.pivot(index="quarter", columns="rule", values="actual_rate").sort_index()
    positions = np.arange(len(rates))
    fig, ax = plt.subplots(figsize=(6.85, 2.78), layout="constrained")
    ax.plot(positions, rates["all"], color="#656b70", linestyle="--", linewidth=1.2,
            label="All eligible states", zorder=1)
    markers = [
        ("volume", "Unit sales", "s", "#626870", -0.13),
        ("raw", "Pooled rate", "o", "#14776e", 0),
        ("median", "Median rate", "D", "#ba5029", 0.13),
    ]
    for rule, label, marker, color, offset in markers:
        ax.scatter(positions + offset, rates[rule], label=label, marker=marker,
                   facecolor="white" if rule == "raw" else color, edgecolor=color,
                   linewidth=1.15, s=28, zorder=3)
    ax.set_xticks(positions, rates.index.astype(str), fontsize=8)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("First purchases per 100 prospects", fontsize=8.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", color="#d8dcdf", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.015), ncols=4,
              frameon=False, fontsize=8, columnspacing=1.4, handletextpad=0.45)
    return fig


def shortlist_figure(candidates):
    """Compare the pooled and median scores for states shortlisted by either rule."""
    pooled = candidates.sort_values(["raw_rate", "state"], ascending=[False, True])
    median = candidates.sort_values(["median_rate", "state"], ascending=[False, True])
    states = set(pooled.head(3)["state"]) | set(median.head(3)["state"])
    selected = pooled.loc[pooled["state"].isin(states)]
    positions = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(3.47, 2.35), layout="constrained")
    ax.hlines(positions, selected["median_rate"], selected["raw_rate"],
              color="#929a9d", linewidth=1.5)
    ax.scatter(selected["raw_rate"], positions, s=38, marker="o", facecolor="white",
               edgecolor="#14776e", linewidth=1.15, label="Pooled rate", zorder=3)
    ax.scatter(selected["median_rate"], positions, s=24, marker="D",
               facecolor="#ba5029", edgecolor="#ba5029", label="Median rate", zorder=4)
    ax.set_yticks(positions, selected["state"], fontsize=9)
    ax.set_ylim(len(selected) - 0.45, -0.55)
    extent = [*selected["median_rate"], *selected["raw_rate"]]
    padding = max((max(extent) - min(extent)) * 0.12, 0.2)
    ax.set_xlim(max(0, min(extent) - padding), max(extent) + padding)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("First purchases per 100 prospects", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.03, 1.0), ncols=2,
              frameon=False, fontsize=7.5, columnspacing=0.85, handletextpad=0.4)
    return fig
