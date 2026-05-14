"""
Visualization utilities for Monte Carlo simulation results.

Produces publication-quality charts for actuarial reporting:
- Loss distribution histogram with VaR/TVaR markers
- Exceedance probability curve (return period curve)
- Portfolio segment comparison
- Diversification benefit chart
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Optional
from .simulator import SimulationResult
from .portfolio import PortfolioResult


# ── Style constants ───────────────────────────────────────────────────────────
COLORS = {
    "primary": "#2563EB",
    "danger": "#DC2626",
    "warning": "#D97706",
    "success": "#059669",
    "muted": "#6B7280",
    "portfolio": "#7C3AED",
}


def plot_loss_distribution(
    result: SimulationResult,
    output_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Plot aggregate loss distribution with VaR and TVaR markers.

    Shows:
    - Histogram of simulated aggregate losses
    - VaR at 90%, 95%, 99% percentiles as vertical lines
    - TVaR at 99% (expected shortfall beyond VaR_99)
    - Zero-loss probability annotation
    """
    losses = result.aggregate_losses
    non_zero = losses[losses > 0]

    fig, ax = plt.subplots(figsize=(12, 6))

    # Histogram of non-zero losses
    ax.hist(
        non_zero,
        bins=100,
        color=COLORS["primary"],
        alpha=0.6,
        edgecolor="white",
        linewidth=0.3,
        density=True,
        label="Loss distribution",
    )

    # VaR markers
    var_levels = [
        (result.var_90, "VaR 90%", COLORS["success"], "--"),
        (result.var_95, "VaR 95%", COLORS["warning"], "--"),
        (result.var_99, "VaR 99%", COLORS["danger"], "-"),
    ]
    for var_val, label, color, ls in var_levels:
        ax.axvline(var_val, color=color, linestyle=ls, linewidth=1.8, label=f"{label}: {var_val:,.0f}")

    # TVaR_99 shading
    tail_losses = losses[losses >= result.var_99]
    if len(tail_losses) > 0:
        ax.axvline(
            result.tvar_99,
            color=COLORS["danger"],
            linestyle=":",
            linewidth=2.0,
            label=f"TVaR 99%: {result.tvar_99:,.0f}",
        )

    # Annotations
    textstr = (
        f"E[Loss] = {result.mean:,.0f}\n"
        f"Std Dev = {result.std:,.0f}\n"
        f"CV      = {result.cv:.2f}\n"
        f"P(L=0)  = {result.zero_loss_probability:.1%}"
    )
    props = dict(boxstyle="round", facecolor="white", alpha=0.85, edgecolor=COLORS["muted"])
    ax.text(
        0.98, 0.97, textstr,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=props,
        fontfamily="monospace",
    )

    ax.set_title(f"Aggregate Loss Distribution — {result.name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Aggregate Loss ($)", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_exceedance_curve(
    results: List[SimulationResult],
    output_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Plot exceedance probability curve (OEP / return period curve).

    X-axis: Loss amount
    Y-axis: Probability that aggregate loss exceeds X

    This is the standard actuarial risk curve used in pricing and capital allocation.
    A loss at the 1-in-100-year return period corresponds to P(exceed) = 1%.
    """
    palette = [
        COLORS["primary"], COLORS["danger"], COLORS["success"],
        COLORS["warning"], COLORS["portfolio"],
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, result in enumerate(results):
        losses = np.sort(result.aggregate_losses)
        exceedance_prob = 1 - np.arange(1, len(losses) + 1) / len(losses)
        color = palette[i % len(palette)]
        ax.plot(losses, exceedance_prob, color=color, linewidth=2, label=result.name)

    # Return period reference lines
    for rp, label in [(100, "1-in-100"), (200, "1-in-200"), (10, "1-in-10")]:
        ax.axhline(1 / rp, color=COLORS["muted"], linestyle=":", linewidth=1.2, alpha=0.7)
        ax.text(
            ax.get_xlim()[1] * 0.01 if ax.get_xlim()[1] > 0 else 1,
            1 / rp,
            f"  {label}",
            fontsize=8,
            color=COLORS["muted"],
            va="bottom",
        )

    ax.set_yscale("log")
    ax.set_title("Exceedance Probability Curve", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Aggregate Loss ($)", fontsize=10)
    ax.set_ylabel("P(Aggregate Loss > x)", fontsize=10)
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_portfolio_summary(
    portfolio: PortfolioResult,
    output_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Side-by-side summary of portfolio vs individual segments.

    Left:  VaR_99 comparison (segments vs portfolio — shows diversification benefit)
    Right: Portfolio aggregate loss distribution with segment contributions
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Left: VaR_99 bar chart ────────────────────────────────────────────────
    ax = axes[0]
    names = [r.name for r in portfolio.segment_results] + ["Portfolio"]
    var99_values = [r.var_99 for r in portfolio.segment_results] + [portfolio.portfolio_var_99]
    colors = [COLORS["primary"]] * len(portfolio.segment_results) + [COLORS["portfolio"]]

    bars = ax.bar(names, var99_values, color=colors, alpha=0.8, edgecolor="white")

    # Sum of individual VaR_99 reference line
    sum_var = sum(r.var_99 for r in portfolio.segment_results)
    ax.axhline(sum_var, color=COLORS["danger"], linestyle="--", linewidth=1.5,
               label=f"Sum of individual VaR_99: {sum_var:,.0f}")

    for bar, val in zip(bars, var99_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.01,
            f"{val:,.0f}",
            ha="center", va="bottom", fontsize=8, fontweight="bold",
        )

    ax.set_title("VaR 99% by Segment vs Portfolio", fontsize=11, fontweight="bold")
    ax.set_ylabel("VaR 99% ($)", fontsize=9)
    ax.legend(fontsize=8)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.spines[["top", "right"]].set_visible(False)

    diversification = portfolio.diversification_benefit
    ax.text(
        0.98, 0.02,
        f"Diversification benefit: {diversification:,.0f}",
        transform=ax.transAxes, fontsize=8, ha="right", va="bottom",
        color=COLORS["success"], fontweight="bold",
    )

    # ── Right: Portfolio loss distribution ────────────────────────────────────
    ax2 = axes[1]
    port_losses = portfolio.portfolio_aggregate
    non_zero = port_losses[port_losses > 0]

    ax2.hist(
        non_zero, bins=80, color=COLORS["portfolio"], alpha=0.6,
        edgecolor="white", linewidth=0.3, density=True,
    )
    ax2.axvline(portfolio.portfolio_var_99, color=COLORS["danger"], linestyle="-",
                linewidth=2, label=f"VaR 99%: {portfolio.portfolio_var_99:,.0f}")
    ax2.axvline(portfolio.portfolio_tvar_99, color=COLORS["danger"], linestyle=":",
                linewidth=2, label=f"TVaR 99%: {portfolio.portfolio_tvar_99:,.0f}")

    ax2.set_title("Portfolio Aggregate Loss Distribution", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Portfolio Aggregate Loss ($)", fontsize=9)
    ax2.set_ylabel("Density", fontsize=9)
    ax2.legend(fontsize=8)
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    ax2.spines[["top", "right"]].set_visible(False)

    plt.suptitle(
        f"Portfolio Risk Summary  |  E[Loss] = {portfolio.portfolio_mean:,.0f}",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return fig
