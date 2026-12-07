"""Structured JSON reporting and publication-quality matplotlib figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from sklearn.metrics import precision_recall_curve

from bnpl_triage.modeling import ModelingArtifacts, reliability_curve_bins

# Cohesive portfolio visual palette (Sezzle-inspired deep plum + teal + coral + slate)
_PALETTE = {
    "plum": "#382757",
    "teal": "#0F766E",
    "coral": "#E05A47",
    "amber": "#D97706",
    "slate": "#475569",
    "light_slate": "#94A3B8",
    "bg_grid": "#E2E8F0",
}


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(True, linestyle="--", linewidth=0.6, color=_PALETTE["bg_grid"], alpha=0.85)
    ax.set_axisbelow(True)


def plot_calibration_reliability(
    y_test: np.ndarray,
    modeling: ModelingArtifacts,
    output_path: Path,
) -> None:
    """Plot Test reliability curves (Uncalibrated vs Platt vs Isotonic) + score histogram."""
    base_prefix = modeling.selected_variant.split("_", 1)[0]
    variants = [
        (f"{base_prefix}_uncalibrated", "Uncalibrated", _PALETTE["slate"], "--", "o"),
        (f"{base_prefix}_platt", "Platt (Sigmoid)", _PALETTE["teal"], "-", "s"),
        (f"{base_prefix}_isotonic", "Isotonic", _PALETTE["coral"], "-.", "^"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: Standard 10-bin uniform reliability curve on Out-of-Time Test
    ax1.plot([0, 1], [0, 1], linestyle=":", color="#64748B", linewidth=1.2, label="Perfect calibration")
    for key, label, color, ls, marker in variants:
        probs = modeling.test_predictions[key]
        m = modeling.test_metrics[key]
        curve = reliability_curve_bins(y_test, probs, n_bins=10, strategy="uniform")
        ax1.plot(
            curve["mean_pred"],
            curve["frac_pos"],
            linestyle=ls,
            marker=marker,
            markersize=5.5,
            linewidth=2.0,
            color=color,
            label=f"{label} (Brier={m['brier_score']:.4f}, ECE={m['ece_10bin']:.4f})",
        )

    ax1.set_title(
        f"Out-of-Time Test Reliability ({base_prefix.upper()}, Days 71–90)",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.set_xlabel("Mean Predicted Fraud Probability", fontsize=10)
    ax1.set_ylabel("Observed Fraud Frequency", fontsize=10)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.05)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.94)
    _style_axes(ax1)

    # Right: Predicted probability distribution (log count scale) for selected variant
    sel_probs = modeling.test_predictions[modeling.selected_variant]
    sel_label = modeling.selected_variant.replace("_", " ").upper()
    bins = np.linspace(0.0, 1.0, 31)
    ax2.hist(
        sel_probs[y_test == 0],
        bins=bins,
        alpha=0.65,
        color=_PALETTE["teal"],
        label="Legitimate Orders",
        edgecolor="white",
        linewidth=0.4,
    )
    ax2.hist(
        sel_probs[y_test == 1],
        bins=bins,
        alpha=0.80,
        color=_PALETTE["coral"],
        label="Confirmed Fraud",
        edgecolor="white",
        linewidth=0.4,
    )
    ax2.set_yscale("log")
    ax2.set_title(
        f"Calibrated Risk Score Separation ({sel_label})",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.set_xlabel("Calibrated Fraud Probability", fontsize=10)
    ax2.set_ylabel("Transaction Count (log scale)", fontsize=10)
    ax2.legend(loc="upper right", fontsize=9, frameon=True, facecolor="white")
    _style_axes(ax2)

    fig.tight_layout(pad=1.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pr_curves_comparison(
    y_test: np.ndarray,
    modeling: ModelingArtifacts,
    t_low: float,
    t_high: float,
    output_path: Path,
) -> None:
    """Plot Out-of-Time Test Precision-Recall curves with triage operating points."""
    fig, ax = plt.subplots(figsize=(8.2, 5.4), dpi=180)
    fig.patch.set_facecolor("white")

    # Pick best calibrated variant per base model strictly by Validation Brier
    logreg_best = min(
        ("logreg_platt", "logreg_isotonic"),
        key=lambda k: modeling.val_metrics[k]["brier_score"],
    )
    hgb_best = min(
        ("hgb_platt", "hgb_isotonic"),
        key=lambda k: modeling.val_metrics[k]["brier_score"],
    )

    series = [
        (logreg_best, "Logistic Regression (L2, Calibrated)", _PALETTE["slate"], "--"),
        (hgb_best, "HistGradientBoosting (Calibrated)", _PALETTE["plum"], "-"),
    ]

    for key, label, color, ls in series:
        probs = modeling.test_predictions[key]
        m = modeling.test_metrics[key]
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ax.plot(
            rec,
            prec,
            linestyle=ls,
            linewidth=2.3,
            color=color,
            label=f"{label} | PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f}",
        )

    # Mark operating points of selected model on the PR curve
    sel_probs = modeling.test_predictions[modeling.selected_variant]
    y_arr = np.asarray(y_test, dtype=int)
    for thr, name, color, marker in [
        (t_high, f"Auto-Block (p >= {t_high:.3f})", _PALETTE["coral"], "D"),
        (t_low, f"Review+Block (p >= {t_low:.3f})", _PALETTE["teal"], "o"),
    ]:
        flagged = sel_probs >= thr
        tp = float(((y_arr == 1) & flagged).sum())
        prec_pt = tp / float(flagged.sum()) if flagged.sum() > 0 else 1.0
        rec_pt = tp / float((y_arr == 1).sum()) if (y_arr == 1).sum() > 0 else 0.0
        ax.scatter(
            [rec_pt],
            [prec_pt],
            s=75,
            color=color,
            marker=marker,
            zorder=5,
            edgecolors="white",
            linewidth=1.1,
            label=f"{name} (P={prec_pt:.2f}, R={rec_pt:.2f})",
        )

    prevalence = float(y_arr.mean())
    ax.axhline(
        prevalence,
        color=_PALETTE["light_slate"],
        linestyle=":",
        linewidth=1.3,
        label=f"No-Skill Baseline (Fraud Rate = {prevalence:.2%})",
    )

    ax.set_title(
        "Out-of-Time Test Precision-Recall Comparison (Days 71–90)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax.set_xlabel("Recall (Fraud Capture Rate)", fontsize=10.5)
    ax.set_ylabel("Precision", fontsize=10.5)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.94)
    _style_axes(ax)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_triage_cost_frontier(
    triage_results: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot cost-vs-capacity frontier and policy economic loss comparison on Test."""
    frontier = triage_results["cost_frontier"]
    policies = triage_results["test_policies"]
    thr = triage_results["thresholds"]
    savings = triage_results["test_savings"]

    caps_pct = [pt["capacity_cap"] * 100.0 for pt in frontier]
    test_cost_1k = [pt["test_cost_per_1k_tx_usd"] for pt in frontier]
    test_catch_pct = [pt["test_fraud_catch_rate"] * 100.0 for pt in frontier]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: Capacity-Cost Frontier
    line1 = ax1.plot(
        caps_pct,
        test_cost_1k,
        marker="o",
        linewidth=2.2,
        markersize=5.5,
        color=_PALETTE["plum"],
        label="3-Zone Triage Loss / 1k Tx ($)",
    )
    ax1.axhline(
        policies["naive_single_050"]["cost_per_1k_tx_usd"],
        color=_PALETTE["coral"],
        linestyle="--",
        linewidth=1.5,
        label=f"Naive 0.50 Threshold (${policies['naive_single_050']['cost_per_1k_tx_usd']:,.0f}/1k)",
    )
    ax1.axhline(
        policies["optimal_single"]["cost_per_1k_tx_usd"],
        color=_PALETTE["amber"],
        linestyle="-.",
        linewidth=1.5,
        label=f"Optimal Single Threshold (${policies['optimal_single']['cost_per_1k_tx_usd']:,.0f}/1k)",
    )
    cap_sla_pct = thr["max_review_rate"] * 100.0
    ax1.axvline(
        cap_sla_pct,
        color=_PALETTE["teal"],
        linestyle=":",
        linewidth=1.8,
        label=f"SLA Capacity Cap ({cap_sla_pct:.1f}%)",
    )

    ax1_r = ax1.twinx()
    line2 = ax1_r.plot(
        caps_pct,
        test_catch_pct,
        marker="s",
        linestyle="--",
        linewidth=1.6,
        markersize=4.5,
        color=_PALETTE["teal"],
        alpha=0.85,
        label="Expected Fraud Catch Rate (%)",
    )
    ax1_r.set_ylabel("Expected Fraud Catch Rate (%)", fontsize=10, color=_PALETTE["teal"])
    ax1_r.tick_params(axis="y", labelcolor=_PALETTE["teal"])
    ax1_r.spines["top"].set_visible(False)

    ax1.set_title(
        "Out-of-Time Cost vs. Manual Review Capacity Frontier",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.set_xlabel("Max Manual Review Capacity (% of Volume)", fontsize=10)
    ax1.set_ylabel("Realized Economic Loss per 1,000 Tx (USD)", fontsize=10)
    _style_axes(ax1)

    # Combine legends cleanly in the open white band between Optimal Single and Fraud Catch plateau
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax1_r.get_legend_handles_labels()
    leg = ax1.legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="center right",
        bbox_to_anchor=(0.98, 0.45),
        fontsize=7.7,
        frameon=True,
        facecolor="white",
        framealpha=1.0,
    )
    leg.set_zorder(10)
    ax1.set_zorder(ax1_r.get_zorder() + 1)
    ax1.patch.set_visible(False)

    # Right: Realized Test Total Loss Bar Comparison
    names = [
        "Approve-All",
        "Naive Single\n(p >= 0.50)",
        "Optimal Single\n(0% Review)",
        f"3-Zone Triage\n(<= {cap_sla_pct:.0f}% Review)",
    ]
    costs = [
        policies["approve_all"]["total_cost_usd"],
        policies["naive_single_050"]["total_cost_usd"],
        policies["optimal_single"]["total_cost_usd"],
        policies["triage_3zone"]["total_cost_usd"],
    ]
    bar_colors = [
        _PALETTE["light_slate"],
        _PALETTE["coral"],
        _PALETTE["amber"],
        _PALETTE["teal"],
    ]
    bars = ax2.bar(names, costs, color=bar_colors, width=0.58, edgecolor="white", linewidth=0.8)
    for bar, val in zip(bars, costs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(costs) * 0.018,
            f"${val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
        )

    ax2.set_ylim(0, max(costs) * 1.18)
    ax2.set_title(
        f"Out-of-Time Test Total Loss (Saves {savings['vs_approve_all_pct']:.1%} vs Approve-All)",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.set_ylabel("Total Realized Economic Loss (USD, Days 71–90)", fontsize=10)
    ax2.tick_params(axis="x", labelsize=9.2)
    _style_axes(ax2)

    fig.tight_layout(pad=1.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_queue_sla_simulation(
    queue_results: dict[str, dict[str, dict[str, Any]]],
    sla_minutes: float,
    output_path: Path,
) -> None:
    """Plot FIFO vs Risk-Priority queue wait times and SLA fraud capture under Normal vs Surge."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1), dpi=180)
    fig.patch.set_facecolor("white")

    scen_keys = ["normal_day", "promo_surge"]
    scen_labels = ["Normal Day (1.0x)", "Promo Surge (2.5x)"]
    x = np.arange(len(scen_keys))
    width = 0.28

    # Left: Mean and P95 Wait Times (FIFO vs Risk-Priority) on clean grouped bars + symlog scale
    fifo_mean = [queue_results[s]["fifo"]["mean_wait_min"] for s in scen_keys]
    rp_mean = [queue_results[s]["risk_priority"]["mean_wait_min"] for s in scen_keys]
    fifo_p95 = [queue_results[s]["fifo"]["p95_wait_min"] for s in scen_keys]
    rp_p95 = [queue_results[s]["risk_priority"]["p95_wait_min"] for s in scen_keys]

    w1 = 0.19
    b1 = ax1.bar(
        x - 1.5 * w1,
        fifo_mean,
        width=w1,
        color=_PALETTE["coral"],
        label="FIFO — Mean Wait",
    )
    b2 = ax1.bar(
        x - 0.5 * w1,
        rp_mean,
        width=w1,
        color=_PALETTE["teal"],
        label="Risk-Priority — Mean Wait",
    )
    b3 = ax1.bar(
        x + 0.5 * w1,
        fifo_p95,
        width=w1,
        color=_PALETTE["plum"],
        alpha=0.88,
        label="FIFO — P95 Wait",
    )
    b4 = ax1.bar(
        x + 1.5 * w1,
        rp_p95,
        width=w1,
        color=_PALETTE["amber"],
        alpha=0.90,
        label="Risk-Priority — P95 Wait",
    )
    ax1.axhline(
        sla_minutes,
        color="#334155",
        linestyle="--",
        linewidth=1.5,
        label=f"{sla_minutes:.0f}-min Checkout SLA",
    )
    ax1.set_yscale("symlog", linthresh=10.0)
    ax1.set_yticks([0, 2, 5, 10, 15, 50, 100, 250, 500])
    ax1.get_yaxis().set_major_formatter(mticker.ScalarFormatter())

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            offset = h * 1.12 if h >= 10.0 else h + 0.35
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                offset,
                f"{h:.1f}m",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(scen_labels, fontsize=10)
    ax1.set_ylabel("Queue Wait Time (Minutes, symlog scale)", fontsize=10)
    ax1.set_title(
        "Analyst Queue Wait Times: Normal vs. 2.5x Promo Surge",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.set_ylim(0, max(fifo_p95 + rp_p95 + [sla_minutes]) * 2.1)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94)
    _style_axes(ax1)

    # Right: High-Risk Fraud Caught Before 15-min SLA (%) & Overall SLA Breach Rate (%)
    fifo_hr = [
        queue_results[s]["fifo"]["high_risk_fraud_caught_before_sla_rate"] * 100.0
        for s in scen_keys
    ]
    rp_hr = [
        queue_results[s]["risk_priority"]["high_risk_fraud_caught_before_sla_rate"] * 100.0
        for s in scen_keys
    ]
    fifo_breach = [queue_results[s]["fifo"]["sla_breach_rate"] * 100.0 for s in scen_keys]
    rp_breach = [queue_results[s]["risk_priority"]["sla_breach_rate"] * 100.0 for s in scen_keys]

    w2 = 0.19
    bars_r1 = ax2.bar(
        x - 1.5 * w2,
        fifo_hr,
        width=w2,
        color=_PALETTE["coral"],
        label="FIFO: High-Risk Fraud Caught <=15m (%)",
    )
    bars_r2 = ax2.bar(
        x - 0.5 * w2,
        rp_hr,
        width=w2,
        color=_PALETTE["teal"],
        label="Risk-Priority: High-Risk Fraud Caught <=15m (%)",
    )
    bars_r3 = ax2.bar(
        x + 0.5 * w2,
        fifo_breach,
        width=w2,
        color=_PALETTE["light_slate"],
        hatch="//",
        edgecolor="#475569",
        label="FIFO: Overall SLA Breach (%)",
    )
    bars_r4 = ax2.bar(
        x + 1.5 * w2,
        rp_breach,
        width=w2,
        color=_PALETTE["amber"],
        hatch="//",
        edgecolor="#92400E",
        label="Risk-Priority: Overall SLA Breach (%)",
    )

    for grp in (bars_r1, bars_r2, bars_r3, bars_r4):
        for bar in grp:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#0F172A",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(scen_labels, fontsize=10)
    ax2.set_ylabel("Percentage (%)", fontsize=10)
    ax2.set_ylim(0, 124)
    ax2.set_title(
        "High-Risk Fraud Caught Before SLA vs. Overall SLA Breaches",
        fontsize=11.3,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.legend(loc="upper left", fontsize=7.7, frameon=True, facecolor="white", framealpha=0.92)
    _style_axes(ax2)

    fig.tight_layout(pad=1.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_metrics_json(metrics: dict[str, Any], output_path: Path) -> None:
    """Serialize structured pipeline metrics cleanly to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, sort_keys=False)
        fh.write("\n")
