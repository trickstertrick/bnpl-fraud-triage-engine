"""End-to-end deterministic BNPL Fraud Triage Engine pipeline."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from bnpl_triage.config import PipelineConfig
from bnpl_triage.data_generator import assign_chronological_splits, generate_bnpl_transactions
from bnpl_triage.features import ALL_MODEL_FEATURES, build_point_in_time_features
from bnpl_triage.modeling import train_and_calibrate_models
from bnpl_triage.queue_sim import run_queue_sla_experiments
from bnpl_triage.reporting import (
    plot_calibration_reliability,
    plot_pr_curves_comparison,
    plot_queue_sla_simulation,
    plot_triage_cost_frontier,
    write_metrics_json,
)
from bnpl_triage.triage import assign_triage_actions, run_triage_evaluation


def _strip_queue_arrays(queue_results: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Remove per-job raw latency arrays for compact metrics.json serialization."""
    clean: dict[str, Any] = {}
    for scen, policies in queue_results.items():
        clean[scen] = {}
        for pol, stats in policies.items():
            clean[scen][pol] = {
                k: v for k, v in stats.items() if k not in ("wait_minutes", "turnaround_minutes")
            }
    return clean


def run_full_pipeline(
    cfg: PipelineConfig | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Execute the complete deterministic BNPL triage pipeline and persist all artifacts."""
    config = cfg or PipelineConfig()
    root = Path(output_root) if output_root is not None else Path(".")
    reports_dir = root / config.reports_dir
    figures_dir = root / config.figures_dir

    # 1. Generate deterministic 90-day BNPL dataset
    df = generate_bnpl_transactions(data_cfg=config.data, split_cfg=config.splits)
    splits = assign_chronological_splits(df, split_cfg=config.splits)

    # 2. Strictly leakage-free past-only feature engineering (t < event_ts)
    features = build_point_in_time_features(df)

    train_mask = (splits == "train").to_numpy()
    val_mask = (splits == "val").to_numpy()
    test_mask = (splits == "test").to_numpy()

    x_train = features.loc[train_mask, list(ALL_MODEL_FEATURES)]
    y_train = df.loc[train_mask, "is_fraud"].to_numpy(dtype=int)

    x_val = features.loc[val_mask, list(ALL_MODEL_FEATURES)]
    y_val = df.loc[val_mask, "is_fraud"].to_numpy(dtype=int)
    amt_val = df.loc[val_mask, "order_amount_usd"].to_numpy(dtype=float)

    x_test = features.loc[test_mask, list(ALL_MODEL_FEATURES)]
    y_test = df.loc[test_mask, "is_fraud"].to_numpy(dtype=int)
    amt_test = df.loc[test_mask, "order_amount_usd"].to_numpy(dtype=float)
    test_df = df.loc[test_mask].reset_index(drop=True)

    # 3. Train base models strictly on Train; fit calibrators strictly on Validation
    modeling = train_and_calibrate_models(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        seed=config.seed,
    )

    sel = modeling.selected_variant
    probs_val_sel = modeling.val_predictions[sel]
    probs_test_sel = modeling.test_predictions[sel]

    # 4. Joint 3-zone capacity-constrained triage optimization on Validation -> evaluated on Test
    triage_results = run_triage_evaluation(
        probs_val=probs_val_sel,
        y_val=y_val,
        order_amount_val=amt_val,
        probs_test=probs_test_sel,
        y_test=y_test,
        order_amount_test=amt_test,
        cost_cfg=config.costs,
        triage_cfg=config.triage,
    )

    t_low = float(triage_results["thresholds"]["t_low"])
    t_high = float(triage_results["thresholds"]["t_high"])
    actions_test = assign_triage_actions(probs_test_sel, t_low=t_low, t_high=t_high)

    # 5. Discrete-event analyst queue SLA simulation (FIFO vs Risk-Priority, Normal vs Promo Surge)
    queue_results = run_queue_sla_experiments(
        test_df=test_df,
        probs_test=probs_test_sel,
        actions_test=actions_test,
        sla_cfg=config.sla,
        cost_cfg=config.costs,
    )

    # 6. Persist 4 publication-quality figures
    fig_paths = {
        "calibration_reliability": figures_dir / "calibration_reliability.png",
        "pr_curves_comparison": figures_dir / "pr_curves_comparison.png",
        "triage_cost_frontier": figures_dir / "triage_cost_frontier.png",
        "queue_sla_simulation": figures_dir / "queue_sla_simulation.png",
    }
    plot_calibration_reliability(
        y_test=y_test,
        modeling=modeling,
        output_path=fig_paths["calibration_reliability"],
    )
    plot_pr_curves_comparison(
        y_test=y_test,
        modeling=modeling,
        t_low=t_low,
        t_high=t_high,
        output_path=fig_paths["pr_curves_comparison"],
    )
    plot_triage_cost_frontier(
        triage_results=triage_results,
        output_path=fig_paths["triage_cost_frontier"],
    )
    plot_queue_sla_simulation(
        queue_results=queue_results,
        sla_minutes=config.sla.checkout_sla_minutes,
        output_path=fig_paths["queue_sla_simulation"],
    )

    # 7. Assemble and write reports/metrics.json
    def _split_summary(mask: np.ndarray) -> dict[str, Any]:
        sub = df.loc[mask]
        return {
            "n_transactions": int(len(sub)),
            "n_fraud": int(sub["is_fraud"].sum()),
            "fraud_rate": float(sub["is_fraud"].mean()),
            "total_gmv_usd": float(sub["order_amount_usd"].sum()),
            "mean_order_amount_usd": float(sub["order_amount_usd"].mean()),
            "start_ts": str(sub["event_ts"].min()),
            "end_ts": str(sub["event_ts"].max()),
        }

    metrics: dict[str, Any] = {
        "config": {
            "seed": config.seed,
            "splits": asdict(config.splits),
            "costs": asdict(config.costs),
            "triage": asdict(config.triage),
            "sla": asdict(config.sla),
        },
        "dataset": {
            "n_transactions": int(len(df)),
            "n_fraud": int(df["is_fraud"].sum()),
            "overall_fraud_rate": float(df["is_fraud"].mean()),
            "total_gmv_usd": float(df["order_amount_usd"].sum()),
            "mean_order_amount_usd": float(df["order_amount_usd"].mean()),
            "splits": {
                "train": _split_summary(train_mask),
                "val": _split_summary(val_mask),
                "test": _split_summary(test_mask),
            },
        },
        "modeling": {
            "selected_variant": sel,
            "selection_criterion": "lowest_validation_oof_brier_score",
            "validation": modeling.val_metrics,
            "test": modeling.test_metrics,
        },
        "triage": triage_results,
        "queue_simulation": _strip_queue_arrays(queue_results),
    }

    write_metrics_json(metrics, reports_dir / "metrics.json")
    return metrics
