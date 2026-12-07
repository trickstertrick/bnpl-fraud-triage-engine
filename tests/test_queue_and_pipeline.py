"""Queue SLA simulation sanity checks and end-to-end pipeline artifact integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bnpl_triage.config import SEED, CostConfig, DataConfig, PipelineConfig, SLAConfig
from bnpl_triage.pipeline import run_full_pipeline
from bnpl_triage.queue_sim import ReviewJob, build_shift_jobs, simulate_queue


def test_queue_risk_priority_outperforms_fifo_under_surge() -> None:
    sla_cfg = SLAConfig(n_analysts=1, checkout_sla_minutes=15.0, mean_handle_minutes=5.0, seed=SEED)
    cost_cfg = CostConfig()

    # Construct a bursty wave of 60 jobs arriving within 90 minutes (heavy overload for 1 analyst)
    rng = np.random.default_rng(SEED)
    arrivals = np.sort(rng.uniform(0.0, 90.0, size=60))
    jobs: list[ReviewJob] = []
    for i, arr in enumerate(arrivals):
        # Mix of low-risk legit (p ~ 0.15) and high-risk fraud (p ~ 0.85)
        is_hr = (i % 4) == 3
        p = 0.85 if is_hr else 0.15
        y = 1 if is_hr else 0
        jobs.append(
            ReviewJob(
                job_id=i,
                arrival_min=float(arr),
                service_min=5.0,
                prob_fraud=p,
                order_amount_usd=300.0,
                is_fraud=y,
                is_high_risk=is_hr,
            )
        )

    fifo = simulate_queue(jobs, policy="fifo", sla_cfg=sla_cfg, cost_cfg=cost_cfg)
    rp = simulate_queue(jobs, policy="risk_priority", sla_cfg=sla_cfg, cost_cfg=cost_cfg)

    for res in (fifo, rp):
        assert res["n_jobs"] == 60
        assert res["mean_wait_min"] >= 0.0
        assert res["p95_wait_min"] >= res["mean_wait_min"]
        assert res["mean_turnaround_min"] >= res["mean_wait_min"]
        assert 0.0 <= res["sla_breach_rate"] <= 1.0
        assert 0.0 <= res["analyst_utilization"] <= 1.0
        assert 0.0 <= res["high_risk_fraud_caught_before_sla_rate"] <= 1.0

    # Risk-Priority must protect high-risk fraud far better under surge overload
    assert (
        rp["high_risk_fraud_caught_before_sla_rate"]
        > fifo["high_risk_fraud_caught_before_sla_rate"]
    )


def test_build_shift_jobs_is_deterministic() -> None:
    review_df = pd.DataFrame(
        {
            "event_ts": pd.date_range("2026-03-15 10:00:00", periods=40, freq="17min"),
            "order_amount_usd": np.linspace(80.0, 480.0, 40),
            "is_fraud": [1 if i % 5 == 0 else 0 for i in range(40)],
            "prob_fraud": np.linspace(0.08, 0.45, 40),
        }
    )
    sla_cfg = SLAConfig(seed=SEED)
    j1 = build_shift_jobs(review_df, sla_cfg=sla_cfg, volume_multiplier=2.5, seed_offset=100)
    j2 = build_shift_jobs(review_df, sla_cfg=sla_cfg, volume_multiplier=2.5, seed_offset=100)
    assert j1 == j2
    assert len(j1) == 100


def test_end_to_end_pipeline_artifacts(tmp_path: Path) -> None:
    # Compact deterministic pipeline run into tmp_path to verify full artifact integrity
    cfg = PipelineConfig(
        seed=SEED,
        data=DataConfig(seed=SEED, n_transactions=5_000, n_shoppers=1_400, n_merchants=45),
    )
    metrics = run_full_pipeline(cfg=cfg, output_root=tmp_path)

    metrics_path = tmp_path / "reports" / "metrics.json"
    assert metrics_path.exists()
    loaded = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert loaded["dataset"]["n_transactions"] == 5_000
    assert loaded["modeling"]["selected_variant"] in loaded["modeling"]["test"]

    thr = loaded["triage"]["thresholds"]
    assert 0.0 <= thr["t_low"] <= thr["t_high"] <= 1.0
    assert loaded["triage"]["validation_3zone"]["review_rate"] <= thr["max_review_rate"] + 1e-12

    expected_figs = (
        "calibration_reliability.png",
        "pr_curves_comparison.png",
        "triage_cost_frontier.png",
        "queue_sla_simulation.png",
    )
    for fname in expected_figs:
        fpath = tmp_path / "reports" / "figures" / fname
        assert fpath.exists(), f"Missing figure: {fname}"
        assert fpath.stat().st_size > 10_000, f"Figure appears unexpectedly small: {fname}"
