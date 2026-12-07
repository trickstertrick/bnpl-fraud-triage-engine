"""One-command deterministic entry point for the BNPL Fraud Triage Engine."""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Allow running directly without editable install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from bnpl_triage.config import PipelineConfig
from bnpl_triage.pipeline import run_full_pipeline


def main() -> None:
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parent
    metrics = run_full_pipeline(cfg=PipelineConfig(), output_root=repo_root)
    elapsed = time.perf_counter() - t0

    ds = metrics["dataset"]
    sel = metrics["modeling"]["selected_variant"]
    sel_test = metrics["modeling"]["test"][sel]
    thr = metrics["triage"]["thresholds"]
    pol_3z = metrics["triage"]["test_policies"]["triage_3zone"]
    sav = metrics["triage"]["test_savings"]
    q_surge_fifo = metrics["queue_simulation"]["promo_surge"]["fifo"]
    q_surge_rp = metrics["queue_simulation"]["promo_surge"]["risk_priority"]

    print("=" * 72)
    print("BNPL Fraud Triage Engine — Pipeline Complete")
    print("=" * 72)
    print(
        f"Dataset: {ds['n_transactions']:,} tx | Overall fraud rate: {ds['overall_fraud_rate']:.2%} "
        f"(Train={ds['splits']['train']['fraud_rate']:.2%}, "
        f"Val={ds['splits']['val']['fraud_rate']:.2%}, "
        f"Test={ds['splits']['test']['fraud_rate']:.2%})"
    )
    print(
        f"Selected Model: {sel} | Test PR-AUC={sel_test['pr_auc']:.4f} | "
        f"ROC-AUC={sel_test['roc_auc']:.4f} | Brier={sel_test['brier_score']:.4f} | "
        f"ECE={sel_test['ece_10bin']:.4f}"
    )
    print(
        f"3-Zone Triage (t_low={thr['t_low']:.4f}, t_high={thr['t_high']:.4f}): "
        f"Test Loss=${pol_3z['total_cost_usd']:,.2f} | "
        f"Review Rate={pol_3z['review_rate']:.2%} | "
        f"Savings vs Approve-All=${sav['vs_approve_all_usd']:,.2f} ({sav['vs_approve_all_pct']:.1%}) | "
        f"vs Naive 0.50=${sav['vs_naive_single_050_usd']:,.2f} ({sav['vs_naive_single_050_pct']:.1%})"
    )
    print(
        f"Promo Surge Queue (2.5x): FIFO High-Risk Fraud <=15m="
        f"{q_surge_fifo['high_risk_fraud_caught_before_sla_rate']:.1%} vs "
        f"Risk-Priority={q_surge_rp['high_risk_fraud_caught_before_sla_rate']:.1%}"
    )
    print(f"Elapsed: {elapsed:.2f}s | Artifacts: reports/metrics.json + reports/figures/*.png")


if __name__ == "__main__":
    main()
