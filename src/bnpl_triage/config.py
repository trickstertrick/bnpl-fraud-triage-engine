"""Central configuration dataclasses for the BNPL Fraud Triage Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SEED: int = 42


@dataclass(frozen=True)
class SplitConfig:
    """Chronological train / calibration-validation / out-of-time test split boundaries.

    Days are 1-indexed inclusive intervals over the 90-day simulation horizon:
      - Train: Days 1-50
      - Calibration / Validation: Days 51-70
      - Out-of-Time Test: Days 71-90
    """

    start_date: str = "2026-01-01"
    train_end_day: int = 50
    val_end_day: int = 70
    test_end_day: int = 90

    def __post_init__(self) -> None:
        if not (1 <= self.train_end_day < self.val_end_day < self.test_end_day):
            raise ValueError(
                "Split boundaries must satisfy 1 <= train_end_day < val_end_day < test_end_day."
            )


@dataclass(frozen=True)
class DataConfig:
    """Synthetic BNPL Pay-in-4 transaction simulation parameters."""

    seed: int = SEED
    n_transactions: int = 30_000
    n_days: int = 90
    n_shoppers: int = 8_500
    n_merchants: int = 180
    promo_days: tuple[int, ...] = (14, 28, 45, 62, 76, 84)
    promo_volume_multiplier: float = 2.5
    drift_start_day: int = 71


@dataclass(frozen=True)
class CostConfig:
    """BNPL Pay-in-4 unit economics for cost-sensitive fraud triage.

    Default assumptions:
      - Missed fraud (FN): 75% of order amount (3 unpaid installments after 25% down payment)
        plus $20.00 dispute/chargeback operations fee.
      - False decline (FP): 5.5% merchant take-rate margin lost plus $18.00 shopper LTV/insult penalty.
      - Manual review: $4.50 analyst handling cost, 82% true-fraud catch rate,
        5% analyst false-block rate on legitimate orders.
    """

    missed_fraud_amount_factor: float = 0.75
    dispute_fee_usd: float = 20.0
    false_decline_margin_rate: float = 0.055
    false_decline_insult_usd: float = 18.0
    manual_review_cost_usd: float = 4.50
    analyst_catch_rate: float = 0.82
    analyst_false_block_rate: float = 0.05

    def missed_fraud_cost(self, order_amount: np.ndarray | float) -> np.ndarray | float:
        """Economic loss of approving a fraudulent Pay-in-4 order."""
        return self.missed_fraud_amount_factor * order_amount + self.dispute_fee_usd

    def false_decline_cost(self, order_amount: np.ndarray | float) -> np.ndarray | float:
        """Economic loss of wrongly declining a legitimate order."""
        return self.false_decline_margin_rate * order_amount + self.false_decline_insult_usd

    def expected_approve_cost(
        self, prob_fraud: np.ndarray, order_amount: np.ndarray
    ) -> np.ndarray:
        """Expected cost of auto-approving each transaction."""
        return prob_fraud * self.missed_fraud_cost(order_amount)

    def expected_block_cost(
        self, prob_fraud: np.ndarray, order_amount: np.ndarray
    ) -> np.ndarray:
        """Expected cost of auto-blocking each transaction."""
        return (1.0 - prob_fraud) * self.false_decline_cost(order_amount)

    def expected_review_cost(
        self, prob_fraud: np.ndarray, order_amount: np.ndarray
    ) -> np.ndarray:
        """Expected cost of routing each transaction to manual analyst review."""
        c_fn = self.missed_fraud_cost(order_amount)
        c_fp = self.false_decline_cost(order_amount)
        return (
            self.manual_review_cost_usd
            + prob_fraud * (1.0 - self.analyst_catch_rate) * c_fn
            + (1.0 - prob_fraud) * self.analyst_false_block_rate * c_fp
        )

    def realized_action_cost(
        self,
        y_true: np.ndarray,
        actions: np.ndarray,
        order_amount: np.ndarray,
    ) -> np.ndarray:
        """Realized economic loss per transaction under integer actions.

        Action encoding:
          0 = Auto-Approve
          1 = Manual Review (evaluated at analytical analyst catch/false-block expectation)
          2 = Auto-Block
        """
        y = np.asarray(y_true, dtype=float)
        amt = np.asarray(order_amount, dtype=float)
        act = np.asarray(actions, dtype=int)

        c_fn = self.missed_fraud_cost(amt)
        c_fp = self.false_decline_cost(amt)

        cost = np.zeros_like(amt, dtype=float)
        approve_mask = act == 0
        review_mask = act == 1
        block_mask = act == 2

        cost[approve_mask] = y[approve_mask] * c_fn[approve_mask]
        cost[review_mask] = (
            self.manual_review_cost_usd
            + y[review_mask] * (1.0 - self.analyst_catch_rate) * c_fn[review_mask]
            + (1.0 - y[review_mask]) * self.analyst_false_block_rate * c_fp[review_mask]
        )
        cost[block_mask] = (1.0 - y[block_mask]) * c_fp[block_mask]
        return cost


@dataclass(frozen=True)
class TriageConfig:
    """Configuration for the 3-zone capacity-constrained triage optimizer."""

    max_review_rate: float = 0.04
    grid_size: int = 90
    naive_threshold: float = 0.50


@dataclass(frozen=True)
class SLAConfig:
    """Discrete-event analyst review queue SLA simulation parameters.

    Test review events spanning the 20-day out-of-time window are projected onto a
    representative 24-hour operating shift (equivalent to a ~6,700 daily checkout
    BNPL operations pod) so diurnal waves and promo-day surges reflect realistic
    shopper risk operations staffing dynamics.
    """

    max_review_rate: float = 0.04
    checkout_sla_minutes: float = 15.0
    promo_surge_multiplier: float = 2.5
    n_analysts: int = 2
    mean_handle_minutes: float = 6.0
    handle_std_minutes: float = 2.0
    high_risk_quantile: float = 0.70
    seed: int = SEED


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration bundling all sub-configurations."""

    seed: int = SEED
    splits: SplitConfig = field(default_factory=SplitConfig)
    data: DataConfig = field(default_factory=DataConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    triage: TriageConfig = field(default_factory=TriageConfig)
    sla: SLAConfig = field(default_factory=SLAConfig)
    reports_dir: Path = Path("reports")
    figures_dir: Path = Path("reports/figures")
