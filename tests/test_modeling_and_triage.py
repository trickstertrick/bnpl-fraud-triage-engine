"""Calibration metric bounds, Pay-in-4 unit economics, and triage optimizer invariants."""

from __future__ import annotations

import numpy as np
import pytest

from bnpl_triage.config import SEED, CostConfig, TriageConfig
from bnpl_triage.modeling import (
    IsotonicCalibrator,
    PlattCalibrator,
    compute_ece,
    evaluate_predictions,
)
from bnpl_triage.triage import (
    assign_triage_actions,
    evaluate_policy,
    optimize_triage_thresholds,
)


def test_calibration_metric_bounds_and_perfect_score() -> None:
    y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
    p_perfect = y.astype(float)
    assert compute_ece(y, p_perfect, n_bins=10) == pytest.approx(0.0, abs=1e-12)

    m = evaluate_predictions(y, p_perfect)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["brier_score"] == pytest.approx(0.0)
    assert m["ece_10bin"] == pytest.approx(0.0)

    rng = np.random.default_rng(SEED)
    p_rand = rng.uniform(0.0, 1.0, size=500)
    y_rand = (rng.random(500) < 0.05).astype(int)
    m_rand = evaluate_predictions(y_rand, p_rand)
    for key in ("pr_auc", "roc_auc", "brier_score", "ece_10bin"):
        assert 0.0 <= m_rand[key] <= 1.0


def test_calibrators_output_valid_probabilities() -> None:
    rng = np.random.default_rng(SEED)
    raw = rng.beta(1.2, 8.0, size=1_000)
    y = (rng.random(1_000) < np.clip(raw * 1.4, 0.0, 1.0)).astype(int)

    for cal in (PlattCalibrator(), IsotonicCalibrator()):
        cal.fit(raw, y)
        preds = cal.predict(raw)
        assert preds.shape == raw.shape
        assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_pay_in_4_cost_config_formulas() -> None:
    cfg = CostConfig()
    amt = np.array([200.0, 200.0, 200.0, 200.0])
    # Case 0: approve fraud -> 0.75 * 200 + 20 = 170.0
    # Case 1: block legit -> 0.055 * 200 + 18 = 29.0
    # Case 2: review fraud -> 4.50 + (1 - 0.82) * 170.0 = 35.10
    # Case 3: review legit -> 4.50 + 0.05 * 29.0 = 5.95
    y = np.array([1, 0, 1, 0])
    actions = np.array([0, 2, 1, 1])

    costs = cfg.realized_action_cost(y, actions, amt)
    assert costs[0] == pytest.approx(170.0)
    assert costs[1] == pytest.approx(29.0)
    assert costs[2] == pytest.approx(35.10)
    assert costs[3] == pytest.approx(5.95)


def test_triage_optimizer_invariants_and_capacity_constraint() -> None:
    rng = np.random.default_rng(SEED)
    n = 3_000
    probs = np.clip(rng.beta(0.6, 14.0, size=n), 0.0, 1.0)
    y = (rng.random(n) < probs).astype(int)
    amounts = rng.uniform(50.0, 600.0, size=n)

    cost_cfg = CostConfig()
    triage_cfg = TriageConfig(max_review_rate=0.04, grid_size=80)

    opt_0 = optimize_triage_thresholds(probs, y, amounts, cost_cfg, triage_cfg, max_review_rate=0.0)
    opt_4 = optimize_triage_thresholds(probs, y, amounts, cost_cfg, triage_cfg, max_review_rate=0.04)
    opt_10 = optimize_triage_thresholds(probs, y, amounts, cost_cfg, triage_cfg, max_review_rate=0.10)

    for opt, cap in [(opt_0, 0.0), (opt_4, 0.04), (opt_10, 0.10)]:
        assert 0.0 <= opt.t_low <= opt.t_high <= 1.0
        assert opt.val_review_rate <= cap + 1e-12

    # Larger review capacity is a superset of smaller capacity on the same optimization split
    approve_all_cost = evaluate_policy(probs, y, amounts, 1.0, 1.0, cost_cfg)["total_cost_usd"]
    assert opt_4.val_total_cost_usd <= opt_0.val_total_cost_usd + 1e-6
    assert opt_4.val_total_cost_usd <= approve_all_cost + 1e-6

    actions = assign_triage_actions(probs, opt_4.t_low, opt_4.t_high)
    assert np.all(actions[probs < opt_4.t_low] == 0)
    assert np.all(actions[(probs >= opt_4.t_low) & (probs < opt_4.t_high)] == 1)
    assert np.all(actions[probs >= opt_4.t_high] == 2)
