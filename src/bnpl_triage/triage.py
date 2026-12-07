"""Joint 3-zone cost-sensitive and capacity-constrained fraud triage optimizer.

Action encoding:
  0 = Auto-Approve (p < t_low)
  1 = Manual Review (t_low <= p < t_high)
  2 = Auto-Block (p >= t_high)

Thresholds (t_low, t_high) are optimized strictly on Validation (Days 51-70)
subject to the manual review capacity constraint `review_rate <= max_review_rate`,
then evaluated untouched on Out-of-Time Test (Days 71-90).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bnpl_triage.config import CostConfig, TriageConfig


@dataclass(frozen=True)
class TriageThresholds:
    """Optimal 3-zone triage decision thresholds."""

    t_low: float
    t_high: float
    val_review_rate: float
    val_total_cost_usd: float


def assign_triage_actions(
    probs: np.ndarray,
    t_low: float,
    t_high: float,
) -> np.ndarray:
    """Assign integer triage actions: 0=Approve, 1=Manual Review, 2=Auto-Block."""
    if not (0.0 <= t_low <= t_high <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0 <= t_low <= t_high <= 1; got ({t_low}, {t_high})."
        )
    p = np.asarray(probs, dtype=float)
    actions = np.zeros(len(p), dtype=int)
    actions[(p >= t_low) & (p < t_high)] = 1
    actions[p >= t_high] = 2
    return actions


def _build_candidate_grid(probs: np.ndarray, grid_size: int) -> np.ndarray:
    """Build a dense candidate threshold grid emphasizing the risk tail."""
    p = np.asarray(probs, dtype=float)
    q_tail = np.linspace(0.80, 0.999, max(30, grid_size // 2))
    q_mid = np.linspace(0.05, 0.80, max(15, grid_size // 4))
    u_grid = np.linspace(0.0, 1.0, max(25, grid_size // 2))
    candidates = np.concatenate(
        [
            np.array([0.0, 1.0]),
            np.quantile(p, q_mid),
            np.quantile(p, q_tail),
            u_grid,
        ]
    )
    return np.unique(np.clip(candidates, 0.0, 1.0))


def optimize_triage_thresholds(
    probs_val: np.ndarray,
    y_val: np.ndarray,
    order_amount_val: np.ndarray,
    cost_cfg: CostConfig,
    triage_cfg: TriageConfig,
    max_review_rate: float | None = None,
) -> TriageThresholds:
    """Find joint (t_low, t_high) minimizing Validation economic loss under review capacity."""
    p = np.asarray(probs_val, dtype=float)
    y = np.asarray(y_val, dtype=int)
    amt = np.asarray(order_amount_val, dtype=float)
    n = len(p)
    cap = triage_cfg.max_review_rate if max_review_rate is None else max_review_rate

    if n == 0:
        return TriageThresholds(t_low=0.5, t_high=0.5, val_review_rate=0.0, val_total_cost_usd=0.0)

    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]
    amt_sorted = amt[order]

    # Per-transaction realized cost under each of the 3 actions
    c_app = cost_cfg.realized_action_cost(y_sorted, np.zeros(n, dtype=int), amt_sorted)
    c_rev = cost_cfg.realized_action_cost(y_sorted, np.ones(n, dtype=int), amt_sorted)
    c_blk = cost_cfg.realized_action_cost(y_sorted, np.full(n, 2, dtype=int), amt_sorted)

    pref_app = np.concatenate([[0.0], np.cumsum(c_app)])
    pref_rev = np.concatenate([[0.0], np.cumsum(c_rev)])
    pref_blk = np.concatenate([[0.0], np.cumsum(c_blk)])
    total_blk = pref_blk[n]

    candidates = _build_candidate_grid(p_sorted, triage_cfg.grid_size)
    # Append 1.0 + eps sentinel mapped cleanly to 1.0 so approve-all is always feasible
    cand_idx = np.searchsorted(p_sorted, candidates, side="left")

    # Deduplicate index positions while keeping the cleanest threshold representation
    best_cost = float("inf")
    best_t_low = 1.0
    best_t_high = 1.0
    best_rev_rate = 0.0

    # Also test exact approve-all baseline (idx_low = n, idx_high = n -> t_low=t_high=1.0)
    approve_all_cost = float(pref_app[n])
    if approve_all_cost < best_cost:
        best_cost = approve_all_cost
        best_t_low = 1.0
        best_t_high = 1.0
        best_rev_rate = 0.0

    m = len(candidates)
    for i in range(m):
        idx_l = int(cand_idx[i])
        t_l = float(candidates[i])
        app_part = pref_app[idx_l]

        # Vectorize over all j >= i
        idx_h_arr = cand_idx[i:]
        rev_counts = idx_h_arr - idx_l
        rev_rates = rev_counts / float(n)
        feasible = rev_rates <= cap + 1e-12
        if not np.any(feasible):
            continue

        feas_pos = np.where(feasible)[0]
        idx_h_feas = idx_h_arr[feas_pos]
        costs = app_part + (pref_rev[idx_h_feas] - pref_rev[idx_l]) + (total_blk - pref_blk[idx_h_feas])
        local_best = int(np.argmin(costs))
        local_cost = float(costs[local_best])
        if local_cost < best_cost - 1e-9:
            j = i + int(feas_pos[local_best])
            best_cost = local_cost
            best_t_low = t_l
            best_t_high = float(candidates[j])
            best_rev_rate = float(rev_rates[feas_pos[local_best]])

    # Ensure strict ordering invariant
    best_t_low = float(np.clip(best_t_low, 0.0, 1.0))
    best_t_high = float(np.clip(max(best_t_low, best_t_high), 0.0, 1.0))

    # Recompute exact realized Validation metrics via assign_triage_actions
    val_actions = assign_triage_actions(p, best_t_low, best_t_high)
    exact_rev_rate = float(np.mean(val_actions == 1))
    exact_cost = float(cost_cfg.realized_action_cost(y, val_actions, amt).sum())

    return TriageThresholds(
        t_low=best_t_low,
        t_high=best_t_high,
        val_review_rate=exact_rev_rate,
        val_total_cost_usd=exact_cost,
    )


def evaluate_policy(
    probs: np.ndarray,
    y_true: np.ndarray,
    order_amount: np.ndarray,
    t_low: float,
    t_high: float,
    cost_cfg: CostConfig,
    force_approve_all: bool = False,
) -> dict[str, float]:
    """Evaluate realized economic & operational metrics for a (t_low, t_high) policy."""
    y = np.asarray(y_true, dtype=int)
    amt = np.asarray(order_amount, dtype=float)
    actions = (
        np.zeros(len(y), dtype=int)
        if force_approve_all
        else assign_triage_actions(probs, t_low, t_high)
    )
    costs = cost_cfg.realized_action_cost(y, actions, amt)

    n = len(y)
    n_fraud = int((y == 1).sum())
    n_legit = int((y == 0).sum())

    approve_mask = actions == 0
    review_mask = actions == 1
    block_mask = actions == 2

    # Expected fraud caught = auto-blocked fraud + analyst_catch_rate * reviewed fraud
    fraud_auto_blocked = float(((y == 1) & block_mask).sum())
    fraud_reviewed = float(((y == 1) & review_mask).sum())
    expected_fraud_caught = fraud_auto_blocked + cost_cfg.analyst_catch_rate * fraud_reviewed
    fraud_catch_rate = expected_fraud_caught / n_fraud if n_fraud > 0 else 0.0

    # Expected false declines = auto-blocked legit + analyst_false_block_rate * reviewed legit
    legit_auto_blocked = float(((y == 0) & block_mask).sum())
    legit_reviewed = float(((y == 0) & review_mask).sum())
    expected_false_declines = legit_auto_blocked + cost_cfg.analyst_false_block_rate * legit_reviewed
    false_decline_rate = expected_false_declines / n_legit if n_legit > 0 else 0.0

    # Fraud dollars prevented (gross order amount prevented from default)
    fraud_gmv_prevented = float(
        amt[(y == 1) & block_mask].sum()
        + cost_cfg.analyst_catch_rate * amt[(y == 1) & review_mask].sum()
    )
    total_fraud_gmv = float(amt[y == 1].sum())

    total_cost = float(costs.sum())
    return {
        "t_low": float(t_low),
        "t_high": float(t_high),
        "total_cost_usd": total_cost,
        "cost_per_1k_tx_usd": (total_cost / n * 1000.0) if n > 0 else 0.0,
        "approve_rate": float(approve_mask.mean()) if n > 0 else 0.0,
        "review_rate": float(review_mask.mean()) if n > 0 else 0.0,
        "block_rate": float(block_mask.mean()) if n > 0 else 0.0,
        "n_approved": int(approve_mask.sum()),
        "n_reviewed": int(review_mask.sum()),
        "n_blocked": int(block_mask.sum()),
        "expected_fraud_catch_rate": float(fraud_catch_rate),
        "expected_false_decline_rate": float(false_decline_rate),
        "fraud_gmv_prevented_usd": fraud_gmv_prevented,
        "fraud_gmv_prevented_rate": (
            fraud_gmv_prevented / total_fraud_gmv if total_fraud_gmv > 0 else 0.0
        ),
    }


def compute_cost_frontier(
    probs_val: np.ndarray,
    y_val: np.ndarray,
    order_amount_val: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    order_amount_test: np.ndarray,
    cost_cfg: CostConfig,
    triage_cfg: TriageConfig,
    capacities: tuple[float, ...] = (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.08, 0.10),
) -> list[dict[str, float]]:
    """Trace Validation-optimized and Test-realized cost across review capacity caps."""
    frontier: list[dict[str, float]] = []
    for cap in capacities:
        opt = optimize_triage_thresholds(
            probs_val=probs_val,
            y_val=y_val,
            order_amount_val=order_amount_val,
            cost_cfg=cost_cfg,
            triage_cfg=triage_cfg,
            max_review_rate=cap,
        )
        test_eval = evaluate_policy(
            probs=probs_test,
            y_true=y_test,
            order_amount=order_amount_test,
            t_low=opt.t_low,
            t_high=opt.t_high,
            cost_cfg=cost_cfg,
        )
        frontier.append(
            {
                "capacity_cap": float(cap),
                "t_low": opt.t_low,
                "t_high": opt.t_high,
                "val_review_rate": opt.val_review_rate,
                "val_total_cost_usd": opt.val_total_cost_usd,
                "test_review_rate": test_eval["review_rate"],
                "test_total_cost_usd": test_eval["total_cost_usd"],
                "test_cost_per_1k_tx_usd": test_eval["cost_per_1k_tx_usd"],
                "test_fraud_catch_rate": test_eval["expected_fraud_catch_rate"],
                "test_false_decline_rate": test_eval["expected_false_decline_rate"],
            }
        )
    return frontier


def run_triage_evaluation(
    probs_val: np.ndarray,
    y_val: np.ndarray,
    order_amount_val: np.ndarray,
    probs_test: np.ndarray,
    y_test: np.ndarray,
    order_amount_test: np.ndarray,
    cost_cfg: CostConfig,
    triage_cfg: TriageConfig,
) -> dict[str, object]:
    """Optimize 3-zone and baseline policies on Validation and evaluate on Out-of-Time Test."""
    opt_3zone = optimize_triage_thresholds(
        probs_val=probs_val,
        y_val=y_val,
        order_amount_val=order_amount_val,
        cost_cfg=cost_cfg,
        triage_cfg=triage_cfg,
        max_review_rate=triage_cfg.max_review_rate,
    )
    opt_single = optimize_triage_thresholds(
        probs_val=probs_val,
        y_val=y_val,
        order_amount_val=order_amount_val,
        cost_cfg=cost_cfg,
        triage_cfg=triage_cfg,
        max_review_rate=0.0,
    )

    test_approve_all = evaluate_policy(
        probs_test,
        y_test,
        order_amount_test,
        1.0,
        1.0,
        cost_cfg,
        force_approve_all=True,
    )
    test_naive_050 = evaluate_policy(
        probs_test,
        y_test,
        order_amount_test,
        triage_cfg.naive_threshold,
        triage_cfg.naive_threshold,
        cost_cfg,
    )
    test_opt_single = evaluate_policy(
        probs_test, y_test, order_amount_test, opt_single.t_low, opt_single.t_high, cost_cfg
    )
    test_3zone = evaluate_policy(
        probs_test, y_test, order_amount_test, opt_3zone.t_low, opt_3zone.t_high, cost_cfg
    )

    val_3zone = evaluate_policy(
        probs_val, y_val, order_amount_val, opt_3zone.t_low, opt_3zone.t_high, cost_cfg
    )

    frontier = compute_cost_frontier(
        probs_val=probs_val,
        y_val=y_val,
        order_amount_val=order_amount_val,
        probs_test=probs_test,
        y_test=y_test,
        order_amount_test=order_amount_test,
        cost_cfg=cost_cfg,
        triage_cfg=triage_cfg,
    )

    c_3z = test_3zone["total_cost_usd"]
    savings = {
        "vs_approve_all_usd": float(test_approve_all["total_cost_usd"] - c_3z),
        "vs_approve_all_pct": float(
            (test_approve_all["total_cost_usd"] - c_3z) / max(test_approve_all["total_cost_usd"], 1e-9)
        ),
        "vs_naive_single_050_usd": float(test_naive_050["total_cost_usd"] - c_3z),
        "vs_naive_single_050_pct": float(
            (test_naive_050["total_cost_usd"] - c_3z) / max(test_naive_050["total_cost_usd"], 1e-9)
        ),
        "vs_optimal_single_usd": float(test_opt_single["total_cost_usd"] - c_3z),
        "vs_optimal_single_pct": float(
            (test_opt_single["total_cost_usd"] - c_3z) / max(test_opt_single["total_cost_usd"], 1e-9)
        ),
    }

    return {
        "thresholds": {
            "t_low": opt_3zone.t_low,
            "t_high": opt_3zone.t_high,
            "optimal_single_t": opt_single.t_high,
            "max_review_rate": triage_cfg.max_review_rate,
        },
        "validation_3zone": val_3zone,
        "test_policies": {
            "approve_all": test_approve_all,
            "naive_single_050": test_naive_050,
            "optimal_single": test_opt_single,
            "triage_3zone": test_3zone,
        },
        "test_savings": savings,
        "cost_frontier": frontier,
    }
