"""Discrete-event analyst review queue SLA simulation.

Compares FIFO vs Risk-Priority queue routing on Out-of-Time Test manual-review
arrivals under Normal Day (1.0x) and Promo Surge (2.5x volume) scenarios.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from bnpl_triage.config import CostConfig, SLAConfig


@dataclass(frozen=True)
class ReviewJob:
    """Single manual-review case entering the analyst queue."""

    job_id: int
    arrival_min: float
    service_min: float
    prob_fraud: float
    order_amount_usd: float
    is_fraud: int
    is_high_risk: bool


def _sample_lognormal_service_times(
    n: int,
    mean_min: float,
    std_min: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw strictly positive LogNormal analyst handle times matching target mean & std."""
    if n == 0:
        return np.array([], dtype=float)
    sigma2 = math.log(1.0 + (std_min / mean_min) ** 2)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean_min) - 0.5 * sigma2
    return np.clip(rng.lognormal(mean=mu, sigma=sigma, size=n), 1.0, 30.0)


def build_shift_jobs(
    review_df: pd.DataFrame,
    sla_cfg: SLAConfig,
    volume_multiplier: float = 1.0,
    seed_offset: int = 0,
) -> list[ReviewJob]:
    """Project Test manual-review arrivals onto a 24-hour operating shift.

    Time-of-day diurnal arrival patterns, calibrated probabilities, order amounts,
    and true fraud labels are preserved directly from the Out-of-Time Test set.
    """
    if review_df.empty:
        return []

    rng = np.random.default_rng(sla_cfg.seed + seed_offset)
    ts = pd.to_datetime(review_df["event_ts"])
    base_arrivals = (
        ts.dt.hour.to_numpy(dtype=float) * 60.0
        + ts.dt.minute.to_numpy(dtype=float)
        + ts.dt.second.to_numpy(dtype=float) / 60.0
    )
    probs = review_df["prob_fraud"].to_numpy(dtype=float)
    amts = review_df["order_amount_usd"].to_numpy(dtype=float)
    y = review_df["is_fraud"].to_numpy(dtype=int)

    high_risk_cutoff = float(np.quantile(probs, sla_cfg.high_risk_quantile))

    n_base = len(review_df)
    target_n = max(1, int(round(n_base * volume_multiplier)))

    if target_n <= n_base:
        idx = np.arange(target_n)
        arrivals = base_arrivals[idx].copy()
    else:
        # Include all base events once, then deterministically sample surge additions
        # with mild +-12 min jitter so Promo Surge preserves the exact diurnal curve.
        extra_n = target_n - n_base
        extra_idx = rng.integers(0, n_base, size=extra_n)
        idx = np.concatenate([np.arange(n_base), extra_idx])
        arrivals = base_arrivals[idx].copy()
        jitter = rng.uniform(-12.0, 12.0, size=extra_n)
        arrivals[n_base:] = np.clip(arrivals[n_base:] + jitter, 0.0, 1439.9)

    service_times = _sample_lognormal_service_times(
        n=target_n,
        mean_min=sla_cfg.mean_handle_minutes,
        std_min=sla_cfg.handle_std_minutes,
        rng=rng,
    )

    order = np.argsort(arrivals, kind="mergesort")
    jobs: list[ReviewJob] = []
    for job_id, pos in enumerate(order):
        src = int(idx[pos])
        p_val = float(probs[src])
        jobs.append(
            ReviewJob(
                job_id=job_id,
                arrival_min=float(arrivals[pos]),
                service_min=float(service_times[pos]),
                prob_fraud=p_val,
                order_amount_usd=float(amts[src]),
                is_fraud=int(y[src]),
                is_high_risk=bool(p_val >= high_risk_cutoff),
            )
        )
    return jobs


def simulate_queue(
    jobs: list[ReviewJob],
    policy: str,
    sla_cfg: SLAConfig,
    cost_cfg: CostConfig,
) -> dict[str, object]:
    """Run deterministic multi-server discrete-event queue simulation.

    Parameters
    ----------
    jobs:
        Jobs sorted by `arrival_min` ascending.
    policy:
        Either `'fifo'` (earliest arrival first) or `'risk_priority'`
        (highest calibrated fraud probability first).
    """
    if policy not in ("fifo", "risk_priority"):
        raise ValueError(f"Unsupported queue policy: {policy!r}")

    if not jobs:
        return {
            "policy": policy,
            "n_jobs": 0,
            "mean_wait_min": 0.0,
            "p95_wait_min": 0.0,
            "mean_turnaround_min": 0.0,
            "p95_turnaround_min": 0.0,
            "sla_breach_rate": 0.0,
            "analyst_utilization": 0.0,
            "high_risk_fraud_reviewed_before_sla_rate": 0.0,
            "high_risk_fraud_caught_before_sla_rate": 0.0,
            "wait_minutes": [],
            "turnaround_minutes": [],
        }

    # Min-heap of analyst free times: (free_time, analyst_id)
    analysts: list[tuple[float, int]] = [(0.0, a) for a in range(sla_cfg.n_analysts)]
    heapq.heapify(analysts)

    # Waiting queue priority heap
    # FIFO key: (arrival_min, job_id)
    # Risk-Priority key: (-prob_fraud, arrival_min, job_id)
    waiting: list[tuple[float, float, int, ReviewJob]] = []

    next_idx = 0
    n_jobs = len(jobs)

    waits = np.zeros(n_jobs, dtype=float)
    turnarounds = np.zeros(n_jobs, dtype=float)
    breached = np.zeros(n_jobs, dtype=bool)
    is_hr_fraud = np.zeros(n_jobs, dtype=bool)
    hr_fraud_within_sla = np.zeros(n_jobs, dtype=bool)

    total_busy_min = 0.0
    max_finish_min = 0.0

    def _push_job(j: ReviewJob) -> None:
        if policy == "fifo":
            key1, key2 = j.arrival_min, float(j.job_id)
        else:
            key1, key2 = -j.prob_fraud, j.arrival_min
        heapq.heappush(waiting, (key1, key2, j.job_id, j))

    while next_idx < n_jobs or waiting:
        earliest_free, analyst_id = analysts[0]

        # Admit all jobs that have arrived by the time the next analyst is free
        while next_idx < n_jobs and jobs[next_idx].arrival_min <= earliest_free:
            _push_job(jobs[next_idx])
            next_idx += 1

        # If no job is waiting yet, advance clock to the next job arrival
        if not waiting and next_idx < n_jobs:
            next_arr = jobs[next_idx].arrival_min
            # Pull in all jobs at that exact arrival timestamp
            while next_idx < n_jobs and jobs[next_idx].arrival_min <= next_arr:
                _push_job(jobs[next_idx])
                next_idx += 1
            # Advance idle analysts up to next_arr
            while analysts[0][0] < next_arr:
                _, aid = heapq.heappop(analysts)
                heapq.heappush(analysts, (next_arr, aid))
            earliest_free, analyst_id = analysts[0]

        # Dispatch highest-priority waiting job to the earliest-free analyst
        heapq.heappop(analysts)
        _, _, _, job = heapq.heappop(waiting)
        start_min = max(earliest_free, job.arrival_min)
        finish_min = start_min + job.service_min
        wait_min = start_min - job.arrival_min
        turn_min = finish_min - job.arrival_min

        heapq.heappush(analysts, (finish_min, analyst_id))

        waits[job.job_id] = wait_min
        turnarounds[job.job_id] = turn_min
        is_breach = turn_min > sla_cfg.checkout_sla_minutes
        breached[job.job_id] = is_breach

        if job.is_high_risk and job.is_fraud == 1:
            is_hr_fraud[job.job_id] = True
            if not is_breach:
                hr_fraud_within_sla[job.job_id] = True

        total_busy_min += job.service_min
        if finish_min > max_finish_min:
            max_finish_min = finish_min

    # Utilization over the 24-hour operating shift (or full horizon if surge overflows shift)
    horizon_min = max(1440.0, max_finish_min)
    utilization = min(1.0, total_busy_min / (sla_cfg.n_analysts * horizon_min))

    n_hr_fraud = int(is_hr_fraud.sum())
    hr_reviewed_within_sla = (
        float(hr_fraud_within_sla.sum() / n_hr_fraud) if n_hr_fraud > 0 else 1.0
    )
    hr_caught_within_sla = hr_reviewed_within_sla * cost_cfg.analyst_catch_rate

    return {
        "policy": policy,
        "n_jobs": n_jobs,
        "mean_wait_min": float(waits.mean()),
        "p95_wait_min": float(np.percentile(waits, 95)),
        "mean_turnaround_min": float(turnarounds.mean()),
        "p95_turnaround_min": float(np.percentile(turnarounds, 95)),
        "sla_breach_rate": float(breached.mean()),
        "analyst_utilization": float(utilization),
        "n_high_risk_fraud": n_hr_fraud,
        "high_risk_fraud_reviewed_before_sla_rate": float(hr_reviewed_within_sla),
        "high_risk_fraud_caught_before_sla_rate": float(hr_caught_within_sla),
        "wait_minutes": waits.tolist(),
        "turnaround_minutes": turnarounds.tolist(),
    }


def run_queue_sla_experiments(
    test_df: pd.DataFrame,
    probs_test: np.ndarray,
    actions_test: np.ndarray,
    sla_cfg: SLAConfig,
    cost_cfg: CostConfig,
) -> dict[str, dict[str, dict[str, object]]]:
    """Compare FIFO vs Risk-Priority under Normal Day (1.0x) and Promo Surge (2.5x)."""
    review_mask = np.asarray(actions_test, dtype=int) == 1
    review_df = test_df.loc[review_mask, ["event_ts", "order_amount_usd", "is_fraud"]].copy()
    review_df["prob_fraud"] = np.asarray(probs_test, dtype=float)[review_mask]

    scenarios = {
        "normal_day": (1.0, 0),
        "promo_surge": (sla_cfg.promo_surge_multiplier, 100),
    }

    results: dict[str, dict[str, dict[str, object]]] = {}
    for scen_name, (mult, seed_off) in scenarios.items():
        jobs = build_shift_jobs(
            review_df=review_df,
            sla_cfg=sla_cfg,
            volume_multiplier=mult,
            seed_offset=seed_off,
        )
        results[scen_name] = {
            "fifo": simulate_queue(jobs, policy="fifo", sla_cfg=sla_cfg, cost_cfg=cost_cfg),
            "risk_priority": simulate_queue(
                jobs, policy="risk_priority", sla_cfg=sla_cfg, cost_cfg=cost_cfg
            ),
        }
    return results
