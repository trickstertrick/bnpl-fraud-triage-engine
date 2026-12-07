# BNPL Fraud Triage Engine

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![pytest](https://img.shields.io/badge/pytest-14%2F14%20passing-2EA043?logo=pytest&logoColor=white)](tests/)
[![Deterministic](https://img.shields.io/badge/Deterministic-SEED%3D42-6E5494)](src/bnpl_triage/config.py)
[![Portfolio](https://img.shields.io/badge/Portfolio-BNPL%20Shopper%20Risk-0A66C2)](#bnpl-fraud--shopper-risk-portfolio-suite)

A deterministic, cost-sensitive, and capacity-constrained **Buy Now, Pay Later (BNPL) Pay-in-4 Fraud Triage Engine** designed for **Shopper Risk Operations**. The system unifies strictly leakage-free point-in-time feature engineering, post-hoc probability calibration, joint 3-zone economic threshold optimization (`Auto-Approve` / `Manual Review` / `Auto-Block`), and discrete-event analyst queue SLA simulation under normal and 2.5x promotional surge loads.

---

## Problem Statement

In Pay-in-4 BNPL checkout flows, shopper risk operations face an asymmetric, capacity-constrained decision problem:

1. **Asymmetric Unit Economics**: Approving a fraudulent Pay-in-4 order exposes the platform to the remaining 3 unpaid installments (75% of order amount) plus dispute/chargeback operations fees, whereas wrongly declining a legitimate shopper sacrifices merchant take-rate margin plus long-term shopper LTV ("false-decline insult").
2. **Hard Manual Review Capacity**: Risk analyst teams cannot inspect every borderline checkout. Manual review volume must stay within daily staffing capacity (`<= 4.0%` of total checkout volume) while targeting a `15-minute` checkout decision SLA.
3. **Temporal Drift & Queue Surges**: Payday and promotional events trigger `2.5x` checkout volume surges while fraud rings adapt over time. Uncalibrated scores or naive `FIFO` review queues rapidly breach checkout SLAs and let high-risk fraud slip past expiry.

---

## BNPL Pay-in-4 Unit Economics

For each transaction with order amount $A$, calibrated fraud probability $p = \hat{P}(Y=1 \mid x)$, and realized label $y \in \{0, 1\}$, `CostConfig` defines:

- **Missed Fraud Cost (False Negative, $C_{\text{FN}}$)**:
  $$C_{\text{FN}}(A) = 0.75 \cdot A + \$20.00$$
  *(3 defaulted installments after the 25% down payment, plus a \$20 dispute fee.)*

- **False Decline Cost (False Positive, $C_{\text{FP}}$)**:
  $$C_{\text{FP}}(A) = 0.055 \cdot A + \$18.00$$
  *(5.5% lost merchant discount rate margin, plus an \$18 shopper LTV/insult penalty.)*

- **Manual Review Cost (Analytical Expectation, $C_{\text{rev}}$)**:
  $$C_{\text{review}}(y, A) = \$4.50 + y \cdot (1 - 0.82) \cdot C_{\text{FN}}(A) + (1 - y) \cdot 0.05 \cdot C_{\text{FP}}(A)$$
  *(\$4.50 analyst handling cost, 82% true-fraud catch rate, 5% analyst false-block rate.)*

- **3-Zone Triage Optimization Objective (solved strictly on Validation Days 51–70)**:
  $$\min_{0 \le t_{\text{low}} \le t_{\text{high}} \le 1} \sum_{i \in \text{Val}} L\big(y_i, a_i(t_{\text{low}}, t_{\text{high}}), A_i\big) \quad \text{subject to} \quad \frac{1}{|\text{Val}|} \sum_{i \in \text{Val}} \mathbb{I}\big(t_{\text{low}} \le p_i < t_{\text{high}}\big) \le 0.04$$
  where $a_i = \text{Auto-Approve}$ if $p_i < t_{\text{low}}$, $\text{Manual Review}$ if $t_{\text{low}} \le p_i < t_{\text{high}}$, and $\text{Auto-Block}$ if $p_i \ge t_{\text{high}}$.

---

## Architecture

```mermaid
flowchart LR
    A["Deterministic BNPL Simulator\n(30,000 tx, 90 days, SEED=42)"] --> B["Point-in-Time Features\nStrictly t < event_ts\nBounded 1h / 24h / 7d / 30d Windows"]
    B --> C["Chronological Splits\nTrain: Days 1-50\nVal/Calib: Days 51-70\nTest (OOT): Days 71-90"]
    C --> D["Base Classifiers (Train Only)\nL2 LogisticRegression\nHistGradientBoosting"]
    D --> E["Post-Hoc Calibration (Val Only)\nPlatt Sigmoid & Isotonic\n5-Fold Val OOF Selection"]
    E --> F["Joint 3-Zone Triage Optimizer\n(t_low, t_high) on Val\nReview Capacity <= 4.0%"]
    F --> G["Discrete-Event Queue Sim (Test)\nFIFO vs Risk-Priority\nNormal (1.0x) vs Promo Surge (2.5x)"]
    F --> H["Artifacts\nreports/metrics.json\n4 PNG Figures"]
    G --> H
```

---

## Synthetic Data & Leakage-Prevention Assumptions

- **Horizon & Volume**: `30,000` transactions over `90` days (`2026-01-01` to `2026-03-31`), `8,500` shoppers, `180` merchants across 8 BNPL retail categories, with diurnal afternoon/evening traffic waves and `2.5x` promotional spikes on Days `14, 28, 45, 62, 76, 84`.
- **Fraud Dynamics & False-Positive Traps**: Combines organic first-party bust-out and account-takeover signals with coordinated multi-merchant fraud rings (~1.91% overall fraud rate). Explicitly includes realistic false-positive traps—established shoppers shipping gifts `> 250 km` away and `8%` of legitimate shoppers sharing campus/office NAT subnets—plus mild out-of-time concept drift in Days `71–90` (shifting fraud toward mainstream email domains, local mule drops, and jewelry/electronics).
- **Zero Future Leakage**: All rolling velocity (`tx_count_1h`, `tx_count_24h`, `spend_24h_usd`, `distinct_merchants_7d`), entity reuse (`device_prior_tx_count_7d`, `device_prior_distinct_shoppers_7d`, `ip_prior_distinct_shoppers_7d`, `shopper_card_prior_tx_count_30d`), and `amount_ratio_vs_prior_median` features are built in a single chronological pass using strictly past transactions (`t < event_ts`) with bounded TTL windows to prevent cumulative count drift.

### Chronological Dataset Splits (`reports/metrics.json`)

| Split | Days | Window | Transactions | Fraud Count | Fraud Rate | Total GMV (USD) | Mean Order (USD) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Train** | 1–50 | `2026-01-01` – `2026-02-19` | 16,482 | 303 | 1.84% | $2,906,933.08 | $176.37 |
| **Validation / Calib** | 51–70 | `2026-02-20` – `2026-03-11` | 6,486 | 114 | 1.76% | $1,117,227.36 | $172.25 |
| **Out-of-Time Test** | 71–90 | `2026-03-12` – `2026-03-31` | 7,032 | 156 | 2.22% | $1,257,017.93 | $178.76 |
| **Total** | **1–90** | **`2026-01-01` – `2026-03-31`** | **30,000** | **573** | **1.91%** | **$5,281,178.37** | **$176.04** |

---

## Modeling & Probability Calibration Results

Base models are fit strictly on **Train (Days 1–50)**. Platt (sigmoid on log-odds) and Isotonic calibrators are fit strictly on **Validation (Days 51–70)**. Validation calibration metrics use 5-fold out-of-fold calibration within Validation to avoid optimistic Isotonic overfitting, and model selection uses lowest Validation Brier Score (`hgb_platt`, Validation Brier `0.010656`) with zero peeking at Test.

| Model Variant | Val PR-AUC | Val ROC-AUC | Val Brier | Val ECE (10-bin) | Test PR-AUC | Test ROC-AUC | Test Brier | Test ECE (10-bin) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logreg_uncalibrated` | 0.5300 | 0.8809 | 0.010900 | 0.002811 | 0.6266 | 0.9167 | 0.012019 | 0.004393 |
| `logreg_platt` | 0.5239 | 0.8789 | 0.010990 | 0.002225 | 0.6266 | 0.9167 | 0.012824 | 0.004780 |
| `logreg_isotonic` | 0.4938 | 0.8728 | 0.011062 | 0.002240 | 0.5965 | 0.9134 | 0.011983 | 0.003574 |
| `hgb_uncalibrated` | 0.5478 | 0.8785 | 0.010684 | 0.002375 | 0.5882 | 0.9165 | 0.013994 | 0.006258 |
| **`hgb_platt` (Selected)** | **0.5434** | **0.8747** | **0.010656** | **0.003198** | **0.5882** | **0.9165** | **0.013696** | **0.005757** |
| `hgb_isotonic` | 0.5086 | 0.8634 | 0.010677 | 0.002669 | 0.5566 | 0.9135 | 0.013550 | 0.005312 |

*Key Diagnostic*: Platt scaling reduces `hgb` Out-of-Time Test Brier (`0.013994 -> 0.013696`) and 10-bin ECE (`0.006258 -> 0.005757`) while preserving exact ranking (`PR-AUC = 0.5882`, `ROC-AUC = 0.9165`). Notably, under Days 71–90 concept drift, L2 Logistic Regression exhibits higher out-of-time PR-AUC (`0.6266`) than `HistGradientBoosting` (`0.5882`)—a realistic bias-variance trade-off preserved transparently because selection is locked strictly to Validation.

![Calibration Reliability](reports/figures/calibration_reliability.png)

*Figure 1: Out-of-time Test (Days 71–90) 10-bin reliability curves comparing Uncalibrated, Platt (Sigmoid), and Isotonic calibration for `HistGradientBoosting` (left), alongside calibrated risk-score separation for legitimate vs. confirmed fraud orders on a log scale (right).*

![Precision-Recall Curves Comparison](reports/figures/pr_curves_comparison.png)

*Figure 2: Out-of-time Test Precision–Recall curves comparing calibrated L2 Logistic Regression (`PR-AUC = 0.6266`) and calibrated `HistGradientBoosting` (`PR-AUC = 0.5882`), with Validation-selected `Auto-Block` (`p >= 0.477`) and `Review+Block` (`p >= 0.068`) operating points overlaid.*

---

## 3-Zone Cost-Sensitive Triage Results (Out-of-Time Test, Days 71–90)

Using `hgb_platt` probabilities, the joint optimizer selects **`t_low = 0.0682`** and **`t_high = 0.4773`** on Validation (`2.13%` Validation review rate, strictly `<= 4.00%` capacity cap; `optimal_single_t = 0.1364`). Evaluated untouched on Out-of-Time Test (`7,032` transactions):

| Policy | Thresholds | Total Loss (USD) | Loss / 1k Tx (USD) | Approve % | Review % | Block % | Expected Fraud Catch % | Expected False Decline % | Fraud GMV Prevented (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Approve-All` | `—` | $36,858.07 | $5,241.48 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | $0.00 |
| `Naive Single (0.50)` | `p >= 0.5000` | $27,218.90 | $3,870.72 | 99.27% | 0.00% | 0.73% | 25.64% | 0.16% | $12,268.61 |
| `Optimal Single` | `p >= 0.1364` | $15,193.12 | $2,160.57 | 97.95% | 0.00% | 2.05% | 59.62% | 0.74% | $28,614.29 |
| **`3-Zone Triage (<= 4% Cap)`** | **`[0.0682, 0.4773)`** | **$12,530.97** | **$1,781.99** | **96.25%** | **2.99%** | **0.77%** | **64.36%** | **0.26%** | **$31,806.76** |

**Realized Out-of-Time Test Savings (`3-Zone Triage`)**:
- **vs. Approve-All**: **$24,327.09** (**66.00%** loss reduction)
- **vs. Naive Single (`p >= 0.50`)**: **$14,687.92** (**53.96%** loss reduction)
- **vs. Optimal Single (0% Review)**: **$2,662.15** (**17.52%** loss reduction) while cutting the expected false-decline rate nearly **3x** (`0.74% -> 0.26%`) and protecting **70.71%** of fraudulent GMV.

![Triage Cost Frontier](reports/figures/triage_cost_frontier.png)

*Figure 3: Out-of-time economic loss per 1,000 transactions and expected fraud catch rate across manual-review capacity caps up to 10% (left), and total Test economic loss comparison showing 66.0% loss reduction vs. Approve-All and 17.5% vs. Optimal Single Threshold (right).*

---

## Analyst Queue SLA Simulation (FIFO vs. Risk-Priority)

The `210` Test manual-review cases (`2.99%` of Test volume) are projected by exact time-of-day onto a representative 24-hour operations shift staffed by `2` analysts (LogNormal handle time: mean `6.0 min`, std `2.0 min`; checkout decision SLA: `15.0 min`; high-risk tier: top 30% of queued reviews by calibrated fraud probability). We compare `Normal Day (1.0x)` vs. `Promo Surge (2.5x)`:

| Scenario | Routing Policy | Queued Jobs | Mean Wait (min) | P95 Wait (min) | Mean Turnaround (min) | SLA Breach (>15m) | Analyst Utilization | High-Risk Fraud Reviewed <=15m | High-Risk Fraud Caught <=15m |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Normal Day (1.0x)** | `FIFO` | 210 | 1.48 | 8.61 | 7.34 | 4.76% | 42.69% | 97.56% | 80.00% |
| **Normal Day (1.0x)** | `Risk-Priority` | 210 | 1.47 | 6.00 | 7.33 | 5.24% | 42.69% | 100.00% | 82.00% |
| **Promo Surge (2.5x)** | `FIFO` | 525 | 86.14 | 236.23 | 92.08 | 88.00% | 92.43% | 9.09% | 7.45% |
| **Promo Surge (2.5x)** | **`Risk-Priority`** | **525** | **87.00** | **483.89** | **92.94** | **48.00%** | **92.39%** | **96.36%** | **79.02%** |

**Operational Takeaway**: Under normal traffic (`42.69%` utilization), both policies comfortably meet the 15-minute checkout SLA. Under a `2.5x` promo surge (`92.4%` utilization), `FIFO` collapses—`88.00%` of orders breach the SLA and only `7.45%` of high-risk fraud is caught before SLA expiry. Switching to **`Risk-Priority`** routing keeps **`96.36%`** of high-risk fraud reviewed within 15 minutes (`79.02%` caught before SLA expiry, **+71.57 pp** over FIFO) and cuts total SLA breaches from `88.00%` to `48.00%`, deliberately shifting tail latency (`P95 = 483.89 min`) onto low-risk borderline reviews where auto-approval fallback rules can safely absorb overflow.

![Queue SLA Simulation](reports/figures/queue_sla_simulation.png)

*Figure 4: Discrete-event 2-analyst queue simulation under Normal Day (1.0x) vs. Promo Surge (2.5x) traffic: FIFO vs. Risk-Priority mean and P95 wait times against the 15-minute checkout SLA (left), and high-risk fraud caught within 15 minutes vs. overall SLA breach rate (right).*

---

## Project Structure

```text
bnpl-fraud-triage-engine/
├── pyproject.toml
├── run_pipeline.py
├── README.md
├── src/bnpl_triage/
│   ├── __init__.py
│   ├── config.py          # SEED=42, SplitConfig, DataConfig, CostConfig, TriageConfig, SLAConfig
│   ├── data_generator.py  # Deterministic 90-day BNPL Pay-in-4 simulator with drift & FP traps
│   ├── features.py        # Strictly past-only (t < event_ts) bounded-window feature engineering
│   ├── modeling.py        # L2 LogReg & HistGradientBoosting + Platt/Isotonic Val calibration
│   ├── triage.py          # Joint 3-zone capacity-constrained (t_low, t_high) optimizer & frontier
│   ├── queue_sim.py       # Multi-server discrete-event FIFO vs Risk-Priority SLA simulator
│   ├── reporting.py       # JSON metrics writer & 4 matplotlib figure generators
│   └── pipeline.py        # End-to-end deterministic orchestrator
├── tests/
│   ├── test_determinism.py
│   ├── test_leakage.py
│   ├── test_modeling_and_triage.py
│   └── test_queue_and_pipeline.py
└── reports/
    ├── metrics.json
    └── figures/
        ├── calibration_reliability.png
        ├── pr_curves_comparison.png
        ├── triage_cost_frontier.png
        └── queue_sla_simulation.png
```

---

## Quickstart

```bash
# 1. Clone the repository and install with dev dependencies
git clone https://github.com/trickstertrick/bnpl-fraud-triage-engine.git
cd bnpl-fraud-triage-engine
pip install -e ".[dev]"

# 2. Run the deterministic end-to-end pipeline (~6 seconds)
python run_pipeline.py

# 3. Run the full pytest verification suite (determinism, zero-leakage, calibration, triage, SLA)
pytest -v
```

---

## BNPL Fraud & Shopper Risk Portfolio Suite

This repository is part of a 3-project **BNPL Fraud & Shopper Risk** portfolio suite covering checkout triage, account-takeover graph intelligence, and policy rule backtesting:

| Repository | Focus Area |
| --- | --- |
| **[`bnpl-fraud-triage-engine`](https://github.com/trickstertrick/bnpl-fraud-triage-engine)** *(this repo)* | Calibrated 3-Zone Triage & SLA Queue Simulation |
| **[`bnpl-ato-graph-detector`](https://github.com/trickstertrick/bnpl-ato-graph-detector)** | Account-Takeover & Multi-Entity Fraud Ring Graph Detection |
| **[`shopper-risk-rule-backtester`](https://github.com/trickstertrick/shopper-risk-rule-backtester)** | Shopper Risk Policy & Decision Rule Backtesting Framework |

---

## Author

**Yusuf Ercan** — B.S. Statistics, Yıldız Technical University  
GitHub: [https://github.com/trickstertrick](https://github.com/trickstertrick)
