"""Deterministic synthetic BNPL Pay-in-4 transaction simulator.

Generates 90 days of realistic BNPL transactions (~30,000 rows, ~1.8%-2.2% fraud)
with diurnal traffic waves, promo-day volume surges, fraud attack patterns
(velocity bursts, shared fraud devices, first-party bust-out), realistic
false-positive traps (legit gift shipping, shared campus/office IPs, promo
shopping sprees), and mild out-of-time concept drift in Days 71-90.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from bnpl_triage.config import DataConfig, SplitConfig

SCHEMA_COLUMNS: tuple[str, ...] = (
    "tx_id",
    "shopper_id",
    "merchant_id",
    "event_ts",
    "order_amount_usd",
    "installment_plan",
    "merchant_category",
    "card_type",
    "device_id",
    "ip_subnet",
    "billing_zip",
    "shipping_zip",
    "shipping_billing_dist_km",
    "email_domain",
    "account_age_days",
    "avs_match",
    "cvv_match",
    "is_fraud",
)

MERCHANT_CATEGORIES: tuple[str, ...] = (
    "apparel",
    "beauty",
    "electronics",
    "sneakers_streetwear",
    "home_goods",
    "digital_gift_cards",
    "jewelry",
    "health_wellness",
)

# Category share, log-amount mu/sigma, and inherent fraud log-odds lift
_CAT_WEIGHTS = np.array([0.24, 0.16, 0.13, 0.11, 0.14, 0.05, 0.07, 0.10])
_CAT_AMT_MU = {
    "apparel": 4.65,
    "beauty": 4.25,
    "electronics": 5.65,
    "sneakers_streetwear": 5.30,
    "home_goods": 5.05,
    "digital_gift_cards": 4.90,
    "jewelry": 5.55,
    "health_wellness": 4.45,
}
_CAT_AMT_SIGMA = {
    "apparel": 0.45,
    "beauty": 0.40,
    "electronics": 0.50,
    "sneakers_streetwear": 0.40,
    "home_goods": 0.50,
    "digital_gift_cards": 0.45,
    "jewelry": 0.55,
    "health_wellness": 0.40,
}

_EMAIL_DOMAINS = (
    "gmail.com",
    "icloud.com",
    "yahoo.com",
    "outlook.com",
    "edu_campus.edu",
    "proton.me",
    "temp-mail.io",
)

_INSTALLMENT_PLANS = ("pay_in_4", "pay_in_4_plus", "pay_in_2")


def _build_diurnal_hour_probs() -> np.ndarray:
    """Realistic 24-hour checkout traffic density peaking afternoon/evening."""
    hours = np.arange(24, dtype=float)
    # Daytime hump centered around 15:00 + evening hump around 20:00
    density = (
        0.18
        + 0.85 * np.exp(-0.5 * ((hours - 14.5) / 3.8) ** 2)
        + 0.70 * np.exp(-0.5 * ((hours - 20.5) / 2.6) ** 2)
    )
    return density / density.sum()


def _haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance in kilometers."""
    r = 6371.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def generate_bnpl_transactions(
    data_cfg: DataConfig | None = None,
    split_cfg: SplitConfig | None = None,
) -> pd.DataFrame:
    """Generate deterministic BNPL Pay-in-4 transactions across a 90-day horizon.

    Returns a DataFrame sorted strictly ascending by `event_ts` matching `SCHEMA_COLUMNS`.
    """
    cfg = data_cfg or DataConfig()
    splits = split_cfg or SplitConfig()
    rng = np.random.default_rng(cfg.seed)

    start_ts = pd.Timestamp(splits.start_date)
    n_total = cfg.n_transactions
    n_days = cfg.n_days

    # Reserve ~1.25% of total volume for explicit coordinated fraud-ring bursts
    # so velocity + shared-device + multi-merchant patterns appear organically.
    n_burst_tx = int(round(n_total * 0.0125))
    n_organic_tx = n_total - n_burst_tx

    # ------------------------------------------------------------------
    # 1. Merchant catalog
    # ------------------------------------------------------------------
    merchant_ids = np.array([f"MCH_{i:03d}" for i in range(1, cfg.n_merchants + 1)])
    merchant_cats = rng.choice(MERCHANT_CATEGORIES, size=cfg.n_merchants, p=_CAT_WEIGHTS)
    cat_to_merchants = {
        cat: np.where(merchant_cats == cat)[0] for cat in MERCHANT_CATEGORIES
    }
    # Ensure every category has at least one merchant
    for idx, cat in enumerate(MERCHANT_CATEGORIES):
        if len(cat_to_merchants[cat]) == 0:
            merchant_cats[idx] = cat
    cat_to_merchants = {
        cat: np.where(merchant_cats == cat)[0] for cat in MERCHANT_CATEGORIES
    }

    # ------------------------------------------------------------------
    # 2. Zip code coordinate bank (500 US-style 5-digit zips)
    # ------------------------------------------------------------------
    n_zips = 500
    zip_codes = np.array([f"{z:05d}" for z in rng.choice(np.arange(10001, 99500), size=n_zips, replace=False)])
    zip_lat = rng.uniform(25.8, 47.6, size=n_zips)
    zip_lon = rng.uniform(-122.4, -71.0, size=n_zips)

    # ------------------------------------------------------------------
    # 3. Shopper population + shared campus/office IP trap pool
    # ------------------------------------------------------------------
    n_shoppers = cfg.n_shoppers
    shopper_ids = np.array([f"SHP_{i:05d}" for i in range(1, n_shoppers + 1)])
    shopper_zip_idx = rng.integers(0, n_zips, size=n_shoppers)
    shopper_device = np.array([f"DEV_{i:05d}" for i in range(1, n_shoppers + 1)])

    # ~8% of legitimate shoppers belong to shared campus/office NAT subnets
    n_shared_subnets = 24
    shared_subnets = np.array([f"198.51.{10 + i}.0/24" for i in range(n_shared_subnets)])
    is_campus_shopper = rng.random(n_shoppers) < 0.08
    shopper_ip = np.array(
        [
            f"{rng.integers(24, 210)}.{rng.integers(1, 250)}.{rng.integers(1, 250)}.0/24"
            for _ in range(n_shoppers)
        ],
        dtype=object,
    )
    shopper_ip[is_campus_shopper] = rng.choice(shared_subnets, size=int(is_campus_shopper.sum()))

    # Shopper account signup offsets (days relative to start_date; negative = pre-existing).
    # Stationary acquisition mix: 86% established pre-existing shoppers + 14% newly acquired
    # cohorts whose transactions only occur on/after their signup day.
    is_new_cohort = rng.random(n_shoppers) < 0.14
    signup_offset_days = np.where(
        ~is_new_cohort,
        -rng.gamma(shape=1.8, scale=105.0, size=n_shoppers),
        rng.uniform(0.0, n_days - 2.0, size=n_shoppers),
    )

    shopper_email = rng.choice(
        _EMAIL_DOMAINS,
        size=n_shoppers,
        p=[0.50, 0.18, 0.12, 0.11, 0.04, 0.035, 0.015],
    )
    shopper_email[is_campus_shopper & (rng.random(n_shoppers) < 0.55)] = "edu_campus.edu"

    shopper_card = rng.choice(
        ("debit", "credit", "prepaid"),
        size=n_shoppers,
        p=[0.66, 0.25, 0.09],
    )
    shopper_spend_mult = np.clip(rng.lognormal(mean=0.0, sigma=0.25, size=n_shoppers), 0.55, 2.2)

    # ------------------------------------------------------------------
    # 4. Daily volume schedule with weekend bump + 2.5x promo surges
    # ------------------------------------------------------------------
    days = np.arange(1, n_days + 1)
    day_weights = np.ones(n_days, dtype=float)
    for idx, d in enumerate(days):
        dow = (start_ts + pd.Timedelta(days=int(d - 1))).dayofweek
        if dow >= 4:  # Fri-Sun slight retail bump
            day_weights[idx] *= 1.15
        if int(d) in cfg.promo_days:
            day_weights[idx] *= cfg.promo_volume_multiplier
    day_probs = day_weights / day_weights.sum()
    hour_probs = _build_diurnal_hour_probs()

    # ------------------------------------------------------------------
    # 5. Organic transactions
    # ------------------------------------------------------------------
    org_day = rng.choice(days, size=n_organic_tx, p=day_probs)
    org_hour = rng.choice(np.arange(24), size=n_organic_tx, p=hour_probs)
    org_sec = rng.integers(0, 3600, size=n_organic_tx)
    org_offset_sec = (org_day - 1) * 86400 + org_hour * 3600 + org_sec

    # Activity power-law across shoppers (realistic repeat BNPL shoppers)
    shopper_activity = rng.pareto(a=2.3, size=n_shoppers) + 0.5
    shopper_activity /= shopper_activity.sum()
    org_shopper_idx = rng.choice(n_shoppers, size=n_organic_tx, p=shopper_activity)

    # Account age strictly consistent with signup_offset_days (stationary across 90 days)
    org_day_float = org_offset_sec / 86400.0
    org_signup = signup_offset_days[org_shopper_idx]
    # If an event landed before a newly acquired shopper's signup, re-map it to an
    # established pre-existing shopper so early days do not get an artificial age-0 spike.
    pre_existing_pool = np.where(~is_new_cohort)[0]
    before_signup = org_day_float < org_signup
    if np.any(before_signup):
        org_shopper_idx[before_signup] = rng.choice(
            pre_existing_pool, size=int(before_signup.sum())
        )
        org_signup = signup_offset_days[org_shopper_idx]
    org_account_age = np.maximum(0.0, org_day_float - org_signup)
    # Inject a realistic stationary 8% stream of brand-new Day 0-5 first-time BNPL checkouts
    first_time_mask = rng.random(n_organic_tx) < 0.08
    org_account_age[first_time_mask] = rng.uniform(0.0, 5.0, size=int(first_time_mask.sum()))

    org_cat = rng.choice(MERCHANT_CATEGORIES, size=n_organic_tx, p=_CAT_WEIGHTS)
    org_merchant_idx = np.array(
        [rng.choice(cat_to_merchants[c]) for c in org_cat], dtype=int
    )

    is_promo = np.isin(org_day, cfg.promo_days)
    # Promo-day orders have modest basket bump (+12%)
    org_amt_mu = np.array([_CAT_AMT_MU[c] for c in org_cat])
    org_amt_sigma = np.array([_CAT_AMT_SIGMA[c] for c in org_cat])
    org_amount = (
        np.exp(rng.normal(org_amt_mu, org_amt_sigma))
        * shopper_spend_mult[org_shopper_idx]
        * np.where(is_promo, 1.12, 1.0)
    )
    org_amount = np.round(np.clip(org_amount, 25.0, 1500.0), 2)

    org_plan = rng.choice(_INSTALLMENT_PLANS, size=n_organic_tx, p=[0.88, 0.05, 0.07])
    org_card = shopper_card[org_shopper_idx].copy()
    org_device = shopper_device[org_shopper_idx].copy()
    org_ip = shopper_ip[org_shopper_idx].copy()
    org_email = shopper_email[org_shopper_idx].copy()

    org_bill_zip_idx = shopper_zip_idx[org_shopper_idx]
    org_ship_zip_idx = org_bill_zip_idx.copy()

    # Legitimate gift-shipping false-positive trap (~7.5% of organic orders, higher on promo days)
    gift_prob = np.where(is_promo, 0.11, 0.07)
    is_gift_ship = rng.random(n_organic_tx) < gift_prob
    # Also ~2.5% opportunistic risky mismatches
    is_risky_ship = (~is_gift_ship) & (rng.random(n_organic_tx) < 0.025)
    diff_ship_mask = is_gift_ship | is_risky_ship
    org_ship_zip_idx[diff_ship_mask] = rng.integers(0, n_zips, size=int(diff_ship_mask.sum()))

    org_dist_km = _haversine_km(
        zip_lat[org_bill_zip_idx],
        zip_lon[org_bill_zip_idx],
        zip_lat[org_ship_zip_idx],
        zip_lon[org_ship_zip_idx],
    )
    org_dist_km = np.round(np.where(org_bill_zip_idx == org_ship_zip_idx, 0.0, org_dist_km), 1)

    # Occasional legit AVS/CVV friction (typos, recent move) vs fraud signals
    org_avs = (rng.random(n_organic_tx) < np.where(is_risky_ship, 0.72, 0.965)).astype(int)
    org_cvv = (rng.random(n_organic_tx) < 0.982).astype(int)

    # Organic fraud probability via realistic non-linear risk model + mild Days 71-90 drift
    is_drift = org_day >= cfg.drift_start_day
    is_night = (org_hour >= 0) & (org_hour <= 5)
    high_risk_cat = np.isin(org_cat, ("electronics", "digital_gift_cards", "sneakers_streetwear", "jewelry"))
    new_acct = org_account_age < 7.0
    very_new_acct = org_account_age < 2.0
    prepaid = org_card == "prepaid"
    temp_mail = org_email == "temp-mail.io"
    high_amt = org_amount > 380.0
    far_ship = org_dist_km > 250.0

    # Base organic fraud log-odds (~1.0% organic + ~1.1% coordinated rings -> ~2.0% total)
    logits = np.full(n_organic_tx, -6.10, dtype=float)
    logits += np.where(new_acct, 1.10, 0.0)
    logits += np.where(very_new_acct, 0.85, 0.0)
    logits += np.where(prepaid, 0.85, 0.0)
    logits += np.where(org_avs == 0, 1.25, 0.0)
    logits += np.where(org_cvv == 0, 1.45, 0.0)
    logits += np.where(high_risk_cat, 0.65, 0.0)
    logits += np.where(org_cat == "digital_gift_cards", 0.60, 0.0)
    logits += np.where(high_amt, 0.55, 0.0)
    logits += np.where(is_night, 0.45, 0.0)
    # Strong non-linear interactions (where boosted trees shine over linear baselines):
    # 1) Far shipping is high-risk ONLY on new accounts or AVS fails, NOT on legit gift shippers
    logits += np.where(far_ship & (new_acct | (org_avs == 0)), 2.25, 0.0)
    logits += np.where(far_ship & (~new_acct) & (org_avs == 1) & is_gift_ship, -0.85, 0.0)
    # 2) Disposable email + high-risk category interaction (weakens slightly in drift Days 71-90)
    logits += np.where(temp_mail & (~is_drift), 1.45, 0.0)
    logits += np.where(temp_mail & is_drift, 0.85, 0.0)
    logits += np.where(temp_mail & high_risk_cat, 1.20, 0.0)
    # 3) First-party bust-out signature: new account + prepaid + high-risk category + high ticket
    logits += np.where(new_acct & prepaid & high_risk_cat & high_amt, 2.30, 0.0)
    # 4) Late-night AVS/CVV failure on electronics/gift cards
    logits += np.where(is_night & ((org_avs == 0) | (org_cvv == 0)) & high_risk_cat, 1.65, 0.0)
    # Mild out-of-time concept drift in Days 71-90: elevated jewelry/electronics & slightly higher baseline
    logits += np.where(is_drift, 0.16, 0.0)
    logits += np.where(is_drift & np.isin(org_cat, ("jewelry", "electronics")) & high_amt, 0.60, 0.0)

    org_fraud_prob = 1.0 / (1.0 + np.exp(-logits))
    org_is_fraud = (rng.random(n_organic_tx) < org_fraud_prob).astype(int)

    # ------------------------------------------------------------------
    # 6. Coordinated fraud-ring & card-testing bursts (~1.1% of volume)
    # ------------------------------------------------------------------
    # Each burst uses a shared fraud device / mule subnet across 3-6 rapid transactions
    # within 15-180 minutes, mostly fraudulent (~84% fraud, ~16% failed/probing legit-looking noise)
    burst_records: list[dict[str, object]] = []
    n_fraud_devices = 45
    fraud_devices = np.array([f"DEV_RING_{i:03d}" for i in range(1, n_fraud_devices + 1)])
    fraud_subnets = np.array([f"45.133.{i}.0/24" for i in range(1, 30)])

    burst_hour_weights = np.array([0.08] * 6 + [0.025] * 12 + [0.0366667] * 6, dtype=float)
    burst_hour_probs = burst_hour_weights / burst_hour_weights.sum()

    created_burst = 0
    while created_burst < n_burst_tx:
        burst_size = int(min(rng.integers(3, 7), n_burst_tx - created_burst))
        b_day = int(rng.choice(days, p=day_probs))
        in_drift = b_day >= cfg.drift_start_day
        # Fraud bursts skew toward late night / early morning
        b_hour = int(rng.choice(np.arange(24), p=burst_hour_probs))
        base_sec = (b_day - 1) * 86400 + b_hour * 3600 + int(rng.integers(0, 3600))

        ring_device = str(rng.choice(fraud_devices))
        ring_ip = str(rng.choice(fraud_subnets))
        # Mix of compromised existing shopper (ATO) and fresh synthetic accounts
        is_ato = bool(rng.random() < 0.45)
        ato_shopper = int(rng.integers(0, n_shoppers)) if is_ato else -1

        for k in range(burst_size):
            # Rapid 3 to 45 minute spacing within burst
            tx_sec = min(n_days * 86400 - 1, base_sec + k * int(rng.integers(180, 2700)))
            s_idx = ato_shopper if is_ato else int(rng.integers(0, n_shoppers))
            cat = str(
                rng.choice(
                    ("electronics", "digital_gift_cards", "sneakers_streetwear", "jewelry", "apparel"),
                    p=[0.30, 0.25, 0.20, 0.17, 0.08] if in_drift else [0.28, 0.30, 0.22, 0.12, 0.08],
                )
            )
            m_idx = int(rng.choice(cat_to_merchants[cat]))
            amt = float(np.round(np.clip(rng.lognormal(_CAT_AMT_MU[cat] + 0.35, 0.38), 75.0, 1500.0), 2))
            bill_z = int(shopper_zip_idx[s_idx])
            # Drift: slightly more local mule drops in Days 71-90
            if in_drift and rng.random() < 0.35:
                ship_z = bill_z
            else:
                ship_z = int(rng.integers(0, n_zips))
            dist = float(
                np.round(
                    0.0
                    if bill_z == ship_z
                    else _haversine_km(zip_lat[bill_z], zip_lon[bill_z], zip_lat[ship_z], zip_lon[ship_z]),
                    1,
                )
            )
            acct_age = (
                float(max(0.0, (tx_sec / 86400.0) - min(signup_offset_days[s_idx], tx_sec / 86400.0)))
                if is_ato
                else float(np.round(rng.uniform(0.0, 4.5), 2))
            )
            email_dom = (
                str(rng.choice(("gmail.com", "outlook.com", "temp-mail.io"), p=[0.45, 0.25, 0.30]))
                if in_drift
                else str(rng.choice(("temp-mail.io", "proton.me", "gmail.com"), p=[0.50, 0.20, 0.30]))
            )
            card_t = str(rng.choice(("prepaid", "debit", "credit"), p=[0.62, 0.28, 0.10]))
            avs = int(rng.random() < (0.45 if in_drift else 0.35))
            cvv = int(rng.random() < 0.72)
            # ~88% of ring transactions are confirmed fraud
            y_burst = int(rng.random() < 0.88)

            burst_records.append(
                {
                    "shopper_id": shopper_ids[s_idx],
                    "merchant_id": merchant_ids[m_idx],
                    "offset_sec": tx_sec,
                    "order_amount_usd": amt,
                    "installment_plan": str(rng.choice(_INSTALLMENT_PLANS, p=[0.90, 0.06, 0.04])),
                    "merchant_category": cat,
                    "card_type": card_t,
                    "device_id": ring_device,
                    "ip_subnet": ring_ip,
                    "billing_zip": zip_codes[bill_z],
                    "shipping_zip": zip_codes[ship_z],
                    "shipping_billing_dist_km": dist,
                    "email_domain": email_dom,
                    "account_age_days": round(acct_age, 2),
                    "avs_match": avs,
                    "cvv_match": cvv,
                    "is_fraud": y_burst,
                }
            )
        created_burst += burst_size

    # ------------------------------------------------------------------
    # 7. Combine, strictly sort chronologically, assign deterministic IDs
    # ------------------------------------------------------------------
    org_df = pd.DataFrame(
        {
            "shopper_id": shopper_ids[org_shopper_idx],
            "merchant_id": merchant_ids[org_merchant_idx],
            "offset_sec": org_offset_sec,
            "order_amount_usd": org_amount,
            "installment_plan": org_plan,
            "merchant_category": org_cat,
            "card_type": org_card,
            "device_id": org_device,
            "ip_subnet": org_ip,
            "billing_zip": zip_codes[org_bill_zip_idx],
            "shipping_zip": zip_codes[org_ship_zip_idx],
            "shipping_billing_dist_km": org_dist_km,
            "email_domain": org_email,
            "account_age_days": np.round(org_account_age, 2),
            "avs_match": org_avs,
            "cvv_match": org_cvv,
            "is_fraud": org_is_fraud,
        }
    )
    burst_df = pd.DataFrame(burst_records)
    df = pd.concat([org_df, burst_df], ignore_index=True)

    # Sort stably by offset_sec, then shopper_id/order_amount for determinism
    df = df.sort_values(
        by=["offset_sec", "shopper_id", "merchant_id", "order_amount_usd"],
        kind="mergesort",
    ).reset_index(drop=True)

    # Assign strictly increasing timestamps (millisecond tie-break prevents duplicate timestamps)
    offsets = df["offset_sec"].to_numpy(dtype=np.int64) * 1000
    for i in range(1, len(offsets)):
        if offsets[i] <= offsets[i - 1]:
            offsets[i] = offsets[i - 1] + 1
    df["event_ts"] = start_ts + pd.to_timedelta(offsets, unit="ms")
    df["tx_id"] = [f"TX_{i:06d}" for i in range(1, len(df) + 1)]

    df = df.loc[:, list(SCHEMA_COLUMNS)]
    return df


def assign_chronological_splits(
    df: pd.DataFrame,
    split_cfg: SplitConfig | None = None,
) -> pd.Series:
    """Assign each row to 'train', 'val', or 'test' strictly by `event_ts`."""
    splits = split_cfg or SplitConfig()
    start_ts = pd.Timestamp(splits.start_date)
    train_cutoff = start_ts + pd.Timedelta(days=splits.train_end_day)
    val_cutoff = start_ts + pd.Timedelta(days=splits.val_end_day)

    ts = pd.to_datetime(df["event_ts"])
    labels = np.where(
        ts < train_cutoff,
        "train",
        np.where(ts < val_cutoff, "val", "test"),
    )
    return pd.Series(labels, index=df.index, name="split")
