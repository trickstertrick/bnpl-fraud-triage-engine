"""Strictly leakage-free past-only (t < event_ts) chronological feature engineering.

Every historical velocity, spend, entity-reuse, and baseline ratio feature for
transaction `i` is computed exclusively from transactions `j` satisfying
`event_ts[j] < event_ts[i]`. Simultaneous or future events are never visible.
"""

from __future__ import annotations

from collections import defaultdict, deque
import math

import numpy as np
import pandas as pd

NUMERIC_FEATURES: tuple[str, ...] = (
    "order_amount_usd",
    "log_order_amount",
    "shipping_billing_dist_km",
    "log_ship_bill_dist",
    "zip_mismatch",
    "account_age_days",
    "log_account_age",
    "avs_match",
    "cvv_match",
    "avs_or_cvv_fail",
    "is_disposable_email",
    "is_edu_email",
    "tx_count_1h",
    "tx_count_24h",
    "spend_24h_usd",
    "log_spend_24h",
    "distinct_merchants_7d",
    "shopper_tx_count_30d",
    "is_first_shopper_tx",
    "amount_ratio_vs_prior_median",
    "device_prior_tx_count_7d",
    "device_prior_distinct_shoppers_7d",
    "device_tx_count_24h",
    "ip_prior_distinct_shoppers_7d",
    "shopper_card_prior_tx_count_30d",
    "merchant_prior_tx_count_24h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_night_tx",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "merchant_category",
    "card_type",
    "installment_plan",
    "email_domain",
)

ALL_MODEL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

_ONE_HOUR_NS = int(3600 * 1e9)
_ONE_DAY_NS = int(86400 * 1e9)
_SEVEN_DAYS_NS = int(7 * 86400 * 1e9)
_THIRTY_DAYS_NS = int(30 * 86400 * 1e9)


def _median_sorted(values: list[float]) -> float:
    """Compute exact median of a non-empty list of floats."""
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def build_point_in_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly past-only (`t < event_ts`) features aligned to `df.index`.

    If `df` is not already sorted by `event_ts`, it is processed in chronological
    order internally and re-aligned to the caller's original index so future rows
    can never leak into earlier rows regardless of input ordering.
    """
    if df.empty:
        return pd.DataFrame(index=df.index, columns=list(ALL_MODEL_FEATURES))

    orig_index = df.index
    work = df.copy()
    work["_orig_pos"] = np.arange(len(work))
    work["_ts_dt"] = pd.to_datetime(work["event_ts"])
    work = work.sort_values(by=["_ts_dt", "_orig_pos"], kind="mergesort")

    n = len(work)
    ts_ns = work["_ts_dt"].astype("int64").to_numpy()
    shoppers = work["shopper_id"].to_numpy()
    merchants = work["merchant_id"].to_numpy()
    devices = work["device_id"].to_numpy()
    ips = work["ip_subnet"].to_numpy()
    cards = work["card_type"].to_numpy()
    amounts = work["order_amount_usd"].to_numpy(dtype=float)

    # Pre-allocated output arrays in sorted order
    tx_count_1h = np.zeros(n, dtype=np.float64)
    tx_count_24h = np.zeros(n, dtype=np.float64)
    spend_24h_usd = np.zeros(n, dtype=np.float64)
    distinct_merchants_7d = np.zeros(n, dtype=np.float64)
    shopper_tx_count_30d = np.zeros(n, dtype=np.float64)
    is_first_shopper_tx = np.zeros(n, dtype=np.float64)
    amount_ratio_vs_prior_median = np.ones(n, dtype=np.float64)

    device_prior_tx_count_7d = np.zeros(n, dtype=np.float64)
    device_prior_distinct_shoppers_7d = np.zeros(n, dtype=np.float64)
    device_tx_count_24h = np.zeros(n, dtype=np.float64)
    ip_prior_distinct_shoppers_7d = np.zeros(n, dtype=np.float64)
    shopper_card_prior_tx_count_30d = np.zeros(n, dtype=np.float64)
    merchant_prior_tx_count_24h = np.zeros(n, dtype=np.float64)

    # Stateful past-only rolling structures (bounded TTL windows prevent cumulative drift)
    shopper_1h: dict[object, deque[int]] = defaultdict(deque)
    shopper_24h: dict[object, deque[tuple[int, float]]] = defaultdict(deque)
    shopper_24h_spend: dict[object, float] = defaultdict(float)
    shopper_7d_mch: dict[object, deque[tuple[int, object]]] = defaultdict(deque)
    shopper_7d_mch_counts: dict[object, dict[object, int]] = defaultdict(lambda: defaultdict(int))
    shopper_30d_amts: dict[object, deque[tuple[int, float]]] = defaultdict(deque)

    device_7d_shp: dict[object, deque[tuple[int, object]]] = defaultdict(deque)
    device_7d_shp_counts: dict[object, dict[object, int]] = defaultdict(lambda: defaultdict(int))
    device_24h: dict[object, deque[int]] = defaultdict(deque)

    ip_7d_shp: dict[object, deque[tuple[int, object]]] = defaultdict(deque)
    ip_7d_shp_counts: dict[object, dict[object, int]] = defaultdict(lambda: defaultdict(int))

    shopper_card_30d: dict[tuple[object, object], deque[int]] = defaultdict(deque)
    merchant_24h: dict[object, deque[int]] = defaultdict(deque)

    # Batch equal timestamps so even simultaneous transactions cannot see each other
    i = 0
    while i < n:
        cur_ts = int(ts_ns[i])
        j = i + 1
        while j < n and int(ts_ns[j]) == cur_ts:
            j += 1

        cutoff_1h = cur_ts - _ONE_HOUR_NS
        cutoff_24h = cur_ts - _ONE_DAY_NS
        cutoff_7d = cur_ts - _SEVEN_DAYS_NS
        cutoff_30d = cur_ts - _THIRTY_DAYS_NS

        # Phase 1: Query strictly past state (all entries have t < cur_ts)
        for k in range(i, j):
            shp = shoppers[k]
            mch = merchants[k]
            dev = devices[k]
            ip = ips[k]
            crd = cards[k]
            amt = amounts[k]

            # Shopper 1h velocity
            dq1 = shopper_1h[shp]
            while dq1 and dq1[0] <= cutoff_1h:
                dq1.popleft()
            tx_count_1h[k] = float(len(dq1))

            # Shopper 24h velocity & spend
            dq24 = shopper_24h[shp]
            while dq24 and dq24[0][0] <= cutoff_24h:
                _, old_amt = dq24.popleft()
                shopper_24h_spend[shp] -= old_amt
            if not dq24:
                shopper_24h_spend[shp] = 0.0
            tx_count_24h[k] = float(len(dq24))
            spend_24h_usd[k] = max(0.0, shopper_24h_spend[shp])

            # Shopper 7d distinct merchants
            dq7 = shopper_7d_mch[shp]
            mch_cnts = shopper_7d_mch_counts[shp]
            while dq7 and dq7[0][0] <= cutoff_7d:
                _, old_mch = dq7.popleft()
                mch_cnts[old_mch] -= 1
                if mch_cnts[old_mch] <= 0:
                    del mch_cnts[old_mch]
            distinct_merchants_7d[k] = float(len(mch_cnts))

            # Shopper 30d prior history & median ratio
            dq30 = shopper_30d_amts[shp]
            while dq30 and dq30[0][0] <= cutoff_30d:
                dq30.popleft()
            prior_cnt = len(dq30)
            shopper_tx_count_30d[k] = float(prior_cnt)
            if prior_cnt == 0:
                is_first_shopper_tx[k] = 1.0
                amount_ratio_vs_prior_median[k] = 1.0
            else:
                is_first_shopper_tx[k] = 0.0
                med = _median_sorted([a for _, a in dq30])
                amount_ratio_vs_prior_median[k] = amt / max(med, 1.0)

            # Device 7d prior reuse & 24h velocity
            dq_dev7 = device_7d_shp[dev]
            dev_cnts = device_7d_shp_counts[dev]
            while dq_dev7 and dq_dev7[0][0] <= cutoff_7d:
                _, old_shp = dq_dev7.popleft()
                dev_cnts[old_shp] -= 1
                if dev_cnts[old_shp] <= 0:
                    del dev_cnts[old_shp]
            device_prior_tx_count_7d[k] = float(len(dq_dev7))
            device_prior_distinct_shoppers_7d[k] = float(len(dev_cnts))

            dq_dev = device_24h[dev]
            while dq_dev and dq_dev[0] <= cutoff_24h:
                dq_dev.popleft()
            device_tx_count_24h[k] = float(len(dq_dev))

            # IP 7d distinct shoppers
            dq_ip = ip_7d_shp[ip]
            ip_cnts = ip_7d_shp_counts[ip]
            while dq_ip and dq_ip[0][0] <= cutoff_7d:
                _, old_shp = dq_ip.popleft()
                ip_cnts[old_shp] -= 1
                if ip_cnts[old_shp] <= 0:
                    del ip_cnts[old_shp]
            ip_prior_distinct_shoppers_7d[k] = float(len(ip_cnts))

            # Card reuse for shopper (30d bounded)
            dq_sc = shopper_card_30d[(shp, crd)]
            while dq_sc and dq_sc[0] <= cutoff_30d:
                dq_sc.popleft()
            shopper_card_prior_tx_count_30d[k] = float(len(dq_sc))

            # Merchant 24h traffic
            dq_mch = merchant_24h[mch]
            while dq_mch and dq_mch[0] <= cutoff_24h:
                dq_mch.popleft()
            merchant_prior_tx_count_24h[k] = float(len(dq_mch))

        # Phase 2: Commit batch at cur_ts into historical state for strictly later rows
        for k in range(i, j):
            shp = shoppers[k]
            mch = merchants[k]
            dev = devices[k]
            ip = ips[k]
            crd = cards[k]
            amt = amounts[k]

            shopper_1h[shp].append(cur_ts)
            shopper_24h[shp].append((cur_ts, amt))
            shopper_24h_spend[shp] += amt
            shopper_7d_mch[shp].append((cur_ts, mch))
            shopper_7d_mch_counts[shp][mch] += 1
            shopper_30d_amts[shp].append((cur_ts, amt))

            device_7d_shp[dev].append((cur_ts, shp))
            device_7d_shp_counts[dev][shp] += 1
            device_24h[dev].append(cur_ts)

            ip_7d_shp[ip].append((cur_ts, shp))
            ip_7d_shp_counts[ip][shp] += 1

            shopper_card_30d[(shp, crd)].append(cur_ts)
            merchant_24h[mch].append(cur_ts)

        i = j

    # Static / transaction-intrinsic & cyclical time features
    dt_series = work["_ts_dt"]
    hour_float = (
        dt_series.dt.hour.to_numpy(dtype=float)
        + dt_series.dt.minute.to_numpy(dtype=float) / 60.0
    )
    dow = dt_series.dt.dayofweek.to_numpy(dtype=float)

    feat_sorted = pd.DataFrame(
        {
            "order_amount_usd": amounts,
            "log_order_amount": np.log1p(np.maximum(amounts, 0.0)),
            "shipping_billing_dist_km": work["shipping_billing_dist_km"].to_numpy(dtype=float),
            "log_ship_bill_dist": np.log1p(
                np.maximum(work["shipping_billing_dist_km"].to_numpy(dtype=float), 0.0)
            ),
            "zip_mismatch": (
                work["billing_zip"].to_numpy() != work["shipping_zip"].to_numpy()
            ).astype(np.float64),
            "account_age_days": work["account_age_days"].to_numpy(dtype=float),
            "log_account_age": np.log1p(
                np.maximum(work["account_age_days"].to_numpy(dtype=float), 0.0)
            ),
            "avs_match": work["avs_match"].to_numpy(dtype=np.float64),
            "cvv_match": work["cvv_match"].to_numpy(dtype=np.float64),
            "avs_or_cvv_fail": (
                1.0
                - (
                    (work["avs_match"].to_numpy(dtype=int) == 1)
                    & (work["cvv_match"].to_numpy(dtype=int) == 1)
                ).astype(np.float64)
            ),
            "is_disposable_email": (
                work["email_domain"].to_numpy() == "temp-mail.io"
            ).astype(np.float64),
            "is_edu_email": (
                work["email_domain"].to_numpy() == "edu_campus.edu"
            ).astype(np.float64),
            "tx_count_1h": tx_count_1h,
            "tx_count_24h": tx_count_24h,
            "spend_24h_usd": spend_24h_usd,
            "log_spend_24h": np.log1p(spend_24h_usd),
            "distinct_merchants_7d": distinct_merchants_7d,
            "shopper_tx_count_30d": shopper_tx_count_30d,
            "is_first_shopper_tx": is_first_shopper_tx,
            "amount_ratio_vs_prior_median": amount_ratio_vs_prior_median,
            "device_prior_tx_count_7d": device_prior_tx_count_7d,
            "device_prior_distinct_shoppers_7d": device_prior_distinct_shoppers_7d,
            "device_tx_count_24h": device_tx_count_24h,
            "ip_prior_distinct_shoppers_7d": ip_prior_distinct_shoppers_7d,
            "shopper_card_prior_tx_count_30d": shopper_card_prior_tx_count_30d,
            "merchant_prior_tx_count_24h": merchant_prior_tx_count_24h,
            "hour_sin": np.sin(2.0 * math.pi * hour_float / 24.0),
            "hour_cos": np.cos(2.0 * math.pi * hour_float / 24.0),
            "dow_sin": np.sin(2.0 * math.pi * dow / 7.0),
            "dow_cos": np.cos(2.0 * math.pi * dow / 7.0),
            "is_night_tx": ((hour_float >= 0.0) & (hour_float < 6.0)).astype(np.float64),
            "merchant_category": work["merchant_category"].to_numpy(),
            "card_type": work["card_type"].to_numpy(),
            "installment_plan": work["installment_plan"].to_numpy(),
            "email_domain": work["email_domain"].to_numpy(),
            "_orig_pos": work["_orig_pos"].to_numpy(),
        }
    )

    feat_aligned = (
        feat_sorted.sort_values(by="_orig_pos", kind="mergesort")
        .drop(columns=["_orig_pos"])
        .reset_index(drop=True)
    )
    feat_aligned.index = orig_index
    return feat_aligned.loc[:, list(ALL_MODEL_FEATURES)]
