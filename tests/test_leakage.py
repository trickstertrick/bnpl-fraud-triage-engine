"""Strict temporal ordering and zero future-leakage verification tests."""

from __future__ import annotations

import pandas as pd

from bnpl_triage.config import SEED, DataConfig, SplitConfig
from bnpl_triage.data_generator import assign_chronological_splits, generate_bnpl_transactions
from bnpl_triage.features import ALL_MODEL_FEATURES, build_point_in_time_features


def test_chronological_splits_strictly_ordered() -> None:
    cfg = DataConfig(seed=SEED, n_transactions=6_000, n_shoppers=1_500, n_merchants=50)
    splits_cfg = SplitConfig()
    df = generate_bnpl_transactions(data_cfg=cfg, split_cfg=splits_cfg)
    splits = assign_chronological_splits(df, split_cfg=splits_cfg)

    train_ts = df.loc[splits == "train", "event_ts"]
    val_ts = df.loc[splits == "val", "event_ts"]
    test_ts = df.loc[splits == "test", "event_ts"]

    assert len(train_ts) > 0 and len(val_ts) > 0 and len(test_ts) > 0
    assert train_ts.max() < val_ts.min()
    assert val_ts.max() < test_ts.min()


def test_mutating_future_rows_does_not_change_past_features() -> None:
    cfg = DataConfig(seed=SEED, n_transactions=2_000, n_shoppers=400, n_merchants=30)
    df = generate_bnpl_transactions(data_cfg=cfg)
    cutoff_idx = 1_000

    feats_orig = build_point_in_time_features(df)

    # Aggressively corrupt every row strictly after cutoff_idx
    df_mut = df.copy()
    future_slice = df_mut.index >= cutoff_idx
    df_mut.loc[future_slice, "order_amount_usd"] = 99_999.99
    df_mut.loc[future_slice, "shopper_id"] = df.loc[0, "shopper_id"]
    df_mut.loc[future_slice, "device_id"] = df.loc[0, "device_id"]
    df_mut.loc[future_slice, "ip_subnet"] = df.loc[0, "ip_subnet"]
    df_mut.loc[future_slice, "merchant_id"] = df.loc[0, "merchant_id"]
    df_mut.loc[future_slice, "is_fraud"] = 1

    feats_mut = build_point_in_time_features(df_mut)

    # All strictly earlier rows must be bit-exact identical
    pd.testing.assert_frame_equal(
        feats_orig.iloc[:cutoff_idx],
        feats_mut.iloc[:cutoff_idx],
        check_exact=True,
    )


def test_simultaneous_timestamps_do_not_leak_across_each_other() -> None:
    ts = pd.Timestamp("2026-02-01 12:00:00")
    row = {
        "tx_id": "TX_1",
        "shopper_id": "SHP_00001",
        "merchant_id": "MCH_001",
        "event_ts": ts,
        "order_amount_usd": 200.0,
        "installment_plan": "pay_in_4",
        "merchant_category": "electronics",
        "card_type": "debit",
        "device_id": "DEV_00001",
        "ip_subnet": "10.0.0.0/24",
        "billing_zip": "10001",
        "shipping_zip": "10001",
        "shipping_billing_dist_km": 0.0,
        "email_domain": "gmail.com",
        "account_age_days": 30.0,
        "avs_match": 1,
        "cvv_match": 1,
        "is_fraud": 0,
    }
    row2 = dict(row, tx_id="TX_2", order_amount_usd=500.0)
    row3 = dict(row, tx_id="TX_3", event_ts=ts + pd.Timedelta(minutes=10), order_amount_usd=300.0)

    df = pd.DataFrame([row, row2, row3])
    feats = build_point_in_time_features(df)

    # Both simultaneous events at `ts` must see zero prior history
    assert feats.loc[0, "tx_count_1h"] == 0.0
    assert feats.loc[1, "tx_count_1h"] == 0.0
    assert feats.loc[0, "device_prior_tx_count_7d"] == 0.0
    assert feats.loc[1, "device_prior_tx_count_7d"] == 0.0

    # Strictly later event at ts + 10m sees both prior transactions
    assert feats.loc[2, "tx_count_1h"] == 2.0
    assert feats.loc[2, "spend_24h_usd"] == 700.0
    assert feats.loc[2, "device_prior_tx_count_7d"] == 2.0


def test_target_not_in_model_features() -> None:
    assert "is_fraud" not in ALL_MODEL_FEATURES
    assert "tx_id" not in ALL_MODEL_FEATURES
    assert "event_ts" not in ALL_MODEL_FEATURES
