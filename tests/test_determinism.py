"""Determinism and schema integrity tests for data generation and features."""

from __future__ import annotations

import pandas as pd

from bnpl_triage.config import SEED, DataConfig, SplitConfig
from bnpl_triage.data_generator import SCHEMA_COLUMNS, generate_bnpl_transactions
from bnpl_triage.features import build_point_in_time_features


def test_data_generator_bit_exact_determinism() -> None:
    cfg = DataConfig(seed=SEED, n_transactions=4_000, n_shoppers=1_200, n_merchants=40)
    splits = SplitConfig()

    df1 = generate_bnpl_transactions(data_cfg=cfg, split_cfg=splits)
    df2 = generate_bnpl_transactions(data_cfg=cfg, split_cfg=splits)

    pd.testing.assert_frame_equal(df1, df2, check_exact=True)
    assert tuple(df1.columns) == SCHEMA_COLUMNS
    assert not df1.isna().any().any()
    assert df1["event_ts"].is_monotonic_increasing
    assert df1["event_ts"].is_unique


def test_feature_builder_bit_exact_determinism() -> None:
    cfg = DataConfig(seed=SEED, n_transactions=2_500, n_shoppers=800, n_merchants=30)
    df = generate_bnpl_transactions(data_cfg=cfg)

    f1 = build_point_in_time_features(df)
    f2 = build_point_in_time_features(df)

    pd.testing.assert_frame_equal(f1, f2, check_exact=True)
    assert not f1.isna().any().any()


def test_full_dataset_fraud_rate_in_target_band() -> None:
    df = generate_bnpl_transactions(data_cfg=DataConfig(seed=SEED))
    assert len(df) == 30_000
    fraud_rate = float(df["is_fraud"].mean())
    assert 0.016 <= fraud_rate <= 0.025, f"Unexpected fraud rate: {fraud_rate:.4f}"
