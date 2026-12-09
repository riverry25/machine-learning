"""Pengujian validasi skema, label, missing values, dan penghapusan identifier."""

from __future__ import annotations

import pandas as pd

from src.config import IDENTIFIER_COL, RAW_DATA_PATH, SEED, TARGET_COL
from src.data_loader import REQUIRED_COLUMNS, load_raw_dataset, split_dataset


def test_raw_dataset_exists_and_columns_valid() -> None:
    assert RAW_DATA_PATH.exists(), f"Dataset mentah tidak ditemukan di {RAW_DATA_PATH}"
    df_work, _, sha256_hash = load_raw_dataset(RAW_DATA_PATH, allow_download=False)
    assert len(sha256_hash) == 64
    assert df_work.shape == (7043, 21)
    for col in REQUIRED_COLUMNS:
        assert col in df_work.columns


def test_missing_values_and_valid_target_labels() -> None:
    df_work, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False)
    assert int(df_work["TotalCharges"].isna().sum()) == 11
    assert df_work.loc[df_work["TotalCharges"].isna(), "tenure"].eq(0).all()
    assert set(df_work[TARGET_COL].unique()) == {"Yes", "No"}
    assert pd.api.types.is_numeric_dtype(df_work["TotalCharges"])


def test_identifier_excluded_from_model_features() -> None:
    df_work, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False)
    X, y, X_dev, X_test_final, y_dev, y_test_final = split_dataset(df_work, seed=SEED)
    assert IDENTIFIER_COL not in X.columns
    assert TARGET_COL not in X.columns
    assert IDENTIFIER_COL not in X_dev.columns
    assert IDENTIFIER_COL not in X_test_final.columns
    assert len(X_dev) + len(X_test_final) == len(df_work)
    assert set(y.unique()) == {0, 1}
    assert set(y_dev.unique()) == {0, 1}
    assert set(y_test_final.unique()) == {0, 1}
