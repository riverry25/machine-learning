"""Pengujian preprocessor anti-leakage, penanganan missing value, dan kategori tak dikenal."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from src.config import RAW_DATA_PATH, SEED
from src.data_loader import load_raw_dataset, split_dataset
from src.preprocessing import build_preprocessor


def test_preprocessor_is_unfitted_before_split_and_handles_missing_and_unseen() -> None:
    df_work, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False)
    _, _, X_dev, X_test_final, _, _ = split_dataset(df_work, seed=SEED)

    prep = build_preprocessor(numeric_impute_strategy="median")
    try:
        check_is_fitted(prep)
        fitted_before = True
    except NotFittedError:
        fitted_before = False
    assert not fitted_before, "Preprocessor tidak boleh sudah di-fit sebelum split!"

    # Fit hanya pada X_dev
    X_dev_trans = prep.fit_transform(X_dev)
    assert X_dev_trans.shape[0] == len(X_dev)
    assert not np.isnan(X_dev_trans).any()

    # Uji kategori tak dikenal + missing value pada sampel baru
    sample = X_test_final.iloc[:3].copy()
    sample.iloc[0, sample.columns.get_loc("Contract")] = "Quarterly_Unseen_Category"
    sample.iloc[1, sample.columns.get_loc("TotalCharges")] = np.nan
    sample_trans = prep.transform(sample)
    assert sample_trans.shape == (3, X_dev_trans.shape[1])
    assert not np.isnan(sample_trans).any()
