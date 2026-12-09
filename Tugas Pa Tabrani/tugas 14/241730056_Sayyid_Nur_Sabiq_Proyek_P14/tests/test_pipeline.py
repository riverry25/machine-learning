"""Pengujian integritas Pipeline model, fit/predict, dan validitas Nested CV split."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from src.churn_pipeline import build_model_specs, build_pipeline_for_spec
from src.config import OUTER_FOLDS, RAW_DATA_PATH, SEED
from src.data_loader import load_raw_dataset, split_dataset


def test_all_pipelines_fit_and_predict_valid_probabilities() -> None:
    df_work, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False)
    _, _, X_dev, X_test_final, y_dev, _ = split_dataset(df_work, seed=SEED)

    # Gunakan sub-sampel kecil stratified agar test berjalan cepat namun komprehensif
    X_sub = X_dev.iloc[:400]
    y_sub = y_dev.iloc[:400]

    for spec in build_model_specs(seed=SEED):
        pipe = build_pipeline_for_spec(spec)
        pipe.fit(X_sub, y_sub)
        probs = pipe.predict_proba(X_test_final.iloc[:50])[:, 1]
        assert probs.shape == (50,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_outer_cv_folds_disjoint_and_consistent() -> None:
    df_work, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False)
    _, _, X_dev, _, y_dev, _ = split_dataset(df_work, seed=SEED)

    cv_a = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    cv_b = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)

    splits_a = list(cv_a.split(X_dev, y_dev))
    splits_b = list(cv_b.split(X_dev, y_dev))
    assert len(splits_a) == OUTER_FOLDS

    seen_val = []
    for (tr_a, va_a), (tr_b, va_b) in zip(splits_a, splits_b):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)
        assert set(tr_a).isdisjoint(set(va_a))
        seen_val.extend(va_a.tolist())
    assert sorted(seen_val) == list(range(len(X_dev)))
