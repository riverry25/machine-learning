"""Pengujian integritas Pipeline model, fit/predict, dan eksekusi langsung Nested CV."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.churn_pipeline import build_model_specs, build_pipeline_for_spec
from src.config import OUTER_FOLDS, RAW_DATA_PATH, SEED
from src.data_loader import load_raw_dataset, split_dataset
from src.nested_cv import run_nested_cross_validation


def test_all_pipelines_fit_and_predict_valid_probabilities() -> None:
    df_work, _, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False, verify_checksum=True)
    _, _, X_dev, X_test_final, y_dev, _ = split_dataset(df_work, seed=SEED)

    X_sub = X_dev.iloc[:400]
    y_sub = y_dev.iloc[:400]

    for spec in build_model_specs(seed=SEED):
        pipe = build_pipeline_for_spec(spec)
        pipe.fit(X_sub, y_sub)
        probs = pipe.predict_proba(X_test_final.iloc[:50])[:, 1]
        assert probs.shape == (50,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_outer_cv_folds_disjoint_and_consistent() -> None:
    df_work, _, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False, verify_checksum=True)
    _, _, X_dev, _, y_dev, _ = split_dataset(df_work, seed=SEED)

    cv_a = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    cv_b = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)

    splits_a = list(cv_a.split(X_dev, y_dev))
    splits_b = list(cv_b.split(X_dev, y_dev))
    assert len(splits_a) == OUTER_FOLDS

    seen_val: list[int] = []
    for (tr_a, va_a), (tr_b, va_b) in zip(splits_a, splits_b):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(va_a, va_b)
        assert set(tr_a).isdisjoint(set(va_a))
        seen_val.extend(va_a.tolist())
    assert sorted(seen_val) == list(range(len(X_dev)))


def test_run_nested_cross_validation_end_to_end_mini_dataset() -> None:
    """Menguji fungsi run_nested_cross_validation() secara langsung pada subset mini berstrata."""
    df_work, _, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False, verify_checksum=True)
    _, _, X_dev, _, y_dev, _ = split_dataset(df_work, seed=SEED)

    X_mini, _, y_mini, _ = train_test_split(
        X_dev, y_dev, train_size=240, random_state=SEED, stratify=y_dev
    )

    out = run_nested_cross_validation(
        X_dev=X_mini,
        y_dev=y_mini,
        seed=SEED,
        outer_splits=3,
        inner_splits=2,
        threshold_cal_fraction=0.20,
        model_keys=["dummy", "logreg", "dt"],
    )

    # 3 model x 3 outer fold = 9 baris per-fold
    assert len(out.summary_df) == 3
    assert len(out.per_fold_df) == 9
    assert "Total Selection/Training Time (s/fold)" in out.summary_df.columns
    assert "Single Best Fit Time (s/fold)" in out.summary_df.columns
    assert "Average Precision (AP) Mean" in out.summary_df.columns

    # Pastikan audit disjointness & kesamaan model kalibrasi vs evaluasi terverifikasi
    assert len(out.fold_split_audit) == 3
    for audit in out.fold_split_audit:
        assert audit["disjoint_verified"] is True
        assert audit["eval_uses_same_model_as_threshold_cal"] is True
        assert audit["n_inner_tune"] + audit["n_threshold_cal"] == audit["n_outer_train"]
        assert audit["n_outer_train"] + audit["n_outer_val"] == len(X_mini)

    for key in ("dummy", "logreg", "dt"):
        probs = out.oof_probs_by_model[key]
        thrs = out.oof_selected_thresholds_by_model[key]
        assert probs.shape == (len(X_mini),)
        assert thrs.shape == (len(X_mini),)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.all((thrs >= 0.0) & (thrs <= 1.0))
