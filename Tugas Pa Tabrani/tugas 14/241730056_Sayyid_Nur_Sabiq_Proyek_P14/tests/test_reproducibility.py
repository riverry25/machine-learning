"""Pengujian reproduksibilitas path relatif, determinisme split, dan keutuhan keluaran."""

from __future__ import annotations

import pandas as pd

from src.config import (
    FIGURES_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    SEED,
    TABLES_DIR,
    ensure_output_directories,
)
from src.data_loader import load_raw_dataset, split_dataset


def test_relative_paths_and_directories_valid() -> None:
    assert PROJECT_ROOT.is_dir()
    assert RAW_DATA_PATH.is_relative_to(PROJECT_ROOT)
    ensure_output_directories()
    for directory in (TABLES_DIR, FIGURES_DIR, MODELS_DIR, PREDICTIONS_DIR):
        assert directory.exists() and directory.is_dir()


def test_split_determinism_same_seed() -> None:
    df_work, _, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False, verify_checksum=True)
    _, _, X_dev_1, X_test_1, y_dev_1, y_test_1 = split_dataset(df_work, seed=SEED)
    _, _, X_dev_2, X_test_2, y_dev_2, y_test_2 = split_dataset(df_work, seed=SEED)

    pd.testing.assert_frame_equal(X_dev_1, X_dev_2)
    pd.testing.assert_frame_equal(X_test_1, X_test_2)
    pd.testing.assert_series_equal(y_dev_1, y_dev_2)
    pd.testing.assert_series_equal(y_test_1, y_test_2)


def test_package_submission_script_excludes_raw_csv(tmp_path) -> None:
    from scripts.package_submission import build_submission_zip, verify_submission_zip

    out_zip = tmp_path / "test_submission.zip"
    build_submission_zip(project_root=PROJECT_ROOT, output_zip=out_zip, clean_caches=False)
    summary = verify_submission_zip(out_zip, expected_root=PROJECT_ROOT.name)
    assert summary["raw_csv_excluded"] is True
    assert summary["testzip_ok"] is True
    assert int(summary["entry_count"]) > 20
