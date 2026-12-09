"""Pengujian validasi skema, label, checksum kanonis, missing values, dan identifier."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import EXPECTED_CANONICAL_LF_SHA256, IDENTIFIER_COL, RAW_DATA_PATH, SEED, TARGET_COL
from src.data_loader import REQUIRED_COLUMNS, load_raw_dataset, split_dataset


def test_raw_dataset_exists_and_columns_valid() -> None:
    assert RAW_DATA_PATH.exists(), f"Dataset mentah tidak ditemukan di {RAW_DATA_PATH}"
    df_work, _, raw_sha, canonical_sha = load_raw_dataset(
        RAW_DATA_PATH, allow_download=False, verify_checksum=True
    )
    assert len(raw_sha) == 64
    assert canonical_sha == EXPECTED_CANONICAL_LF_SHA256
    assert df_work.shape == (7043, 21)
    for col in REQUIRED_COLUMNS:
        assert col in df_work.columns


def test_checksum_validation_rejects_tampered_file(tmp_path: Path) -> None:
    tampered = tmp_path / "tampered.csv"
    raw_bytes = RAW_DATA_PATH.read_bytes()
    tampered.write_bytes(raw_bytes + b"\nTAMPERED_ROW")

    with pytest.raises(ValueError, match="Validasi checksum SHA-256 kanonis"):
        load_raw_dataset(tampered, allow_download=False, verify_checksum=True)


def test_canonical_lf_checksum_handles_crlf_and_lf(tmp_path: Path) -> None:
    raw_bytes = RAW_DATA_PATH.read_bytes()
    lf_bytes = raw_bytes.replace(b"\r\n", b"\n")
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")

    lf_file = tmp_path / "telco_lf.csv"
    crlf_file = tmp_path / "telco_crlf.csv"
    lf_file.write_bytes(lf_bytes)
    crlf_file.write_bytes(crlf_bytes)

    _, _, raw_lf, can_lf = load_raw_dataset(lf_file, allow_download=False, verify_checksum=True)
    _, _, raw_crlf, can_crlf = load_raw_dataset(crlf_file, allow_download=False, verify_checksum=True)

    assert can_lf == EXPECTED_CANONICAL_LF_SHA256
    assert can_crlf == EXPECTED_CANONICAL_LF_SHA256
    assert raw_lf != raw_crlf  # hash mentah berbeda karena CRLF vs LF, namun hash kanonis sama


def test_missing_values_and_valid_target_labels() -> None:
    df_work, _, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False, verify_checksum=True)
    assert int(df_work["TotalCharges"].isna().sum()) == 11
    assert df_work.loc[df_work["TotalCharges"].isna(), "tenure"].eq(0).all()
    assert set(df_work[TARGET_COL].unique()) == {"Yes", "No"}
    assert pd.api.types.is_numeric_dtype(df_work["TotalCharges"])


def test_identifier_excluded_from_model_features() -> None:
    df_work, _, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False, verify_checksum=True)
    X, y, X_dev, X_test_final, y_dev, y_test_final = split_dataset(df_work, seed=SEED)
    assert IDENTIFIER_COL not in X.columns
    assert TARGET_COL not in X.columns
    assert IDENTIFIER_COL not in X_dev.columns
    assert IDENTIFIER_COL not in X_test_final.columns
    assert len(X_dev) + len(X_test_final) == len(df_work)
    assert set(y.unique()) == {0, 1}
    assert set(y_dev.unique()) == {0, 1}
    assert set(y_test_final.unique()) == {0, 1}


def test_split_dataset_rejects_missing_target() -> None:
    df_work, _, _, _ = load_raw_dataset(RAW_DATA_PATH, allow_download=False, verify_checksum=True)
    df_bad = df_work.copy()
    df_bad.loc[0, TARGET_COL] = None
    with pytest.raises(ValueError, match="nilai kosong"):
        split_dataset(df_bad, seed=SEED)


def test_atomic_download_cleans_up_part_file_on_checksum_failure(tmp_path: Path) -> None:
    bad_source = tmp_path / "bad_remote.csv"
    bad_source.write_text("col1,col2\n1,2\n", encoding="utf-8")
    target = tmp_path / "downloaded.csv"

    with pytest.raises(ValueError, match="Validasi checksum SHA-256 kanonis"):
        load_raw_dataset(
            raw_path=target,
            allow_download=True,
            verify_checksum=True,
            download_url=bad_source.as_uri(),
        )
    assert not target.exists(), "Berkas rusak tidak boleh tertulis ke path target final!"
    assert not target.with_suffix(".csv.part").exists(), "Berkas sementara .part harus dibersihkan!"
