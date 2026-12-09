"""Modul pemuatan atomik, validasi checksum kanonis, audit kualitas data, dan pembagian dataset."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CAT_COLS,
    EXPECTED_CANONICAL_LF_SHA256,
    IDENTIFIER_COL,
    NUM_COLS,
    RAW_DATA_PATH,
    SEED,
    TARGET_COL,
    TEST_SIZE,
    URL_IBM_GITHUB,
)

REQUIRED_COLUMNS: list[str] = [IDENTIFIER_COL, *NUM_COLS, *CAT_COLS, TARGET_COL]


def compute_sha256(file_path: Path) -> str:
    """Menghitung hash SHA-256 biner mentah dari berkas di disk (sensitif CRLF/LF)."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def compute_canonical_lf_sha256(file_path: Path) -> str:
    """Menghitung hash SHA-256 setelah normalisasi akhir baris CRLF -> LF (lintas OS)."""
    raw_bytes = file_path.read_bytes()
    canonical_bytes = raw_bytes.replace(b"\r\n", b"\n")
    return hashlib.sha256(canonical_bytes).hexdigest().upper()


def validate_dataset_checksum(
    file_path: Path,
    expected_canonical_sha256: str = EXPECTED_CANONICAL_LF_SHA256,
) -> tuple[str, str]:
    """Memvalidasi checksum kanonis (LF) berkas dataset dan mengembalikan (raw_hash, canonical_hash)."""
    raw_sha256 = compute_sha256(file_path)
    canonical_sha256 = compute_canonical_lf_sha256(file_path)
    if canonical_sha256 != expected_canonical_sha256.upper():
        raise ValueError(
            "Validasi checksum SHA-256 kanonis (LF) gagal! "
            f"Diharapkan={expected_canonical_sha256.upper()}, "
            f"Aktual_Kanonis={canonical_sha256}, Aktual_Raw={raw_sha256} ({file_path.name})."
        )
    return raw_sha256, canonical_sha256


def _download_atomically_with_checksum(
    target_path: Path,
    url: str,
    verify_checksum: bool,
    expected_canonical_sha256: str,
) -> tuple[str, str]:
    """Mengunduh berkas ke .part sementara, memvalidasi checksum, lalu atomic replace bila valid."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = target_path.with_suffix(target_path.suffix + ".part")
    try:
        with urllib.request.urlopen(url) as resp:
            part_path.write_bytes(resp.read())

        if verify_checksum:
            raw_sha256, canonical_sha256 = validate_dataset_checksum(
                part_path, expected_canonical_sha256=expected_canonical_sha256
            )
        else:
            raw_sha256 = compute_sha256(part_path)
            canonical_sha256 = compute_canonical_lf_sha256(part_path)

        part_path.replace(target_path)
        return raw_sha256, canonical_sha256
    except Exception:
        part_path.unlink(missing_ok=True)
        raise


def load_raw_dataset(
    raw_path: Path | str = RAW_DATA_PATH,
    allow_download: bool = True,
    verify_checksum: bool = True,
    expected_canonical_sha256: str = EXPECTED_CANONICAL_LF_SHA256,
    download_url: str = URL_IBM_GITHUB,
) -> tuple[pd.DataFrame, str, str, str]:
    """Memuat data mentah read-only dengan unduhan atomik dan validasi checksum kanonis LF."""
    path = Path(raw_path)
    if path.exists():
        source_used = f"local_file ({path.name})"
        if verify_checksum:
            raw_sha256, canonical_sha256 = validate_dataset_checksum(
                path, expected_canonical_sha256=expected_canonical_sha256
            )
        else:
            raw_sha256 = compute_sha256(path)
            canonical_sha256 = compute_canonical_lf_sha256(path)
    elif allow_download:
        raw_sha256, canonical_sha256 = _download_atomically_with_checksum(
            target_path=path,
            url=download_url,
            verify_checksum=verify_checksum,
            expected_canonical_sha256=expected_canonical_sha256,
        )
        source_used = f"downloaded_atomically_from_ibm_github ({download_url})"
    else:
        raise FileNotFoundError(
            f"Dataset mentah tidak ditemukan di: {path}. "
            "Lihat DATA_PROVENANCE_DAN_LISENSI.md atau jalankan `python src/run_end_to_end.py`."
        )

    df_raw = pd.read_csv(path)
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df_raw.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan pada dataset: {missing_cols}")

    df_work = df_raw.copy()
    df_work["TotalCharges"] = pd.to_numeric(
        df_work["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    )
    return df_work, source_used, raw_sha256, canonical_sha256


def split_dataset(
    df_work: pd.DataFrame,
    seed: int = SEED,
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Membagi dataset secara stratified 80/20 sebelum transformasi apapun.

    Menolak secara eksplisit apabila kolom target mengandung nilai kosong (NaN) atau
    label di luar {'Yes', 'No'} agar tidak terkonversi diam-diam menjadi kelas 0.
    """
    if df_work[TARGET_COL].isna().any():
        n_missing = int(df_work[TARGET_COL].isna().sum())
        raise ValueError(
            f"Kolom target '{TARGET_COL}' mengandung {n_missing} nilai kosong (NaN); "
            "konversi diam-diam ke kelas negatif tidak diizinkan."
        )

    valid_labels = {"Yes", "No"}
    observed_labels = set(df_work[TARGET_COL].unique())
    if not observed_labels.issubset(valid_labels):
        raise ValueError(f"Label target tidak valid ditemukan: {observed_labels - valid_labels}")

    X = df_work.drop(columns=[IDENTIFIER_COL, TARGET_COL]).copy()
    y = (df_work[TARGET_COL] == "Yes").astype(int)

    X_dev, X_test_final, y_dev, y_test_final = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )
    return X, y, X_dev, X_test_final, y_dev, y_test_final


def build_data_dictionary(df_work: pd.DataFrame) -> pd.DataFrame:
    """Menyusun kamus data otomatis untuk seluruh kolom dataset."""
    rows: list[dict[str, Any]] = []
    for col in df_work.columns:
        if col == IDENTIFIER_COL:
            role = "Identifier (dibuang sebelum pemodelan)"
        elif col == TARGET_COL:
            role = "Target biner (Yes=1, No=0)"
        elif col in NUM_COLS:
            role = "Fitur numerik"
        else:
            role = "Fitur kategorikal"

        rows.append(
            {
                "Kolom": col,
                "Tipe_Data": str(df_work[col].dtype),
                "Peran": role,
                "Jumlah_Unique": int(df_work[col].nunique(dropna=True)),
                "Jumlah_Missing": int(df_work[col].isna().sum()),
            }
        )
    return pd.DataFrame(rows)


def audit_dataset_quality(
    df_work: pd.DataFrame,
    X_dev: pd.DataFrame,
    X_test_final: pd.DataFrame,
) -> pd.DataFrame:
    """Melakukan audit menyeluruh: ukuran, missing value, duplikasi, konflik label, dan outlier."""
    feature_cols = [c for c in df_work.columns if c not in (IDENTIFIER_COL, TARGET_COL)]

    full_dups = int(df_work.duplicated().sum())
    feat_label_dups = int(df_work.drop(columns=[IDENTIFIER_COL]).duplicated().sum())
    feat_only_dups = int(df_work.duplicated(subset=feature_cols).sum())

    label_counts_per_profile = df_work.groupby(feature_cols, dropna=False)[TARGET_COL].nunique()
    conflicting_profiles = int((label_counts_per_profile > 1).sum())
    conflicting_rows = int(
        df_work.merge(
            label_counts_per_profile[label_counts_per_profile > 1].reset_index()[feature_cols],
            on=feature_cols,
            how="inner",
        ).shape[0]
    )

    dev_tuples = set(X_dev.itertuples(index=False, name=None))
    overlap_holdout_count = int(
        sum(row in dev_tuples for row in X_test_final.itertuples(index=False, name=None))
    )

    outlier_notes: list[str] = []
    total_iqr_outliers = 0
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        series = df_work[col].dropna()
        q1, q3 = np.percentile(series, [25, 75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((series < lower) | (series > upper)).sum())
        total_iqr_outliers += n_out
        outlier_notes.append(f"{col}:{n_out}")

    missing_tc = int(df_work["TotalCharges"].isna().sum())
    missing_tc_tenure0 = int(df_work.loc[df_work["TotalCharges"].isna(), "tenure"].eq(0).sum())

    rows = [
        {
            "Aspek_Audit": "Dimensi dataset mentah",
            "Hasil": f"{df_work.shape[0]} baris x {df_work.shape[1]} kolom",
            "Catatan": "1.869 Churn=Yes (26,54%), 5.174 Churn=No (73,46%); 19 fitur + 1 ID + 1 target.",
        },
        {
            "Aspek_Audit": "Nilai hilang TotalCharges",
            "Hasil": f"{missing_tc} baris (semua tenure=0: {missing_tc_tenure0}/{missing_tc})",
            "Catatan": "Diimputasi di dalam Pipeline (sensitivitas median vs 0.0 diuji di Tabel 03).",
        },
        {
            "Aspek_Audit": "Duplikasi baris penuh (termasuk customerID)",
            "Hasil": str(full_dups),
            "Catatan": "Tidak ada customerID ganda.",
        },
        {
            "Aspek_Audit": "Duplikasi profil fitur + label (tanpa customerID)",
            "Hasil": str(feat_label_dups),
            "Catatan": "Kombinasi fitur + label berulang pada akun berprofil identik.",
        },
        {
            "Aspek_Audit": "Duplikasi profil fitur (mengabaikan label)",
            "Hasil": str(feat_only_dups),
            "Catatan": (
                f"Mencakup {conflicting_profiles} profil berbeda label "
                f"({conflicting_rows} baris); menunjukkan batas diskriminasi fitur."
            ),
        },
        {
            "Aspek_Audit": "Kemiripan profil X_test_final dengan X_dev",
            "Hasil": str(overlap_holdout_count),
            "Catatan": "Split 80/20 P10-P13 dipertahankan untuk konsistensi perbandingan historis.",
        },
        {
            "Aspek_Audit": "Outlier numerik (aturan 1.5x IQR)",
            "Hasil": str(total_iqr_outliers),
            "Catatan": "Distribusi per kolom kontinu: " + ", ".join(outlier_notes) + ".",
        },
    ]
    return pd.DataFrame(rows)
