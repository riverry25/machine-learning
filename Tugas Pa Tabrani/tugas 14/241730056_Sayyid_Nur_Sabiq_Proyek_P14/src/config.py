"""Konfigurasi terpusat proyek klasifikasi status Telco Customer Churn (Pertemuan 14)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
RAW_DATA_PATH: Path = DATA_RAW_DIR / "Telco-Customer-Churn.csv"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
MODELS_DIR: Path = OUTPUTS_DIR / "models"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"
LOGS_DIR: Path = OUTPUTS_DIR / "logs"

CONFIG_JSON_PATH: Path = PROJECT_ROOT / "experiment_config.json"
EXPERIMENT_LOG_PATH: Path = PROJECT_ROOT / "experiment_log.json"

SEED: int = 42
TEST_SIZE: float = 0.20
OUTER_FOLDS: int = 5
INNER_FOLDS: int = 3
THRESHOLD_CAL_FRACTION: float = 0.20
TUNING_CANDIDATES_PER_MODEL: int = 12

URL_IBM_GITHUB: str = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
# Checksum SHA-256 kanonis (normalisasi akhir baris LF) dari sumber resmi GitHub IBM
EXPECTED_CANONICAL_LF_SHA256: str = (
    "16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91"
)

NUM_COLS: list[str] = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS: list[str] = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
IDENTIFIER_COL: str = "customerID"
TARGET_COL: str = "Churn"

# Asumsi simulasi kebijakan thresholding biaya asimetris (bukan data keuangan aktual perusahaan)
SIMULATION_COST_FP_USD: float = 20.0
SIMULATION_COST_FN_USD: float = 120.0
CRM_CAPACITY_MAX_PCT: float = 40.0
THRESHOLD_DEFAULT: float = 0.50
THRESHOLD_HISTORICAL_P11: float = 0.30
THRESHOLD_GRID: tuple[float, float, float] = (0.00, 1.00, 0.01)


def ensure_output_directories() -> None:
    """Memastikan seluruh direktori keluaran proyek tersedia."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        TABLES_DIR,
        FIGURES_DIR,
        MODELS_DIR,
        PREDICTIONS_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def build_experiment_config() -> dict[str, Any]:
    """Menyusun kamus konfigurasi eksperimen yang terdokumentasi."""
    return {
        "project_name": "Klasifikasi Status Historis Telco Customer Churn pada Dataset Snapshot",
        "intended_use": (
            "Eksperimen akademik klasifikasi status historis pada dataset snapshot dan "
            "simulasi sensitivitas kebijakan threshold biaya asimetris (bukan alat retensi prospektif)."
        ),
        "course": "Machine Learning (Pertemuan 14 - UAS)",
        "student": {
            "name": "Sayyid Nur Sabiq",
            "nim": "241730056",
            "class": "5 INF B",
        },
        "random_state": SEED,
        "dataset_verification": {
            "expected_canonical_lf_sha256": EXPECTED_CANONICAL_LF_SHA256,
            "checksum_enforced_on_load": True,
        },
        "split": {
            "method": "stratified_train_test_split",
            "test_size": TEST_SIZE,
            "holdout_status": "Historical Holdout Evaluation (previously inspected in P11-P13)",
        },
        "nested_cv": {
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "threshold_selection_split_fraction_of_outer_train": THRESHOLD_CAL_FRACTION,
            "shuffle": True,
            "scoring_primary": "roc_auc",
            "tuning_candidates_per_tunable_model": TUNING_CANDIDATES_PER_MODEL,
        },
        "simulation_assumptions": {
            "cost_fp_usd": SIMULATION_COST_FP_USD,
            "cost_fn_usd": SIMULATION_COST_FN_USD,
            "simulated_flag_rate_cap_pct": CRM_CAPACITY_MAX_PCT,
            "threshold_default": THRESHOLD_DEFAULT,
            "threshold_historical_reference_p11": THRESHOLD_HISTORICAL_P11,
            "threshold_sweep_min": THRESHOLD_GRID[0],
            "threshold_sweep_max": THRESHOLD_GRID[1],
            "threshold_sweep_step": THRESHOLD_GRID[2],
            "note": (
                "Simulasi akademik untuk mempelajari dampak bobot biaya asimetris dan batas "
                "proporsi flag; bukan bukti operasional retensi atau penghematan finansial nyata."
            ),
        },
        "features": {
            "identifier_dropped": IDENTIFIER_COL,
            "target": TARGET_COL,
            "numeric": NUM_COLS,
            "categorical": CAT_COLS,
        },
    }


def save_experiment_config(path: Path = CONFIG_JSON_PATH) -> Path:
    """Menyimpan konfigurasi eksperimen ke berkas JSON."""
    config = build_experiment_config()
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path
