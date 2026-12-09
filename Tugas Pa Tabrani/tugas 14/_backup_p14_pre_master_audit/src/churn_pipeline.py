"""Pipeline preprocessing dan model klasifikasi anti-leakage untuk Telco Customer Churn."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
URL_IBM_GITHUB = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

NUM_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [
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

C_FP = 20.0
C_FN = 120.0
THRESHOLD_DEFAULT = 0.50
THRESHOLD_OPERASIONAL = 0.30
KAPASITAS_CRM_MAKS_PCT = 40.0


def load_raw_dataset(raw_path: Path | str = Path("data/raw/Telco-Customer-Churn.csv")):
    """Memuat data mentah read-only (atau mengunduh dari GitHub IBM jika belum ada) tanpa memodifikasi berkas asli."""
    path = Path(raw_path)
    if path.exists():
        df = pd.read_csv(path)
        source_used = str(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(URL_IBM_GITHUB)
        df.to_csv(path, index=False)
        source_used = f"Downloaded from {URL_IBM_GITHUB} to {path}"

    # Salinan kerja di memori untuk pembersihan tipe deterministik TotalCharges
    df_work = df.copy()
    df_work["TotalCharges"] = pd.to_numeric(
        df_work["TotalCharges"].astype(str).str.strip(), errors="coerce"
    )
    return df_work, source_used


def split_dataset(df_work: pd.DataFrame, seed: int = SEED):
    """Membagi dataset 80/20 stratified sebelum preprocessing untuk mencegah data leakage."""
    X = df_work.drop(columns=["customerID", "Churn"])
    y = (df_work["Churn"] == "Yes").astype(int)
    X_dev, X_test_final, y_dev, y_test_final = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    return X, y, X_dev, X_test_final, y_dev, y_test_final


def build_preprocessor():
    """Membangun ColumnTransformer anti-leakage untuk fitur numerik dan kategorikal."""
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUM_COLS,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                drop="first",
                                sparse_output=False,
                                handle_unknown="ignore",
                            ),
                        ),
                    ]
                ),
                CAT_COLS,
            ),
        ]
    )


def build_cv(seed: int = SEED):
    """Mengembalikan skema validasi StratifiedKFold 5 lipatan yang identik dengan P10-P13."""
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


def build_candidate_pipelines(seed: int = SEED):
    """Mengembalikan baseline dan model kandidat di dalam Pipeline preprocessing identik."""
    return {
        "Baseline: DummyClassifier (Majority)": Pipeline(
            [("prep", build_preprocessor()), ("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "Model 1: LogisticRegression (P11 Terkalibrasi)": Pipeline(
            [("prep", build_preprocessor()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))]
        ),
        "Model 2: DecisionTree (max_depth=5, leaf=20)": Pipeline(
            [
                ("prep", build_preprocessor()),
                ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=seed)),
            ]
        ),
        "Model 3: MLPClassifier (32,) Early Stopping (P13)": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(32,),
                        activation="relu",
                        solver="adam",
                        alpha=0.001,
                        learning_rate_init=0.001,
                        batch_size=64,
                        max_iter=300,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=15,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "Model 4 (Final): GradientBoosting Tuned (P12)": Pipeline(
            [
                ("prep", build_preprocessor()),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=80,
                        learning_rate=0.10,
                        max_depth=2,
                        subsample=1.0,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def compute_ece(y_true, y_prob, n_bins: int = 10) -> float:
    """Menghitung Expected Calibration Error (10-bin)."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob_arr >= bins[i]) & (y_prob_arr < bins[i + 1])
        else:
            mask = (y_prob_arr >= bins[i]) & (y_prob_arr <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true_arr)) * abs(
                y_true_arr[mask].mean() - y_prob_arr[mask].mean()
            )
    return float(ece)


def eval_at_threshold(
    y_true,
    y_prob,
    threshold: float,
    c_fp: float = C_FP,
    c_fn: float = C_FN,
):
    """Menghitung metrik klasifikasi biner dan total biaya kesalahan pada ambang tertentu."""
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = fp * c_fp + fn * c_fn
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    flag_rate = float(y_pred.mean() * 100.0)
    return {
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Specificity": float(specificity),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Flag_Rate_Pct": flag_rate,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "Biaya_Kesalahan_USD": float(total_cost),
    }


def build_data_dictionary(df_work: pd.DataFrame) -> pd.DataFrame:
    """Menyusun kamus data terstruktur tanpa menyentuh file mentah."""
    rows = []
    for col in df_work.columns:
        if col == "customerID":
            peran = "ID (dibuang sebelum pemodelan)"
        elif col == "Churn":
            peran = "Target biner (Yes=1, No=0)"
        elif col in NUM_COLS:
            peran = "Fitur Numerik"
        else:
            peran = "Fitur Kategorikal"
        rows.append(
            {
                "Kolom": col,
                "Peran": peran,
                "Tipe_Dtype": str(df_work[col].dtype),
                "Missing_Count": int(df_work[col].isna().sum()),
                "N_Unique": int(df_work[col].nunique(dropna=True)),
                "Contoh_Nilai": ", ".join(map(str, df_work[col].dropna().unique()[:4])),
            }
        )
    return pd.DataFrame(rows)
