"""Modul pembangun preprocessor anti-leakage di dalam scikit-learn ColumnTransformer."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_COLS, NUM_COLS


def build_preprocessor(numeric_impute_strategy: str = "median") -> ColumnTransformer:
    """Membangun ColumnTransformer anti-leakage untuk fitur numerik dan kategorikal.

    Parameters
    ----------
    numeric_impute_strategy:
        Strategi imputasi nilai hilang numerik ("median" atau "zero").
    """
    if numeric_impute_strategy == "median":
        num_imputer = SimpleImputer(strategy="median")
    elif numeric_impute_strategy == "zero":
        num_imputer = SimpleImputer(strategy="constant", fill_value=0.0)
    else:
        raise ValueError(f"Strategi imputasi numerik tidak dikenal: {numeric_impute_strategy}")

    numeric_pipeline = Pipeline(
        steps=[
            ("imp", num_imputer),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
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
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUM_COLS),
            ("cat", categorical_pipeline, CAT_COLS),
        ],
        remainder="drop",
    )
