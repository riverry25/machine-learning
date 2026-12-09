"""Definisi model kandidat, ruang pencarian hyperparameter setara, dan pembangun Pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import SEED
from src.preprocessing import build_preprocessor


@dataclass(frozen=True)
class ModelSpec:
    """Spesifikasi satu model kandidat beserta ruang pencarian hyperparameter."""

    key: str
    display_name: str
    short_label: str
    estimator: Any
    param_grid: dict[str, list[Any]] | None
    is_tunable: bool


def build_model_specs(
    seed: int = SEED,
    numeric_impute_strategy: str = "median",
) -> list[ModelSpec]:
    """Menyusun lima spesifikasi model dengan anggaran pencarian 12 kandidat per model aktif."""
    return [
        ModelSpec(
            key="dummy",
            display_name="DummyClassifier (Baseline Majority)",
            short_label="Dummy\n(Baseline)",
            estimator=DummyClassifier(strategy="most_frequent"),
            param_grid=None,
            is_tunable=False,
        ),
        ModelSpec(
            key="logreg",
            display_name="LogisticRegression",
            short_label="LogReg",
            estimator=LogisticRegression(max_iter=1000, random_state=seed),
            param_grid={
                "clf__C": [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0],
            },
            is_tunable=True,
        ),
        ModelSpec(
            key="dt",
            display_name="DecisionTreeClassifier",
            short_label="DecisionTree",
            estimator=DecisionTreeClassifier(random_state=seed),
            param_grid={
                "clf__max_depth": [3, 4, 5, 6],
                "clf__min_samples_leaf": [10, 20, 40],
            },
            is_tunable=True,
        ),
        ModelSpec(
            key="mlp",
            display_name="MLPClassifier (Early Stopping)",
            short_label="MLP\n(EarlyStop)",
            estimator=MLPClassifier(
                activation="relu",
                solver="adam",
                batch_size=64,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=15,
                random_state=seed,
            ),
            param_grid={
                "clf__hidden_layer_sizes": [(16,), (32,), (64,)],
                "clf__alpha": [0.0005, 0.005],
                "clf__learning_rate_init": [0.001, 0.003],
            },
            is_tunable=True,
        ),
        ModelSpec(
            key="gb",
            display_name="GradientBoostingClassifier",
            short_label="GradBoost",
            estimator=GradientBoostingClassifier(subsample=1.0, random_state=seed),
            param_grid={
                "clf__n_estimators": [50, 80, 120],
                "clf__learning_rate": [0.05, 0.10],
                "clf__max_depth": [2, 3],
            },
            is_tunable=True,
        ),
    ]


def build_pipeline_for_spec(
    spec: ModelSpec,
    numeric_impute_strategy: str = "median",
) -> Pipeline:
    """Membungkus preprocessor dan estimator model dalam satu scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("prep", build_preprocessor(numeric_impute_strategy=numeric_impute_strategy)),
            ("clf", spec.estimator),
        ]
    )
