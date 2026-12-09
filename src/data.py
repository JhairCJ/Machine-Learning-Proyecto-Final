"""Data loading, splitting and preprocessing for the medical-records project.

Primary dataset: Breast Cancer Wisconsin (Diagnostic), shipped with scikit-learn.
Labels: 0 = malignant (minority, 212), 1 = benign (majority, 357).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42


@dataclass
class Splits:
    """Container for the scaled train/validation/test partitions."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    target_names: list[str]
    scaler: StandardScaler


def load_dataset() -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Load the Breast Cancer Wisconsin (Diagnostic) dataset as a DataFrame."""
    data = load_breast_cancer(as_frame=True)
    X = data.data.copy()
    y = data.target.copy()
    target_names = [str(name) for name in data.target_names]
    return X, y, target_names


def stratified_splits(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = SEED,
) -> Splits:
    """Create stratified 70/15/15 partitions and standardize the features.

    The scaler is fitted on the training partition only to avoid data leakage.
    """
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=test_size + val_size, stratify=y, random_state=seed
    )
    val_ratio = val_size / (test_size + val_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=1.0 - val_ratio, stratify=y_tmp, random_state=seed
    )

    scaler = StandardScaler().fit(X_train)

    return Splits(
        X_train=scaler.transform(X_train).astype(np.float32),
        X_val=scaler.transform(X_val).astype(np.float32),
        X_test=scaler.transform(X_test).astype(np.float32),
        y_train=y_train.to_numpy().astype(np.int64),
        y_val=y_val.to_numpy().astype(np.int64),
        y_test=y_test.to_numpy().astype(np.int64),
        feature_names=[str(c) for c in X.columns],
        target_names=["malignant", "benign"],
        scaler=scaler,
    )
