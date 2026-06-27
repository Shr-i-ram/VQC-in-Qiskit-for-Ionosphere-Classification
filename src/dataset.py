"""
Dataset loading and preprocessing for the
Variational Quantum Classifier project.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler


def load_dataset(
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Load and preprocess the Ionosphere dataset.

    Pipeline
    --------
    CSV
        ↓
    Label Encoding
        ↓
    Train/Test Split
        ↓
    StandardScaler
        ↓
    MinMaxScaler [0, π]

    Returns
    -------
    X_train
    X_test
    y_train
    y_test
    metadata
    """

    data_path = Path("data") / "ionosphere.csv"

    df = pd.read_csv(data_path,header=None,)

    # Last column contains class labels
    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df.iloc[:, -1].to_numpy()

    feature_names = df.columns[:-1].tolist()

    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    class_names = encoder.classes_.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    standard_scaler = StandardScaler()

    X_train = standard_scaler.fit_transform(X_train)
    X_test = standard_scaler.transform(X_test)

    angle_scaler = MinMaxScaler(
        feature_range=(0, np.pi)
    )

    X_train = angle_scaler.fit_transform(X_train)
    X_test = angle_scaler.transform(X_test)

    metadata = {
        "num_samples": len(df),
        "num_features": X.shape[1],
        "num_classes": len(class_names),
        "feature_names": feature_names,
        "class_names": class_names,
    }

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        metadata,
    )