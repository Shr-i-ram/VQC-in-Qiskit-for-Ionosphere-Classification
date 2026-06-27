"""
Classical baseline for the Variational Quantum Classifier project.

This module trains a Multi-Layer Perceptron (MLP) classifier to serve as a
baseline against the Variational Quantum Classifier.
"""

from __future__ import annotations

from sklearn.neural_network import MLPClassifier


def train_mlp(
    X_train,
    y_train,
    hidden_layers: tuple[int, ...] = (64, 32),
    max_iter: int = 500,
    random_state: int = 42,
):
    """
    Train a Multi-Layer Perceptron classifier.

    Parameters
    ----------
    X_train : np.ndarray
        Training features.

    y_train : np.ndarray
        Training labels.

    hidden_layers : tuple[int, ...], optional
        Hidden layer architecture.

    max_iter : int, optional
        Maximum number of optimization iterations.

    random_state : int, optional
        Random seed for reproducibility.

    Returns
    -------
    sklearn.neural_network.MLPClassifier
        Trained MLP classifier.
    """

    model = MLPClassifier(
    hidden_layer_sizes=hidden_layers,
    activation="relu",
    solver="adam",
    alpha=1e-4,
    learning_rate_init=1e-3,
    max_iter=max_iter,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=random_state)

    model.fit(X_train, y_train)

    return model