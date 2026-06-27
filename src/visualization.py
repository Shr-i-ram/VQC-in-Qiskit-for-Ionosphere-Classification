"""
Visualization utilities for the Variational Quantum Classifier project.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


FIGURE_DIR = Path("figures")
FIGURE_DIR.mkdir(exist_ok=True)


plt.rcParams.update(
    {
        "figure.figsize": (8, 6),
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.grid": True,
    }
)

def plot_confusion_matrix(cm, class_names, filename):
    """
    Save a confusion matrix figure.
    """

    fig, ax = plt.subplots()

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    )

    disp.plot(
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )

    plt.title("Confusion Matrix")

    plt.tight_layout()

    plt.savefig(FIGURE_DIR / filename)

    plt.close()

def plot_accuracy_comparison(
    classical_accuracy,
    quantum_accuracy,
):
    """
    Compare model accuracies.
    """

    plt.figure()

    plt.bar(
        ["MLP", "VQC"],
        [classical_accuracy, quantum_accuracy],
    )

    plt.ylabel("Accuracy")

    plt.ylim(0, 1)

    plt.title("Accuracy Comparison")

    plt.tight_layout()

    plt.savefig(FIGURE_DIR / "accuracy_comparison.png")

    plt.close()

def plot_training_loss(
    losses,
    filename,
):
    """
    Plot optimization loss.
    """

    plt.figure()

    plt.plot(losses)

    plt.xlabel("Iteration")

    plt.ylabel("Loss")

    plt.title("Training Loss")

    plt.tight_layout()

    plt.savefig(FIGURE_DIR / filename)

    plt.close()

def plot_roc_curve(
    y_true,
    probabilities,
):
    """
    Plot ROC curve.
    """

    fig, ax = plt.subplots()

    RocCurveDisplay.from_predictions(
        y_true,
        probabilities,
        ax=ax,
    )

    plt.tight_layout()

    plt.savefig(FIGURE_DIR / "roc_curve.png")

    plt.close()
