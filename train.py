"""
Train and evaluate a Variational Quantum Classifier on the
Ionosphere dataset.
"""

from src.dataset import load_dataset
from src.classical import train_mlp
from src.quantum import QuantumClassifier
import numpy as np
from src.metrics import (
    evaluate_model,
    print_metrics,
)

from src.visualization import (
    plot_training_loss,
    plot_confusion_matrix,
    plot_accuracy_comparison,
    plot_roc_curve,
)


def main():

    print("=" * 60)
    print("Variational Quantum Classifier")
    print("=" * 60)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        metadata,
    ) = load_dataset()

    print(f"Dataset : Ionosphere")
    print(f"Samples : {metadata['num_samples']}")
    print(f"Features: {metadata['num_features']}")
    print()

    ##########################################
    # Classical Baseline
    ##########################################

    print("Training MLP...")

    mlp = train_mlp(
        X_train,
        y_train,
    )

    mlp_predictions = mlp.predict(X_test)

    mlp_probabilities = mlp.predict_proba(X_test)[:, 1]

    mlp_metrics = evaluate_model(
        y_test,
        mlp_predictions,
        mlp_probabilities,
    )

    ##########################################
    # Variational Quantum Classifier
    ##########################################

    print("Training VQC...")

    vqc = QuantumClassifier(
        num_features=metadata["num_features"],
    )
    print("Unique true labels:", np.unique(y_test))

    vqc.fit(
        X_train,
        y_train,
    )

    vqc_predictions = vqc.predict(
        X_test,
    )

    vqc_probabilities = vqc.predict_proba(
        X_test,
    )[:, 1]

    vqc_metrics = evaluate_model(
        y_test,
        vqc_predictions,
        vqc_probabilities,
    )

    ##########################################
    # Results
    ##########################################

    print("\nMLP Performance")

    print_metrics(
        mlp_metrics,
    )

    print("\nVQC Performance")

    print_metrics(
        vqc_metrics,
    )

    ##########################################
    # Figures
    ##########################################

    plot_training_loss(
        mlp.loss_curve_,
        "mlp_training_loss.png",
    )

    plot_training_loss(
        vqc.loss_curve,
        "vqc_training_loss.png",
    )

    plot_confusion_matrix(
        mlp_metrics["confusion_matrix"],
        metadata["class_names"],
        "confusion_matrix_mlp.png",
    )

    plot_confusion_matrix(
        vqc_metrics["confusion_matrix"],
        metadata["class_names"],
        "confusion_matrix_vqc.png",
    )

    plot_accuracy_comparison(
        mlp_metrics["accuracy"],
        vqc_metrics["accuracy"],
    )

    plot_roc_curve(
        y_test,
        mlp_probabilities,
    )

    print("\nFinished.")


if __name__ == "__main__":
    main()