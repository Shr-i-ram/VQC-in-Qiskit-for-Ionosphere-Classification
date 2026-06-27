# Variational Quantum Classifier (VQC) with Data Re-uploading

A from-scratch implementation of a **Variational Quantum Classifier (VQC)** for binary classification using **Qiskit Machine Learning**. This project demonstrates how compact quantum circuits can perform supervised learning through **data re-uploading**, allowing a **4-qubit** quantum model to process a **34-dimensional** classical feature space.

Unlike kernel-based quantum classifiers, this implementation learns a parameterized quantum circuit directly using variational optimization. A classical **Multi-Layer Perceptron (MLP)** serves as a baseline for performance comparison.

---

## Features

* 4-qubit Variational Quantum Classifier
* Data re-uploading for high-dimensional feature encoding
* Hardware-efficient `EfficientSU2` ansatz
* Modern Qiskit `EstimatorQNN`
* `NeuralNetworkClassifier`
* COBYLA optimizer
* Classical MLP baseline
* Publication-quality visualizations
* Modular, production-style project structure

---

# Repository Structure

```text
vqc-ionosphere/
│
├── data/
│   └── ionosphere.csv
│
├── figures/
│   ├── accuracy_comparison.png
│   ├── confusion_matrix_mlp.png
│   ├── confusion_matrix_vqc.png
│   ├── roc_curve.png
│   └── training_loss.png
│
├── src/
│   ├── dataset.py
│   ├── classical.py
│   ├── quantum.py
│   ├── metrics.py
│   └── visualization.py
│
├── train.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

# Dataset

This project uses the **Ionosphere Dataset** from the UCI Machine Learning Repository.

### Dataset Statistics

| Property |                 Value |
| -------- | --------------------: |
| Samples  |                   351 |
| Features |                    34 |
| Classes  |                     2 |
| Task     | Binary Classification |

The objective is to classify radar returns as either **Good** or **Bad** based on 34 continuous-valued radar signal attributes.

---

# Data Preprocessing

The preprocessing pipeline is intentionally lightweight to preserve the original dataset characteristics.

```
Raw Dataset
      │
      ▼
Label Encoding
      │
      ▼
Train/Test Split
      │
      ▼
StandardScaler
      │
      ▼
MinMaxScaler → [0, π]
```

Scaling the features into the interval **[0, π]** allows them to be naturally encoded as rotation angles within the quantum circuit.

---

# Quantum Model

The model is implemented using a **Variational Quantum Classifier (VQC)** based on **EstimatorQNN**.

## Architecture

```
34 Classical Features
        │
        ▼
Angle Encoding
(4 Features per Upload)
        │
        ▼
EfficientSU2
        │
        ▼
Angle Encoding
        │
        ▼
EfficientSU2
        │
      ...
        │
        ▼
EstimatorQNN
        │
        ▼
NeuralNetworkClassifier
```

Only **4 physical qubits** are used throughout the entire model.

---

# Data Re-uploading

Since the dataset contains **34 features**, directly assigning one feature per qubit would require 34 qubits.

Instead, this implementation employs **data re-uploading**, a technique that repeatedly injects classical information into a small quantum register.

Each encoding stage uploads four features before passing the state through an independent variational block.

```
Features 1-4
      │
EfficientSU2

Features 5-8
      │
EfficientSU2

...

Features 33-34
      │
EfficientSU2
```

This enables a compact four-qubit circuit to process high-dimensional data without dimensionality reduction.

---

# Why EfficientSU2?

The variational component of the classifier uses the **EfficientSU2** ansatz.

Reasons for choosing this architecture include:

* Hardware-efficient circuit design
* Strong expressive power
* Parameterized single-qubit rotations
* Linear entanglement topology
* Well-suited for near-term quantum devices
* Widely adopted in variational quantum algorithms

The ansatz configuration used is:

```python
EfficientSU2(
    num_qubits=4,
    reps=1,
    su2_gates=["ry", "rz"],
    entanglement="linear",
)
```

---

# Classical Baseline

To evaluate the effectiveness of the quantum model, a classical baseline was trained using a Multi-Layer Perceptron.

Architecture:

```
Input (34)

↓

Hidden Layer (64)

↓

Hidden Layer (32)

↓

Output (2)
```

---

# Results

## Multi-Layer Perceptron

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **91.55%** |
| Precision | **91.67%** |
| Recall    | **95.65%** |
| F1 Score  | **93.62%** |
| ROC-AUC   | **95.13%** |

---

## Variational Quantum Classifier

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **67.61%** |
| Precision | **75.56%** |
| Recall    | **73.91%** |
| F1 Score  | **74.73%** |
| ROC-AUC   | **44.09%** |

---

# Performance Discussion

The classical MLP significantly outperformed the Variational Quantum Classifier on this benchmark.

This outcome is expected for several reasons:

* The Ionosphere dataset contains 34 continuous features, while the quantum model operates on only four qubits.
* The VQC relies on repeated data re-uploading, introducing a challenging optimization landscape.
* Variational quantum models remain constrained by limited circuit depth and optimizer efficiency on classical simulators.

Despite the performance gap, the implementation demonstrates the practical construction of a modern variational quantum classifier using current Qiskit Machine Learning APIs.

---

# Generated Figures

The training script automatically generates the following visualizations:

* Accuracy Comparison
* MLP Confusion Matrix
* VQC Confusion Matrix
* ROC Curve
* Training Loss

Example:

```markdown
![Accuracy Comparison](figures/accuracy_comparison.png)

![MLP Confusion Matrix](figures/confusion_matrix_mlp.png)

![VQC Confusion Matrix](figures/confusion_matrix_vqc.png)
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/Shr-i-ram/VQC-in-Qiskit-for-Ionosphere-Classification.git

cd vqc-ionosphere
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Usage

Run the complete training pipeline

```bash
python train.py
```

The script will:

* preprocess the dataset
* train the classical MLP
* train the Variational Quantum Classifier
* evaluate both models
* generate figures
* print performance metrics

---

# Technologies

* Python
* Qiskit
* Qiskit Machine Learning
* Qiskit Algorithms
* Qiskit Aer
* NumPy
* Pandas
* Scikit-learn
* Matplotlib

---

# Future Improvements

Potential extensions include:

* Optimizer comparison (COBYLA vs SPSA vs L-BFGS-B)
* Hyperparameter tuning
* Noise-aware simulation using Aer noise models
* Execution on IBM Quantum hardware
* Circuit pruning and parameter-efficient ansätze
* Comparison with additional classical baselines

---

# License

This project is released under the MIT License.
