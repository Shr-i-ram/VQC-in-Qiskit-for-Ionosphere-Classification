"""
Variational Quantum Classifier with data re-uploading.

Architecture
------------
34 Features
    ↓
4-Qubit Angle Encoding
    ↓
EfficientSU2
    ↓
Repeat until all features are encoded
    ↓
EstimatorQNN
    ↓
NeuralNetworkClassifier
"""

from __future__ import annotations

import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector

from qiskit.circuit.library import EfficientSU2

from qiskit.quantum_info import SparsePauliOp

from qiskit.primitives import StatevectorEstimator

from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.algorithms.classifiers import NeuralNetworkClassifier

from qiskit_algorithms.optimizers import COBYLA

class QuantumClassifier:
    """
    Four-qubit Variational Quantum Classifier using
    angle encoding with data re-uploading.
    """

    def __init__(
        self,
        num_features: int,
        num_qubits: int = 4,
        reps: int = 1,
        max_iter: int = 100,
    ):

        self.num_features = num_features
        self.num_qubits = num_qubits
        self.reps = reps

        self.optimizer = COBYLA(
            maxiter=max_iter
        )

        self.loss_history = []

        self.estimator = StatevectorEstimator()

        self.feature_parameters = ParameterVector(
            "x",
            length=num_features,
        )

        self.circuit = None
        self.weight_parameters = None
        self.qnn = None
        self.model = None
        self._build_circuit()
        self._build_qnn()
        self._build_classifier()

    def _encode_features(self,circuit: QuantumCircuit,features,):
        """
        Angle-encode one block of features.
        """

        for qubit, value in enumerate(features):
            circuit.ry(value, qubit)

    def _ansatz_block(self, index: int):
        """
        Create one independent EfficientSU2 block.
        """

        ansatz = EfficientSU2(
            num_qubits=self.num_qubits,
            reps=self.reps,
            su2_gates=["ry", "rz"],
            entanglement="linear",
            flatten=True,
        )

        renamed = ParameterVector(
            f"θ{index}",
            ansatz.num_parameters,
        )

        mapping = {
            old: new
            for old, new in zip(
                ansatz.parameters,
                renamed,
            )
        }

        ansatz = ansatz.assign_parameters(mapping)

        return ansatz, list(renamed)
    
    def _build_circuit(self):
        """
        Construct the complete data re-uploading circuit.
        """

        qc = QuantumCircuit(self.num_qubits)

        all_weights = []

        feature_index = 0
        block = 0

        while feature_index < self.num_features:

            stop = min(
                feature_index + self.num_qubits,
                self.num_features,
            )

            current_features = self.feature_parameters[
                feature_index:stop
            ]

            self._encode_features(
                qc,
                current_features,
            )

            ansatz, params = self._ansatz_block(block)

            qc.compose(
                ansatz,
                inplace=True,
            )

            all_weights.extend(params)

            feature_index += self.num_qubits
            block += 1

        self.circuit = qc
        self.weight_parameters = all_weights
    
    def _build_observables(self):
        return [
            SparsePauliOp("ZIII"),
            SparsePauliOp("IZII"),
        ]
    
    def _build_qnn(self):
        self.qnn = EstimatorQNN(
            circuit=self.circuit,
            estimator=self.estimator,
            observables=self._build_observables(),
            input_params=self.feature_parameters,
            weight_params=self.weight_parameters,
        )
    
    def _callback(self, weights, objective):
        self.loss_history.append(objective)

    def _build_classifier(self):

        self.model = NeuralNetworkClassifier(
            neural_network=self.qnn,
            optimizer=self.optimizer,
            callback=self._callback,
        )
    
    def fit(self, X_train, y_train):
        self.loss_history.clear()
        self.model.fit(X_train, y_train)

    def predict(self, X):
        return self.model.predict(X)
    
    def predict_proba(self, X):
        return self.model.predict_proba(X)
    def score(self, X, y):
        return self.model.score(X, y)
    
    @property
    def loss_curve(self):
        return self.loss_history

        