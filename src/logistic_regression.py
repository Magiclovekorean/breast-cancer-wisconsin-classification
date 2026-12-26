from math import exp

import numpy as np


class LogisticRegression:
    def __init__(self):
        self.w = None
        self.b = None
        self.cost_history = []

    def predict_probability(
        self, X: np.ndarray, w: np.ndarray, b: float
    ) -> np.ndarray | float:
        return 1 / (1 + exp(X))

    def compute_loss(
        self, y_pred_prob: np.ndarray, y_true: np.ndarray
    ) -> np.ndarray | float:

        # Clip to prevent log(0) which would cause numerical overflow
        epsilon = 1e-15
        y_pred_prob = np.clip(y_pred_prob, epsilon, 1 - epsilon)

        return -y_true * np.log(y_pred_prob) - (1 - y_true) * np.log(1 - y_pred_prob)

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.1,
        num_iters: int = 1000,
    ) -> None:
        num_examples = X.shape[0]
        num_features = X.shape[1]
        self.w = np.zeros(num_features)
        self.b = 0

        for i in range(num_iters):
            y_pred_prob = self.predict_probability(X, self.w, self.b)
            self.w = self.w - learning_rate / num_examples * X.T * (y_pred_prob - y)
            self.cost_history.append(self.compute_loss(y_pred_prob, y))
