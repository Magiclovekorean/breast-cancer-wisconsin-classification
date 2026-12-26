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

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.1,
        num_iters: int = 1000,
    ) -> None:
        num_examples = X.shape[0]

        for i in range(num_iters):
            self.w = self.w - learning_rate / num_examples * X.T * (
                predict(X, self.w, self.b) - y
            )
