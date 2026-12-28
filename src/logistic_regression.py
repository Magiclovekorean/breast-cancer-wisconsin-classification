import numpy as np


class LogisticRegression:
    """Binary logistic regression classifier trained with gradient descent."""

    def __init__(self):
        """Initialize the model with no fitted parameters."""
        self.w = None
        self.b = None
        self.cost_history = []

    def predict_probability(
        self, X: np.ndarray, w: np.ndarray | None = None, b: float | None = None
    ) -> np.ndarray | float:
        """Compute predicted probabilities using the sigmoid function.

        Args:
            X: Input features for one example or a batch of examples.
            w: Weight vector containing one coefficient per feature. Defaults to
                the model's fitted weights if not provided.
            b: Bias term. Defaults to the model's fitted bias if not provided.

        Returns:
            Predicted probabilities for the input examples.
        """

        w = self.w if w is None else w
        b = self.b if b is None else b

        return 1 / (1 + np.exp(-(X @ w + b)))

    def compute_loss(
        self, y_pred_prob: np.ndarray | float, y_true: np.ndarray | float
    ) -> np.ndarray | float:
        """Compute the binary cross-entropy loss.

        Probabilities are clipped to [1e-15, 1 - 1e-15] to prevent undefined
        logarithms and numerical instability.

        Args:
            y_pred_prob: Predicted probabilities for one example or a batch.
            y_true: Ground-truth labels (0 or 1) matching y_pred_prob.

        Returns:
            Loss as a float for a single example, or a numpy array for a batch.
        """
        # Clip to prevent undefined logarithms and numerical instability
        epsilon = 1e-15
        y_pred_prob = np.clip(y_pred_prob, epsilon, 1 - epsilon)

        logistic_loss = -y_true * np.log(y_pred_prob) - (1 - y_true) * np.log(
            1 - y_pred_prob
        )

        # Return a float for a single example and a numpy array for a batch
        if np.ndim(logistic_loss) == 0:
            return float(logistic_loss)

        return np.asarray(logistic_loss)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        learning_rate: float = 0.1,
        num_iters: int = 1000,
    ) -> None:
        """Fit the model parameters using batch gradient descent.

        Updates the model parameters and records the mean loss after each
        iteration in ``self.cost_history``.

        Args:
            X: Training features of shape (num_examples, num_features).
            y: Training labels of shape (num_examples,).
            learning_rate: Step size for each gradient descent update.
            num_iters: Number of gradient descent iterations.
        """
        num_examples = X.shape[0]
        num_features = X.shape[1]
        self.w = np.zeros(num_features)
        self.b = 0

        for i in range(num_iters):
            y_pred_prob = self.predict_probability(X, self.w, self.b)
            self.w = self.w - learning_rate / num_examples * X.T @ (y_pred_prob - y)
            self.b = self.b - learning_rate * np.mean(y_pred_prob - y)

            # If the loss is unchanged from the previous iteration, training has converged and is complete.
            tolerance = 1e-4
            if (
                self.cost_history
                and abs(
                    self.cost_history[-1] - np.mean(self.compute_loss(y_pred_prob, y))
                )
                < tolerance
            ):
                print("Training has converged, stopping training.")
                break

            self.cost_history.append(np.mean(self.compute_loss(y_pred_prob, y)))
