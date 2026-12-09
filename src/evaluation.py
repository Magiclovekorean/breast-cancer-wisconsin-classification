import numpy as np


def compute_loss(
    y_pred: float | np.ndarray, y_true: int | np.ndarray
) -> float | np.ndarray:
    """Computes logistic loss for one or more predictions.

    Args:
        y_pred: Predicted probability or array of predicted probabilities.
        y_true: Ground-truth binary label or ground-truth labels.

    Returns:
        Computed loss for the single or multiple predictions.
    """

    # Clip probabilities to prevent log(0) and numerical instability
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    return -y_true * np.log(y_pred) - (1 - y_true) * np.log(1 - y_pred)


def compute_cost(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Computes cost for different predictions using the mean of the loss.

    Args:
        y_pred: Array of predicted probabilities.
        y_true: Ground-truth binary labels.

    Returns:
        Computed cost for given array of probabilities and ground-truth labels.
    """

    return np.mean(compute_loss(y_pred, y_true))
