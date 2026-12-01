from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.cnn import ConvNet
from src.optim import adam, sgd, sgd_momentum


@dataclass
class TrainConfig:
    """Hyperparameters for Task 3.

    Students are expected to tweak these (especially epochs, lr, and the
    architecture knobs) to push test accuracy higher.
    """

    num_blocks: int = 2
    base_filters: int = 32
    epochs: int = 3
    batch_size: int = 128
    lr: float = 1e-3
    optimizer: str = "adam"
    num_val: int = 1000
    seed: int = 0


def predict(net, X, batch_size=200):
    """Predict class labels for input data in batches to manage memory usage.

    Args:
        net: A trained ConvNet instance with a `loss` method that returns scores.
        X: Input images of shape (N, 3, 32, 32), already normalized.
        batch_size: Number of samples to process at once. Default is 200.

    Returns:
        preds: 1D array of shape (N,) containing the predicted class index
               (0-9) for each input image.
    """
    raise NotImplementedError


def evaluate(net, X, y, batch_size=200):
    """Compute the average loss and accuracy of the network on a dataset.

    Args:
        net: A ConvNet instance.
        X: Input images of shape (N, 3, 32, 32).
        y: True labels of shape (N,), integers in [0, 9].
        batch_size: Number of samples to process at once. Default is 200.

    Returns:
        avg_loss: Average cross-entropy loss over the entire dataset (float).
        accuracy: Fraction of correctly classified samples (float between 0 and 1).

    """
    raise NotImplementedError


def train(X, y, cfg: TrainConfig, X_val=None, y_val=None, verbose=True):
    """Minibatch training loop for Task 3.

    Returns a tuple of (net, history). The history dict holds per-epoch
    lists: train_loss, train_acc, and (if a validation set is given)
    val_loss, val_acc.

    Args:
        X: Training images of shape (N, 3, 32, 32).
        y: Training labels of shape (N,), integers in [0, 9].
        cfg: TrainConfig object containing all hyperparameters.
        X_val: Optional validation images of shape (M, 3, 32, 32).
        y_val: Optional validation labels of shape (M,).
        verbose: If True, print progress after each epoch.

    Returns:
        net: The trained ConvNet instance.
        history: A dict with keys:
            - "train_loss": list of average training loss per epoch
            - "train_acc": list of training accuracy per epoch
            - "val_loss": (if X_val provided) list of validation loss per epoch
            - "val_acc": (if X_val provided) list of validation accuracy per epoch

    """
    rng = np.random.RandomState(cfg.seed)
    net = ConvNet(num_classes=10, num_blocks=cfg.num_blocks, base_filters=cfg.base_filters, seed=cfg.seed)

    update = {"sgd": sgd, "sgd_momentum": sgd_momentum, "adam": adam}[cfg.optimizer]
    configs = {name: {"learning_rate": cfg.lr} for name in net.params}

    history = {"train_loss": [], "train_acc": []}
    raise NotImplementedError
