"""A small neural network in PyTorch, used to test whether non-linearity helps.

It sees the same features and the same time-based split as the scikit-learn
models, so any difference in score comes from the model itself.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

from .features import FEATURES
from .model import _preprocessor, time_split


def build_network(n_inputs: int, hidden: int = 32, dropout: float = 0.2) -> nn.Sequential:
    """Two hidden layers, one output: the log-odds of late payment."""
    return nn.Sequential(
        nn.Linear(n_inputs, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, 1),
    )


def _tensor(values) -> torch.Tensor:
    return torch.tensor(np.asarray(values), dtype=torch.float32)


def fit_network(
    train: pd.DataFrame,
    seed: int = 0,
    max_epochs: int = 200,
    patience: int = 15,
    batch_size: int = 256,
    learning_rate: float = 3e-3,
):
    """Train with early stopping and return (preprocessor, network, history).

    The validation set is the latest part of the training period, so the test
    period plays no part in deciding when to stop.
    """
    torch.manual_seed(seed)
    fit, validation = time_split(train, train_fraction=0.85)

    prepare = _preprocessor().fit(fit[FEATURES])
    x_fit, y_fit = _tensor(prepare.transform(fit[FEATURES])), _tensor(fit["late"])
    x_val, y_val = _tensor(prepare.transform(validation[FEATURES])), _tensor(validation["late"])

    network = build_network(x_fit.shape[1])
    optimiser = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=1e-2)
    loss_function = nn.BCEWithLogitsLoss()

    best_loss, best_state, stale_epochs, history = float("inf"), None, 0, []
    for _ in range(max_epochs):
        network.train()
        for batch in torch.randperm(len(x_fit)).split(batch_size):
            optimiser.zero_grad()
            loss = loss_function(network(x_fit[batch]).squeeze(1), y_fit[batch])
            loss.backward()
            optimiser.step()

        network.eval()
        with torch.no_grad():
            val_loss = loss_function(network(x_val).squeeze(1), y_val).item()
        history.append(val_loss)

        if val_loss < best_loss - 1e-4:
            best_loss, best_state, stale_epochs = val_loss, copy.deepcopy(network.state_dict()), 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    network.load_state_dict(best_state)
    network.eval()
    return prepare, network, history


def predict(prepare, network: nn.Module, frame: pd.DataFrame) -> np.ndarray:
    """Probability of late payment for each row."""
    network.eval()
    with torch.no_grad():
        logits = network(_tensor(prepare.transform(frame[FEATURES]))).squeeze(1)
    return torch.sigmoid(logits).numpy()
