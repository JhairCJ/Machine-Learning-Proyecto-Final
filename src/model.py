"""Neural network model definitions (PyTorch)."""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Configurable multilayer perceptron for tabular binary classification.

    Parameters
    ----------
    input_dim:
        Number of input features.
    hidden_dims:
        Width of each hidden layer, in order.
    n_classes:
        Number of output classes.
    dropout:
        Dropout probability applied after each hidden activation (0 disables it).
    batch_norm:
        Whether to apply BatchNorm1d before each hidden activation.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (32,),
        n_classes: int = 2,
        dropout: float = 0.0,
        batch_norm: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.append(nn.Linear(prev, hidden))
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = hidden
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
