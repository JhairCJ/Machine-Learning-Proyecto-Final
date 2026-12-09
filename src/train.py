"""Training loop with early stopping for the tabular MLP."""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility across numpy, torch and stdlib."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to_tensors(X, y=None):
    X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    if y is None:
        return X_t
    y_t = torch.as_tensor(np.asarray(y), dtype=torch.long)
    return X_t, y_t


def make_loader(X, y, batch_size: int = 32, shuffle: bool = False, seed: int | None = None):
    """Build a DataLoader over feature/label arrays."""
    X_t, y_t = _to_tensors(X, y)
    dataset = TensorDataset(X_t, y_t)
    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


def _run_epoch(model: nn.Module, loader: DataLoader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            logits = model(xb)
            loss = criterion(logits, yb)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * xb.size(0)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            n += xb.size(0)
    return total_loss / n, correct / n


def train_model(
    model: nn.Module,
    X_train,
    y_train,
    X_val,
    y_val,
    optimizer,
    criterion=None,
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 15,
    seed: int = 42,
    verbose: bool = False,
):
    """Train ``model`` and return (history, best_epoch, best_val_loss).

    Early stopping monitors the validation loss and restores the weights of the
    best epoch before returning.
    """
    criterion = criterion or nn.CrossEntropyLoss()
    set_seed(seed)
    train_loader = make_loader(X_train, y_train, batch_size, shuffle=True, seed=seed)
    val_loader = make_loader(X_val, y_val, batch_size, shuffle=False)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _run_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion)

        for key, value in (
            ("train_loss", train_loss),
            ("train_acc", train_acc),
            ("val_loss", val_loss),
            ("val_acc", val_acc),
        ):
            history[key].append(value)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d} | train_loss {train_loss:.4f} | "
                f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}"
            )

        if epochs_without_improvement >= patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
            break

    model.load_state_dict(best_state)
    return history, best_epoch, best_val_loss
