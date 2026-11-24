from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from server.signs.classes import BACKGROUND, NAMES, STOP


def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray]:
    """The class the model gives to every picture, and the true class."""
    model.eval()
    predicted, truth = [], []
    with torch.no_grad():
        for images, labels in loader:
            predicted.append(model(images.to(device)).argmax(dim=1).cpu().numpy())
            truth.append(labels.numpy())
    return np.concatenate(predicted), np.concatenate(truth)


def summary(predicted: np.ndarray, truth: np.ndarray) -> str:
    """What matters for the car: false signs (they would make it brake), missed signs, and the signs it acts on."""
    lines = [f"  right: {100.0 * np.mean(predicted == truth):.1f}%"]
    empty = truth == BACKGROUND
    if empty.any():
        read = predicted[empty] != BACKGROUND
        lines.append(f"  crops without a sign read as a sign: {100.0 * read.mean():.2f}% ({int(read.sum())} of {int(empty.sum())}), "
                     f"as a stop sign {int(np.sum(predicted[empty] == STOP))}, as another sign {int(np.sum((predicted[empty] != BACKGROUND) & (predicted[empty] != STOP)))}")
    if (~empty).any():
        lines.append(f"  signs read as no sign: {100.0 * np.mean(predicted[~empty] == BACKGROUND):.1f}%")
    for label in range(BACKGROUND):
        mask = truth == label
        if mask.any():
            lines.append(f"  {NAMES[label]}: {100.0 * np.mean(predicted[mask] == label):.0f}% right ({int(mask.sum())} pictures)")
    wrong = predicted != truth
    for (true, read), count in Counter(zip(truth[wrong].tolist(), predicted[wrong].tolist())).most_common(6):
        lines.append(f"  most common mistakes: {NAMES[true]} read as {NAMES[read]}: {count}")
    return "\n".join(lines)