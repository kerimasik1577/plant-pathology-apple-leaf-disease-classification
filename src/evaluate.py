"""Evaluate against the notebook's labeled validation split and write reports."""

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from torch import nn
from torch.utils.data import DataLoader

from .data_ingestion import LeafDataset, split_labels
from .predict import Predictor
from .settings import CONFIG, ROOT, load_config

LOGGER = logging.getLogger(__name__)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Return macro OvR ROC-AUC, accuracy, F1 and weighted loss."""
    model.eval()
    probability, target = [], []
    loss = 0.0
    count = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss += criterion(logits, labels).item() * len(labels)
        count += len(labels)
        probability.append(torch.softmax(logits, dim=1).cpu().numpy())
        target.append(labels.cpu().numpy())
    y, scores = np.concatenate(target), np.concatenate(probability)
    pred = scores.argmax(axis=1)
    result = {
        "loss": loss / count,
        "accuracy": float(accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc_macro_ovr": float(roc_auc_score(y, scores, multi_class="ovr", average="macro")),
    }
    return result, y, scores


def write_reports(
    directory: Path,
    metrics: dict[str, Any],
    y: np.ndarray,
    scores: np.ndarray,
    classes: tuple[str, ...],
) -> None:
    """Save numeric metrics, a confusion matrix, and one ROC curve per class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    cm = confusion_matrix(y, scores.argmax(axis=1), labels=list(range(len(classes))))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, xticks_rotation=25)
    fig.savefig(directory / "confusion_matrix.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    for index, label in enumerate(classes):
        fpr, tpr, _ = roc_curve(y == index, scores[:, index])
        ax.plot(fpr, tpr, label=label)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="One-vs-rest ROC")
    ax.legend()
    fig.savefig(directory / "roc_curves.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def class_weights(labels: list[int], classes: int) -> torch.Tensor:
    """Preserve inverse-frequency, normalized training-only class weights."""
    counts = torch.bincount(torch.tensor(labels, dtype=torch.long), minlength=classes)
    if (counts == 0).any():
        raise ValueError("Training split must contain every class.")
    inverse = counts.to(torch.float32).reciprocal()
    return inverse / inverse.sum()


def main() -> None:
    """Evaluate a trusted checkpoint; competition test labels are not available."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--reports", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    train, val = split_labels(args.data or ROOT / cfg["dataset"]["directory"], cfg)
    predictor = Predictor.load(args.artifact or ROOT / cfg["paths"]["artifact"])
    loader = DataLoader(
        LeafDataset(val, predictor.image, predictor.transform),
        batch_size=cfg["training"]["batch_size"],
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train["label"].tolist(), len(predictor.class_names))
    )
    metrics, y, scores = evaluate_model(predictor.model, loader, criterion, torch.device("cpu"))
    reports = args.reports or ROOT / cfg["paths"]["reports"] / "evaluation"
    write_reports(
        reports,
        {**metrics, "partition": "validation", "rows": len(y)},
        y,
        scores,
        predictor.class_names,
    )
    LOGGER.info("Validation metrics: %s", metrics)


if __name__ == "__main__":
    main()
