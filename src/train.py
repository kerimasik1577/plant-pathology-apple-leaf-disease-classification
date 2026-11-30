"""Fine-tune the original EfficientNet recipe and save the best validation checkpoint."""

import argparse
import logging
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from .data_ingestion import LeafDataset, split_labels
from .evaluate import class_weights, evaluate_model, write_reports
from .model import PlantClassifier, device_for
from .preprocessing import transform_for
from .settings import CONFIG, ROOT, load_config

LOGGER = logging.getLogger(__name__)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    device: torch.device,
) -> tuple[float, float]:
    """Run one weighted cross-entropy training pass."""
    model.train()
    loss = 0.0
    correct = rows = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        penalty = criterion(logits, labels)
        penalty.backward()
        optimizer.step()
        loss += penalty.item() * len(labels)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        rows += len(labels)
    return loss / rows, correct / rows


def train(
    config: dict[str, Any], directory: Path, artifact: Path, reports: Path, device: torch.device
) -> dict[str, Any]:
    """Train on one split, select by validation ROC-AUC, and persist preprocessing."""
    setup = config["training"]
    seed = setup["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    train_frame, val_frame = split_labels(directory, config)
    classes = tuple(config["dataset"]["class_names"])
    options = {"batch_size": setup["batch_size"], "num_workers": setup["num_workers"]}
    fit = LeafDataset(
        train_frame,
        config["image"],
        transform_for(config["image"], config["augmentation"], seed=seed),
    )
    check = LeafDataset(val_frame, config["image"], transform_for(config["image"]))
    loader = DataLoader(fit, shuffle=True, generator=torch.Generator().manual_seed(seed), **options)
    validation = DataLoader(check, shuffle=False, **options)
    arch = config["model"]["architecture"]
    model = PlantClassifier(arch, len(classes), pretrained=config["model"]["pretrained"]).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(train_frame["label"].tolist(), len(classes)).to(device)
    )
    optimizer = AdamW(
        model.parameters(), lr=setup["learning_rate"], weight_decay=setup["weight_decay"]
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=setup["epochs"], eta_min=setup["eta_min"])
    best = -1.0
    summary = None
    for epoch in range(1, setup["epochs"] + 1):
        loss, accuracy = train_epoch(model, loader, criterion, optimizer, device)
        metrics, y, scores = evaluate_model(model, validation, criterion, device)
        scheduler.step()
        auc = metrics["roc_auc_macro_ovr"]
        LOGGER.info(
            "Epoch %d/%d train loss %.4f acc %.4f; validation %s",
            epoch,
            setup["epochs"],
            loss,
            accuracy,
            metrics,
        )
        if auc > best:
            best = auc
            summary = {
                **metrics,
                "best_epoch": epoch,
                "partition": "validation",
                "validation_rows": len(y),
                "training_rows": len(fit),
                "seed": seed,
                "pretrained_backbone": config["model"]["pretrained"],
            }
            bundle = {
                "version": 1,
                "architecture": arch,
                "classes": list(classes),
                "image": config["image"],
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "metrics": summary,
            }
            artifact.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=artifact.parent) as folder:
                pending = Path(folder) / "checkpoint.pt"
                torch.save(bundle, pending)
                pending.replace(artifact)
            write_reports(reports, summary, y, scores, classes)
    if summary is None:
        raise ValueError("Training requires at least one epoch.")
    LOGGER.info("Saved selected checkpoint to %s", artifact)
    return summary


def main() -> None:
    """Run controlled retraining on explicitly available competition data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config)
    if args.epochs is not None:
        if args.epochs < 1:
            parser.error("--epochs must be positive.")
        cfg["training"]["epochs"] = args.epochs
    if args.no_pretrained:
        cfg["model"]["pretrained"] = False
    train(
        cfg,
        args.data or ROOT / cfg["dataset"]["directory"],
        args.artifact or ROOT / cfg["paths"]["artifact"],
        args.reports or ROOT / cfg["paths"]["reports"] / "training",
        device_for(args.device),
    )


if __name__ == "__main__":
    main()
