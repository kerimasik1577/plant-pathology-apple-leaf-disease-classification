"""The original timm backbone and the notebook's state-dict namespace."""

import timm
import torch
from torch import nn


class PlantClassifier(nn.Module):
    """Match notebook checkpoint keys under backbone.*."""

    def __init__(self, architecture: str, classes: int, *, pretrained: bool) -> None:
        super().__init__()
        self.backbone = timm.create_model(architecture, pretrained=pretrained, num_classes=classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return unnormalized class logits in dataset column order."""
        return self.backbone(inputs)


def device_for(value: str) -> torch.device:
    """Resolve CPU, CUDA, or Apple Metal without silently switching an explicit selection."""
    if value == "auto":
        value = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    if value not in {"cpu", "mps", "cuda"}:
        raise ValueError("Device must be auto, cpu, cuda or mps.")
    if value == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple Metal is unavailable.")
    if value == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable.")
    return torch.device(value)
