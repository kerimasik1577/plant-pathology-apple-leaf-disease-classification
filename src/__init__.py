"""Notebook-compatible apple leaf image classification pipeline."""

import os

# Training and serving use pinned packages and do not need an import-time update check.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
