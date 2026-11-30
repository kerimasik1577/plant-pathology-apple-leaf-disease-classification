"""Generate a local competition-format CSV without publishing it to Kaggle."""

import argparse
import logging
from pathlib import Path

import pandas as pd

from .data_ingestion import SAFE_ID
from .predict import Predictor
from .settings import ROOT, load_config

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Score the original blind test manifest in its supplied order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "submission.csv")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config()
    scope = config["dataset"]
    path = args.data or ROOT / scope["directory"]
    frame = pd.read_csv(path / scope["test_csv"], dtype=str)
    column = scope["id_column"]
    if list(frame.columns) != [column] or frame.empty:
        raise ValueError("Expected an image_id column in the non-empty blind test manifest.")
    ids = frame[column]
    if (
        ids.isna().any()
        or not ids.is_unique
        or not ids.map(lambda identifier: bool(SAFE_ID.fullmatch(identifier))).all()
    ):
        raise ValueError("Image IDs must be nonempty, unique, and path-safe.")
    predictor = Predictor.load(args.artifact)
    records = []
    for i in range(0, len(ids), 10):
        batch = ids.iloc[i : i + 10]
        files = [path / scope["image_dir"] / (name + scope["extension"]) for name in batch]
        if any(
            not item.is_file() or not 0 < item.stat().st_size <= predictor.image["max_bytes"]
            for item in files
        ):
            raise ValueError("Blind test batch contains a missing, empty, or oversized image.")
        predictions = predictor.predict([item.read_bytes() for item in files])
        records.extend(
            {column: identifier, **result["probabilities"]}
            for identifier, result in zip(batch, predictions, strict=True)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records, columns=[column, *predictor.class_names]).to_csv(args.output, index=False)
    LOGGER.info("Wrote %d unsubmitted predictions to %s", len(records), args.output)


if __name__ == "__main__":
    main()
