"""Export the original trained model for the browser, and verify score parity."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from src.predict import Predictor


def export(checkpoint: Path, output: Path, expected: str) -> None:
    """Check the original weights, export a CPU graph and validate against PyTorch."""
    with checkpoint.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected checkpoint hash.")
    torch.set_num_threads(1)
    predictor = Predictor.load(checkpoint)
    size = predictor.image["size"]
    rng = torch.Generator().manual_seed(42)
    example = torch.zeros(1, 3, size, size)
    output.mkdir(parents=True, exist_ok=True)
    graph = output / "apple-leaf.onnx"
    torch.onnx.export(
        predictor.model,
        (example,),
        str(graph),
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
    maximum_error = 0.0
    for sample in [example, *(torch.rand(example.shape, generator=rng) * 5 - 2 for _ in range(8))]:
        with torch.inference_mode():
            original = predictor.model(sample).numpy()
        (portable,) = session.run(["logits"], {"image": sample.numpy()})
        np.testing.assert_allclose(portable, original, rtol=1e-4, atol=1e-4)
        maximum_error = max(maximum_error, float(np.max(np.abs(portable - original))))
    (output / "model.json").write_text(
        json.dumps(
            {
                "labels": predictor.class_names,
                **{
                    key: predictor.image[key]
                    for key in ("size", "mean", "std", "max_bytes", "max_pixels")
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Maximum absolute logit error on 9 tensors: {maximum_error:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.sha256)
