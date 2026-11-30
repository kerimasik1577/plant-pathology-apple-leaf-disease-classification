# Apple Leaf Disease Classification

An end-to-end image classification project for the **Plant Pathology 2020 – FGVC7** challenge. A fine-tuned EfficientNet-B0 maps one apple leaf image to four classes: **healthy**, **multiple diseases**, **rust**, and **scab**. The repository contains the original research notebook, reproducible training and evaluation commands, a FastAPI service, and a Streamlit demo.

**[Open the live browser demo](https://kerimasik1577.github.io/plant-pathology-apple-leaf-disease-classification/)** · [Quickstart](#quickstart) · [Training and data](#training-and-data) · [Demo screenshots](#demo-screenshots) · [Model results](#model-results) · [API](#api) · [Project structure](#project-structure)

> **Research demo:** Softmax scores are not calibrated probabilities of disease. The model assumes an apple leaf and does not detect unrelated inputs or all possible conditions. It is not a substitute for field diagnosis or treatment decisions.

## Live browser demo

Choose **Try a sample** or upload up to 10 JPEG or PNG photos, then review the
top class and the four model scores. The photos stay in your browser. Use a
recent browser with WebAssembly support; the first prediction downloads the
model and its runtime.

```mermaid
flowchart LR
    A["Original EfficientNet-B0 checkpoint"] --> B["Checksum and ONNX export"]
    B --> C["PyTorch / WASM score comparison"]
    C --> D["GitHub Pages"]
    D --> E["ONNX Runtime Web in the browser"]
    F["Local leaf photos"] --> E
    E --> G["Class and four scores"]
```

GitHub Actions exports the original, unquantized weights and checks numerical
parity before deployment. The web app follows the Python pipeline's class order,
256×256 bilinear resize, ImageNet normalization and softmax. Browser decoding and
rounding can produce small score differences; the deployment checks one real
sample and also compares raw logits on deterministic tensors. These checks do not
replace validation-set metrics. GitHub Pages serves the static demo only; the
FastAPI and Streamlit services are available separately in the local setup.

## Quickstart

Use Python 3.12 or Docker with the Compose plugin. A checkpoint is required for predictions. Retrain (instructions below) or restore the original notebook checkpoint locally from this repository's Git history. The original PyTorch binary remains in Git history and is not committed to the current tree.

```bash
mkdir -p models
git show 49e184e2c1db88dc5d48d426c7921a3878c91b3e:best_plant_model.pth > models/apple-leaf.pt
```

The release-tree default path is `models/apple-leaf.pt` for either checkpoint format. The notebook checkpoint's SHA-256 is `47e33f179a965a3ececd25f952c6fd1c067ab9f083685f43280c85cfbab8f896`. If the object is missing in a shallow clone, use a full clone of this repository. Inference loads trusted weights only; use checkpoints from sources you trust.

### Docker

```bash
docker compose up --build
```

- [Streamlit](http://127.0.0.1:8501) accepts image uploads and shows the four class scores.
- [FastAPI Swagger UI](http://127.0.0.1:8000/docs) can submit a single image or a batch.
- [Model readiness](http://127.0.0.1:8000/ready) returns 200 when the checkpoint is loaded. If it is missing, the API starts but does not return predictions; mount a checkpoint and restart it.

The images run as non-root. Compose exposes ports only on localhost and mounts models read-only. Neither the competition dataset nor weights are baked into the images.

### Without Docker

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
uvicorn api.main:app
# In a second shell, with the same virtual environment active:
streamlit run app/streamlit_app.py
```

### Streamlit Community Cloud

For a one-service hosted demo, select Python 3.12 and the entry point
`hosted/cloud_demo.py`. It uses the same classifier in the Streamlit process,
rather than requiring a separate publicly exposed API. It retrieves the
public historical checkpoint from its pinned Git commit, verifies SHA-256
before loading it, and caches the CPU model. No Kaggle data or credentials
are needed for inference. The two-service Docker setup remains available for local use.

## Demo screenshots

### Live browser demo

![Live browser demo showing the sample apple leaves, predicted class, and four model scores](docs/images/pages-live.webp)

### Local Streamlit and FastAPI

The running Streamlit app sends the uploaded photos to FastAPI, which loads the original EfficientNet-B0 checkpoint. The screenshots show model scores, not confirmed diagnoses or a validation benchmark.

**Single-image prediction and four class scores**

![Streamlit apple-leaf classifier displaying an upload preview, a predicted class, and four model scores](docs/images/streamlit-single.webp)

<details>
<summary>Batch upload and side-by-side scores</summary>

![Streamlit batch classification showing two uploaded versions of a photo and one score row per file](docs/images/streamlit-batch.webp)

</details>

Demo photo: [Apple leaves.jpg](https://commons.wikimedia.org/wiki/File:Apple_leaves.jpg) by Unuplusunu, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The batch uses the original image and its resized preview to demonstrate the upload flow. No Kaggle photos are included.

## Training and data

Obtain the archive from the [official Kaggle competition data page](https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7/data), subject to its [rules](https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7/rules). Sign in and accept the terms in Kaggle yourself. Extract the files locally; no Kaggle credentials are needed by the app. The repository and CI do not include the dataset.

```text
data/raw/
├── train.csv    # image_id,healthy,multiple_diseases,rust,scab
├── test.csv     # image_id only; competition test labels are not supplied
└── images/
    ├── Train_0.jpg
    ├── Test_0.jpg
    └── ...
```

```bash
python -m src.train
python -m src.evaluate
python -m src.submit    # optional: writes a local, unsubmitted submission.csv
```

The default trainer uses MPS, CUDA or CPU in that order when available, or choose `--device cpu`, `--device mps` or `--device cuda`. Pretrained backbone weights require an initial download. For a deliberately limited software smoke test use `--no-pretrained --epochs 1` and a separate `--artifact` path; do not serve that checkpoint as a trained classifier.

- **Input contract.** The labeled CSV must have unique image IDs and one-hot labels in the four competition classes. The pipeline refuses missing images and checks for exact duplicate image bytes across the split.
- **Preprocessing.** OpenCV RGB decode, 256×256 linear resize, ImageNet mean/standard deviation, and CHW float32 tensors. Inference and validation share the deterministic transform. Only training uses geometric/color augmentation and coarse dropout. The original notebook log shows that Albumentations ignored its obsolete dropout arguments; the refactor explicitly uses the effective defaults for the installed API generation instead of applying those obsolete values.
- **Fit.** Seed-42 stratified 80/20 train/validation split, pretrained `tf_efficientnet_b0.ns_jft_in1k` (the modern name of the notebook's alias), inverse-frequency cross-entropy weights fit on the training fold, AdamW with learning rate 5e-4 and weight decay 1e-4, cosine annealing to 1e-6, 10 epochs, batch size 16. The best validation macro one-vs-rest ROC-AUC determines the saved checkpoint.
- **Artifacts.** The trainer saves the state dict, class order, and deterministic transform metadata together. Evaluation writes metrics JSON, a confusion matrix, and one-vs-rest ROC curves under `reports/`. Random seeds are set locally, but reproducibility across GPU/CPU kernels does not imply bitwise identical retraining.

## Model results

These are stored outputs from the [original notebook](plant_pathology_classification.ipynb), **not new measurements**. The notebook shows 1,456 training images, 365 labeled validation images and 1,821 competition test images. Its selected epoch was 9.

| Historical result | Validation loss | Accuracy | Macro OvR ROC-AUC |
|---|---:|---:|---:|
| Selected checkpoint (epoch 9) | 0.4129 | 93.42% | **0.9797** |
| Final epoch (epoch 10) | 0.4428 | 93.97% | 0.9769 |

The original weights can be loaded for inference. A fresh accuracy/AUC comparison requires the same labeled images and split; the unlabeled competition test set cannot be scored locally. Do not read a validation metric as field accuracy or leaderboard performance.

## API

| Endpoint | Input or response |
|---|---|
| `GET /health` | Process status and whether it loaded a checkpoint |
| `GET /ready` | 200 if model is loaded, otherwise 503 |
| `POST /predict` | One `file` multipart field; top label, confidence score, and four named scores |
| `POST /predict-batch` | Repeated `files` multipart field; ordered predictions for up to 10 images |

```bash
curl --fail-with-body -F 'file=@leaf.jpg' http://127.0.0.1:8000/predict
curl --fail-with-body -F 'files=@leaf1.jpg' -F 'files=@leaf2.png' http://127.0.0.1:8000/predict-batch
```

Use JPEG or PNG images with correct MIME types. Uploads are bounded to 12 MiB per file, a 32 MiB batch request body, and 30 million pixels per image. Invalid images are rejected rather than scored. Images and scores are not persisted by the demo. For external deployment, add authenticated access, TLS, rate limiting, and monitoring appropriate to the workload.

## Project structure

```text
config/config.yaml                   # Class order, image settings, fit recipe and paths
data/raw/                            # User-provided competition files (ignored)
models/                              # Local original or trained checkpoint (ignored)
src/
  data_ingestion.py                  # Labels and stratified split
  preprocessing.py                   # Bounded decoding and image transforms
  model.py                           # Original timm backbone and device selection
  train.py                           # Fit and select checkpoint
  evaluate.py                        # Accuracy, ROC-AUC, F1 and diagnostic plots
  predict.py                         # Trusted checkpoint and batch inference
  submit.py                          # Local Kaggle-format export
api/main.py                          # FastAPI upload endpoints
app/streamlit_app.py                 # Interactive image upload and score display
hosted/                              # Streamlit entry point and ONNX export tools
web/                                 # Browser demo, sample image and WASM checks
.github/workflows/pages.yml           # Verified export and GitHub Pages deployment
tests/                               # Pipeline and API checks
Dockerfile.api / Dockerfile.ui       # Slim server and UI images
docker-compose.yml                   # Local two-service demo
plant_pathology_classification.ipynb # Preserved experiment
sample_submission.csv                # Original competition output schema
```
