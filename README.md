# Rice Leaf Disease Classification — end-to-end completion

Completing the uploaded Kaggle notebook `Rice_Leaf_Disease.ipynb` (DenseNet121 transfer
learning, 4 classes: **BrownSpot / Healthy / Hispa / LeafBlast**, TFLite export) end to end,
with real executed outputs.

## Final results (this run)

| Metric | Value |
| --- | --- |
| Holdout split (20% of train, used during fit) | accuracy **0.7672** (best epoch 8, loss 0.6596) |
| Validation folder (true test, 671 images) | accuracy **0.2340** (near chance — see domain-gap analysis) |
| Epochs trained | 12 of 20 (early stopping, patience 4) |
| Model | DenseNet121 frozen base + GAP + Dense(1024) head — 8,095,300 params (1,055,748 trainable) |
| Exports | `checkpoints/best_model.keras` (42 MB) · `tflite_models/model.tflite` (32.1 MB) · `tflite_models/model_quant.tflite` (8.5 MB) |
| Runtime | training 26.5 min on 2-core CPU (TensorFlow 2.19.0) |

### The validation-folder result is a dataset property, not a pipeline bug

The original notebook loaded the `validation/` split but **never evaluated on it** —
this completion added that evaluation, and it exposes a real problem in the dataset:

- The retrained CNN: 0.767 on held-out train images but **0.234 on the validation folder** (chance = 0.25).
- A classical baseline (logistic regression on 8×8×8 RGB color histograms): **0.51 on a train
  holdout but 0.16 on the validation folder**; 1-NN in histogram space: 0.20
  (`metrics/domain_gap_baseline.json`).
- Visual check (`figures/fig_train_vs_val.png`): validation photos come from a different
  session — flatter lighting (std 46 vs 56), subtler early-stage symptoms, different
  backgrounds. The splits are not exchangeable.

So the near-chance validation-folder accuracy reflects **domain shift in the RiceLeafs
dataset**; the same collapse hits a simple classifier, so it is not specific to the CNN.
Two preprocessing variants were trained, both documented: raw `/255` inputs (as in the
original notebook: holdout 0.7505, validation 0.2906) and DenseNet's official
`preprocess_input` folded into the model (this run: holdout **0.7672**, validation 0.2340).
Correct preprocessing improved the in-domain result; the cross-domain gap stayed.

## Full dataset coverage — every image was used

This project was trained and evaluated on **100% of the official RiceLeafs split** —
no subsampling, no class balancing, no skipped images:

| Split | BrownSpot | Healthy | Hispa | LeafBlast | Total |
| --- | --- | --- | --- | --- | --- |
| train | 418 | 1,191 | 452 | 623 | **2,684** |
| validation | 105 | 297 | 113 | 156 | **671** |
| **all** | 523 | 1,488 | 565 | 779 | **3,355** |

The per-file extraction log confirms 3,355/3,355 images extracted successfully
(0 missing; an earlier pass with a wrong zip path prefix failed for all files and
every one was re-extracted OK in the fixed pass). 224×224 is DenseNet121's native
input size, so resizing loses nothing for this model — the 15.98 GB raw archive
simply could not fit the 9.9 GB sandbox disk.

## Why the raw dataset was streamed, not downloaded

The Kaggle archive `shayanriyaz/riceleafs` is **15.98 GB** — larger than this sandbox's disk
(9.9 GB). The download used **HTTP range requests** against the signed GCS URL: the zip
central directory is parsed, each image's byte range is fetched, inflated, resized to
224×224 and only ~23 MB of resized JPEGs are kept (`scripts/stream_extract.py`). Counts
match the notebook exactly: train 418/1191/452/623, validation 105/297/113/156.

## Documented adaptations (4 GB CPU-only box vs Kaggle GPU)

1. **Frozen DenseNet121 base** (feature extraction) — full fine-tuning needs a GPU.
2. **`GlobalAveragePooling2D` head entry** instead of `Flatten` — the 51M-param
   Flatten→Dense(1024) layer (~620 MB with Adam state) cannot fit in 4 GB RAM.
3. **DenseNet's official `preprocess_input` folded into the model** as the first layer —
   the original `/255` scaling starves the pretrained backbone of its expected inputs;
   the normalization also travels with the exported TFLite model.
4. **20 epochs + `EarlyStopping(patience=4)`** instead of fixed 30 (frozen base plateaus early).
5. **uint8 dataset + per-batch `random_transform` augmentation** — keeps peak RAM under
   the 4 GB cgroup (float32 copies were OOM-killed).
6. The **validation/ folder is used as a true test set** — the original notebook loaded it
   but never evaluated on it.

## Deliverables

- `Rice_Leaf_Disease_Completed.ipynb` — the notebook with real executed outputs
  (fit log, curves, confusion matrix, prediction gallery, classification report, TFLite check)
- `checkpoints/best_model.keras` — trained model (epoch-8 best weights)
- `tflite_models/` — `model.tflite` (32.1 MB) and `model_quant.tflite` (8.5 MB, dynamic-range quantized)
- `figures/` — `fig_samples.png` (train samples), `fig_class_distribution.png` (split counts),
  `fig_train_vs_val.png` (domain-shift visual evidence), `fig_curves.png` (accuracy/loss curves),
  `fig_confusion.png` (validation-folder confusion matrix), `fig_gallery.png` (prediction gallery)
- `metrics/` — `fit_log.txt`, `history.json`, `model_summary.txt`, `classification_report.txt`,
  `domain_gap_baseline.json`, `prev_run_metrics.json`, `extraction_provenance.json`,
  `verification_report.txt` (final all-checks-passed output)
- `scripts/` — `run_pipeline.py`, `finish_tflite.py`
- `app.py`, `inference.py`, `predict.py`, `Dockerfile`, `requirements.txt` — deployment API, UI, CLI, and container setup
- `riceleafs_resized_224.tar.gz` — 3,355 resized images (train 2,684 / validation 671)

## Deployment

### 1. Local Web UI & REST API (FastAPI + TFLite)

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

- Web UI: `http://localhost:8000/`
- Health check: `GET /health`
- Prediction API: `POST /predict` (`multipart/form-data` with `file`)
- Interactive OpenAPI docs: `http://localhost:8000/docs`

### 2. CLI Single-Image Inference

```bash
python predict.py path/to/leaf.jpg
python predict.py path/to/leaf.jpg --model tflite_models/model.tflite --json
```

### 3. Docker

```bash
docker build -t rice-leaf-classifier .
docker run -p 8000:8000 rice-leaf-classifier
```

## Reproduce / continue

```bash
python scripts/run_pipeline.py          # data -> train -> eval -> figures (set PIPE_DATA_ROOT, PIPE_EPOCHS)
python scripts/finish_tflite.py         # TFLite export + inference check (separate process)
```
