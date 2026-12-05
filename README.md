# ClearLung — Chest X-Ray Screening API

An end-to-end medical image screening service built with **PyTorch**, **FastAPI**, **PostgreSQL**, and **Docker** to classify chest X-rays (`NORMAL` vs `PNEUMONIA`) and log clinician feedback.

## Run

1. Place trained weights at `models/best_finetuned.pth`
2. Start the API and PostgreSQL database:
   ```bash
   docker compose up --build
   ```
3. Open the web UI at `http://localhost:8000` (or interactive API docs at `http://localhost:8000/docs`).

Example `curl` request:
```bash
curl -F "file=@sample.jpeg" http://localhost:8000/predict
```

## Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Web interface (`static/index.html`) |
| `GET` | `/health` | Service and model status |
| `POST` | `/predict` | Upload JPEG/PNG X-ray, validate grayscale input (`422` if colourful), predict & save to Postgres |
| `POST` | `/feedback` | Store ground-truth `correct_label` (`NORMAL` \| `PNEUMONIA`) for a prediction ID |
| `GET` | `/predictions` | Fetch the 20 most recent predictions |

## Tests

```bash
# Using local trained weights:
python -m pytest -v

# Or without weights (e.g., CI plumbing check):
ALLOW_RANDOM_WEIGHTS=1 python -m pytest -v
```

## Data Split (Leak-Free, Patient-Grouped)

The Kaggle Chest X-Ray dataset (`paultimothymooney/chest-xray-pneumonia`) ships with only 16 images in `val/` (8 Normal, 8 Pneumonia) and multiple scans per patient (`5,232` images across `2,650` unique patients in `train + val`, ~`1.97` images/patient).

To avoid patient-level data leakage and build a reliable validation set:
- Combined `train + val` (`5,232` images) and extracted patient IDs from filenames (`personXXXX` for Pneumonia, `IM-XXXX` for Normal).
- Performed an 80/20 **patient-grouped, stratified split** (`seed=42`):
  - **Train:** `4,175` images (`2,119` patients)
  - **Validation:** `1,057` images (`531` patients)
  - **Shared patients between Train & Val:** `0`
- Kept the official `test/` folder (`624` images: `234` Normal, `390` Pneumonia) untouched for final evaluation.

## Model & Inference Contract

- **Architecture:** `torchvision.models.resnet18` with `model.fc = nn.Linear(512, 2)`
- **Class Mapping:** `0 = NORMAL`, `1 = PNEUMONIA`
- **Input Transforms (must match training/validation):**
  1. Convert to `"RGB"` (`img.convert("RGB")`, since many X-rays are single-channel `"L"`)
  2. `transforms.Resize((224, 224))`
  3. `transforms.ToTensor()`
  4. `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`

## Honest Evaluation Results (Test Set: 624 Images)

- **Checkpoint selection:** Both checkpoints (`best_baseline.pth` at Epoch 5, val loss `0.1113`; `best_finetuned.pth` at Epoch 2, val loss `0.0490`) were chosen solely by **lowest validation loss**. No training or checkpoint decisions used the `test/` set.
- **Class weights (`[2.85, 1.0]`):** Computed from the training split imbalance (`n_pneumonia / n_normal` ≈ `2.8479`) so `NORMAL` mistakes are penalized equally to `PNEUMONIA` mistakes during training.
- **Test set usage:** The `test/` set (`624` images) was evaluated after training for baseline metrics, fine-tuned metrics, ROC curve comparison, and the descriptive recall-target table below.

| Model | Confusion Matrix (`[[TN, FP], [FN, TP]]`) | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen Baseline** (`fc` only, 5 epochs) | `[[104, 130], [4, 386]]` | `0.7853` | `0.7481` | `0.9897` | `0.4444` | `0.8521` | `0.9434` |
| **Fine-Tuned (`layer4` + `fc`) + Class Weights (`[2.85, 1.0]`)** | `[[138, 96], [2, 388]]` | **`0.8429`** | **`0.8017`** | **`0.9949`** | **`0.5897`** | **`0.8879`** | `0.9247` |

**Takeaway:** Fine-tuning `layer4` with class weights improved test specificity from `44.4%` to `59.0%` at `99%+` recall (`0.9897` → `0.9949`). ROC-AUC was slightly lower (`0.9247` vs `0.9434`) because the ROC curves cross: the baseline ranks better at very low false-positive rates (`FPR < 0.12`), while the fine-tuned model outperforms in the high-recall screening region (`Recall >= 0.95`):

| Recall Target (Test Set) | Baseline Specificity | Fine-Tuned Specificity |
| :--- | :---: | :---: |
| **≥ 0.95** | `0.748` | **`0.795`** |
| **≥ 0.98** | `0.547` | **`0.722`** |
| **≥ 0.99** | `0.355` | **`0.658`** |

*Note: These are descriptive operating points read from the test ROC curve, not deployable thresholds.*

### Limitations
- **Validation-to-test shift (not leakage):** Even with `0` shared patients between Train (`2,119` patients) and Validation (`531` patients, `1,057` images), validation specificity (`0.985` at threshold `0.491`) drops to `0.5855` on Kaggle's `test/` set (`0.5897` at `0.50`). This is consistent with the known train-to-test distribution shift in this dataset, so the validation split cannot reliably tune a threshold for `test/`, and the deployed API keeps the default **`0.50`** threshold.
- **High false-positive rate & confidence clustering:** At `0.50`, the model flags roughly 4 in 10 healthy test X-rays (`96 / 234` false positives), and the fine-tuned ROC curve shows a visible vertical step near `FPR ≈ 0.10` (suggesting probability overconfidence/clustering that would benefit from temperature scaling or calibration).
- **No out-of-distribution detection:** The model has no out-of-distribution detection: non-X-ray images can receive confident predictions. A colour-based input check reduces this by rejecting colourful images, but cannot catch grayscale non-X-ray photos; a third `"NOT_XRAY"` class or OOD detector is future work.
- **Single dataset & not for clinical use:** Trained and evaluated only on `paultimothymooney/chest-xray-pneumonia`. Educational API only—not a diagnostic medical device.
