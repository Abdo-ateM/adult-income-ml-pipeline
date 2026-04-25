# Adult Income Machine Learning Pipeline

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Status](https://img.shields.io/badge/status-active-success)

A clean **end-to-end tabular machine learning pipeline** that predicts whether a person earns **> $50K/year** using the **UCI Adult (Census Income) dataset**.

This repository is intentionally structured like a **junior ML engineer** project:
- clean repo structure (`src/`, `run_pipeline.py`)
- reproducible training/evaluation (fixed seed)
- proper preprocessing (`Pipeline` + `ColumnTransformer`)
- cross-validation + hold-out evaluation
- saved artifacts (metrics + model + confusion matrix)

---

## Quickstart

### 1) Put the dataset files here
Place the two raw files in:

```
data/raw/adult.data
data/raw/adult.test
```

If you don’t have them yet, they are available from UCI (direct files):
- `adult.data`: https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
- `adult.test`: https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test

> **Note:** Raw data and generated artifacts are meant to stay local (ignored by git).

### 2) Create and activate an environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3) Install dependencies
```bash
pip install -r requirements.txt
```

### 4) Run the full pipeline
```bash
python3 run_pipeline.py
```

---

## Project Structure

```
income-ml-pipeline/
├─ data/
│  └─ raw/                  # adult.data + adult.test (not committed)
├─ notebooks/               # exploration / scratch work
├─ outputs/                 # generated artifacts (not committed)
├─ src/                     # reusable python modules
│  ├─ data_processing.py
│  ├─ train.py
│  ├─ evaluate.py
│  └─ config.py             # seed, split, folds
├─ run_pipeline.py          # one-command runner
├─ requirements.txt
├─ README.md
└─ .gitignore
```

---


## Why this project is useful for an ML portfolio

This project demonstrates practical ML engineering habits that are useful in open-source work:

- reproducible training pipeline
- leakage-safe preprocessing with `ColumnTransformer`
- model comparison using cross-validation
- metrics and confusion-matrix artifacts
- clean separation between data loading, training, and evaluation code

## What the Pipeline Does

### 1) Data loading
- Loads `adult.data` and `adult.test`
- Cleans the target label (removes trailing `.` in test set)

### 2) Preprocessing (leakage-safe)
Uses a `ColumnTransformer` to apply separate preprocessing:

**Numerical**
- median imputation
- standard scaling

**Categorical**
- most-frequent imputation
- one-hot encoding (`handle_unknown="ignore"`)

### 3) Models
Two models are trained and compared:
- **Logistic Regression** (baseline, interpretable)
- **Random Forest** (non-linear, stronger capacity)

### 4) Evaluation
- **5-fold cross-validation** for robust comparison
- **hold-out test evaluation** (stratified split)
- confusion matrix saved as an artifact

---

## Results (example run)

> Results can vary slightly across machines/runs. The values below are from a sample run on this repo.

### Cross-validation (Accuracy)
| Model | CV Accuracy (mean ± std) |
|------|---------------------------|
| Logistic Regression | **0.8513 ± 0.0020** |
| Random Forest | **0.8527 ± 0.0027** |

### Hold-out test split (Classification Report)
Overall **accuracy: 0.86**

- `<=50K`: precision **0.89**, recall **0.93**, f1 **0.91**
- `>50K`: precision **0.73**, recall **0.63**, f1 **0.68**

---

## Evaluation Discussion (Short)

- Both models achieve similar cross-validation accuracy (~0.85). Random Forest is slightly higher, but less interpretable.
- On the test set, performance is stronger for the **majority class (`<=50K`)** than the **minority class (`>50K`)**, which is expected given class imbalance.
- The `>50K` recall (~0.63) indicates the model misses a portion of high-income cases.
- Improvements worth exploring:
  - `class_weight="balanced"` / cost-sensitive training
  - threshold tuning (optimize precision/recall trade-off)
  - additional metrics (ROC-AUC / PR-AUC)
  - feature importance + error slicing (by demographic groups)

---

## Generated Artifacts

After running `python3 run_pipeline.py`, the project generates artifacts in:

```
outputs/
├─ metrics.json
├─ model.joblib
└─ confusion_matrix.png
```

The repository keeps lightweight sample outputs such as `metrics.json` and `confusion_matrix.png`. Large model binaries such as `model.joblib` are ignored by git because they can be regenerated from the pipeline.

---

## Reproducibility

Key controls:
- fixed random seed in `src/config.py`
- stratified train/test split to preserve class proportions
- pipeline-based preprocessing to prevent leakage

---

## Technologies

- Python 3.11+
- pandas, numpy
- scikit-learn
- matplotlib
- joblib

---

## Future Improvements (Roadmap)

If you want to extend this to “production-ready”:
- Hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`)
- Calibration + probability quality checks
- Model explainability (Permutation Importance / SHAP)
- Add unit tests for `src/` modules
- Add CLI options (`--seed`, `--model`, `--cv-folds`)
- Deploy as a small inference API (FastAPI)

---

## Author

**Abdelrahman Abdelgalil**  
ML / Data Science student focused on practical ML systems and open-source contributions.
