# AGENTS.md — Project Context

Context file for AI agents working on this repository. Read this before any task.

## Project

- **Name:** Machine-Learning-Proyecto-Final
- **Course:** Módulo de Deep Learning (UMSS)
- **Kind:** Final group project (3–5 students), due **2026-12-12**.
- **Selected topic:** #3 — *Classification of medical records using numeric features*.
- **Task:** Binary classification of tabular clinical records with a neural network (MLP) in PyTorch, comparing at least two configurations.

## Goal

Demonstrate the ability to build, train, evaluate and interpret a neural network applied to a concrete problem. Grading values **understanding and correct implementation/evaluation**, not only accuracy. Every design decision must be explainable.

## Datasets

### Primary — no download required
- **Breast Cancer Wisconsin (Diagnostic)** via `sklearn.datasets.load_breast_cancer()`.
- 569 samples, 30 numeric features, binary target (malignant = 1, benign = 0).
- Class balance: 212 malignant, 357 benign.

### Secondary — optional, cross-dataset validation
- **Heart Disease UCI (Cleveland)** — 303 rows, 13 features, binary target.
- Download: <https://archive.ics.uci.edu/static/public/45/heart+disease.zip>
- File of interest: `processed.cleveland.data` (missing values encoded as `?`).

### Fallbacks
- **Pima Indians Diabetes** — 768 rows, 8 features.
  - <https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv>
  - <https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.names>
- **CDC Diabetes Health Indicators** — 253k rows, 21 features (large; only if the project needs scale).
  - <https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators>

## Tech stack

- Python 3.12 (managed with `uv`)
- PyTorch — MLP model, training loop
- scikit-learn — preprocessing, metrics, baseline models
- pandas, numpy, matplotlib, seaborn
- Jupyter Lab (Google Colab as fallback)
- Optional demo: Gradio or Streamlit

## Repository layout

```
.
├── AGENTS.md              # This file
├── README.md
├── requirements.txt
├── docs/                  # Plan, problem/dataset description, conclusions
├── data/raw/              # Raw datasets (git-ignored)
├── notebooks/             # Final executable, documented notebook (deliverable)
├── src/                   # Reusable code: data.py, model.py, train.py, evaluate.py
└── demo/                  # Live demo
```

## Conventions

- **Language:** code, comments, commit messages and agent-facing docs in English; course-facing deliverables (notebook narrative, problem description, conclusions) in neutral/professional Spanish.
- **Reproducibility:** fixed `SEED = 42` everywhere; save train/val/test splits and model checkpoints.
- **Leakage guard:** fit scalers/encoders on the training split only; never touch the test set before final evaluation.
- **Splits:** stratified `train/val/test` (70/15/15).
- **Tracking:** every experiment records its config (architecture, optimizer, LR, epochs, seed) and metrics.
- **Commits:** Conventional Commits; no AI attribution.

## Commands

```bash
uv venv
uv pip install -r requirements.txt
uv run jupyter lab
```

## Deliverables checklist (teacher's requirements)

- [ ] Executable, documented notebook
- [ ] Problem and dataset description
- [ ] Neural model implemented and trained
- [ ] Loss function and optimizer justified
- [ ] Metrics and visualizations
- [ ] Comparison of at least two configurations
- [ ] Conclusions and limitations
- [ ] Live demo / presentation

## Non-goals

- No image or text data — tabular numeric features only.
- No production deployment or infrastructure.
- No unrequested third-party datasets.
