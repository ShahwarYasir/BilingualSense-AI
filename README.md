<div align="center">

# BilingualSense AI

**Roman Urdu / English code-mixed sentiment analysis, comparing a TF-IDF baseline, a feed-forward ANN and a BiLSTM, served through Streamlit.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Datasets-FFD21E?logo=huggingface&logoColor=black)
![Colab](https://img.shields.io/badge/Trained%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Course](https://img.shields.io/badge/Course-ANN%20%26%20Deep%20Learning-blueviolet)
![Status](https://img.shields.io/badge/status-complete-brightgreen)
![Best test Macro-F1](https://img.shields.io/badge/Best%20test%20Macro--F1-0.783-brightgreen)
![Language](https://img.shields.io/badge/Language-Roman%20Urdu%20%2F%20English-0A8F6A)

**[Live demo](https://bilingualsense-ai.streamlit.app/)** · [Results](#results) · [Data](#data) · [Quick start](#quick-start) · [Using the models](#using-the-models) · [Limitations](#limitations)

</div>

---

## Overview

BilingualSense AI classifies short Roman Urdu / English messages as **Negative, Neutral or Positive**. The project is an end-to-end applied deep-learning workflow: audit a real dataset, build a leak-free preprocessing and split pipeline, train and compare three model families on identical held-out rows, evaluate on an independent human-labeled set, and deploy real inference in a Streamlit app.

| | |
|---|---|
| **Task** | 3-class sentiment (Negative / Neutral / Positive) |
| **Language** | Roman Urdu (Latin script) with natural English mixing. Urdu script is **not** supported |
| **Models** | TF-IDF + Logistic Regression, TF-IDF + feed-forward ANN, BiLSTM |
| **Headline metric** | Macro-F1 (selected on validation, reported on untouched test sets) |
| **Not a crisis detector** | No risk labels exist in the data, so no crisis-detection claim is made |

Full proposal: [`docs/BilingualSense_AI_Parallel_Work_Proposal.pdf`](docs/BilingualSense_AI_Parallel_Work_Proposal.pdf) · Hand-off notes: [`HANDOFF.md`](HANDOFF.md)

## Project status

| Area | Owner | Status |
|---|---|---|
| Dataset audit, cleaning and shared splits | Member 01 | Complete |
| TF-IDF + Logistic Regression baseline and ANN / MLP | Member 01 | Complete |
| BiLSTM model, training, predictor and evaluation | Member 02 | Complete |
| Streamlit analyzer and model performance dashboard | Member 02 | Complete |
| Three-model comparison reports | Shared | Complete |

## Pipeline

```mermaid
flowchart LR
    A["Main corpus<br/>134,053 rows"] --> C["Remove rows whose text is in Sharf,<br/>then clean + dedupe<br/>85,922 rows"]
    B["Sharf human-labeled set<br/>20,229 rows"] --> D["Clean + dedupe<br/>19,475 rows<br/>(external test)"]
    D -. "texts to exclude" .-> C
    C --> E["Stratified 80/10/10<br/>train / val / test"]
    E --> F["TF-IDF + LogReg"]
    E --> G["TF-IDF + ANN"]
    E --> H["BiLSTM"]
    F --> I["Evaluate: test + external"]
    G --> I
    H --> I
    I --> J["Streamlit app"]
```

## Data

| Role | Dataset | Notes |
|---|---|---|
| Train / val / test | [Inferencelab/RomanUrdu-NLP-Sentiment-Corpus](https://huggingface.co/datasets/Inferencelab/RomanUrdu-NLP-Sentiment-Corpus) | 134,053 raw rows; labels LLM-assisted, human-validated |
| External test | Roman Urdu Data Set, Z. Sharf ([UCI id 458](https://archive.ics.uci.edu/dataset/458), CC BY 4.0; HF `community-datasets/roman_urdu`) | 20,229 raw rows; human-labeled |

Almost all of Sharf's texts also appear in the main corpus, so every main row whose normalised text occurs in Sharf is **removed from main** before splitting. The external set therefore shares no text with train, validation or test. The full audit, counts and the discarded first design are in [`reports/dataset_audit.md`](reports/dataset_audit.md).

Shared preprocessing in `src/preprocessing/clean.py` applies Unicode NFKC normalization and lowercasing, replaces URLs and mentions with `<url>` and `<user>`, reduces repeated-letter runs, and collapses whitespace while keeping negation, punctuation and emojis. Processed CSVs have the columns `row_id`, `text`, `norm` and `label`; model vectorizers and the BiLSTM vocabulary are fit on training text only.

| Split | Rows | Negative | Neutral | Positive |
|---|---|---|---|---|
| train | 68,737 | 29,508 | 23,257 | 15,972 |
| val | 8,592 | 3,689 | 2,907 | 1,996 |
| test | 8,593 | 3,689 | 2,907 | 1,997 |
| external_test | 19,475 | 5,232 | 8,434 | 5,809 |

Splits are stored as row-ID lists (`data/splits/*_ids.json`), seed 42, stratified 80/10/10. Vectorizers are fit on train only.

## Results

All three models predict **Negative**, **Neutral** or **Positive**. Model configurations were selected using validation Macro-F1; neural-network epochs were selected on validation Macro-F1 as well. The held-out `test` and `external_test` splits were evaluated after selection. These tables are generated from the per-model metrics in `reports/` by `python -m scripts.compare_models`; the full split-level comparison is in [`reports/model_comparison.md`](reports/model_comparison.md).

**Accuracy**

| Model | Validation | Test | External test |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.7727 | 0.7684 | 0.5754 |
| TF-IDF + ANN (MLP) | 0.7714 | 0.7713 | 0.5853 |
| BiLSTM | **0.7871** | **0.7895** | **0.5982** |

**Macro-F1**

| Model | Validation | Test | External test |
|---|---:|---:|---:|
| TF-IDF + Logistic Regression | 0.7639 | 0.7616 | 0.5751 |
| TF-IDF + ANN (MLP) | 0.7622 | 0.7641 | 0.5861 |
| BiLSTM | **0.7792** | **0.7829** | **0.5967** |

BiLSTM has the highest observed accuracy and Macro-F1 among these three models on each reported split. External-test scores are substantially lower than validation and in-domain test scores, indicating a **generalization gap** on the separately sourced, human-labeled Sharf set. The dataset sources also differ in label practices and class balance, so the external results should be interpreted in that context.

**Test and external-test per-class F1**

| Model | Split | Negative | Neutral | Positive |
|---|---|---:|---:|---:|
| TF-IDF + Logistic Regression | Test | 0.8083 | 0.7399 | 0.7368 |
| TF-IDF + ANN (MLP) | Test | 0.8159 | 0.7332 | 0.7432 |
| BiLSTM | Test | 0.8272 | 0.7672 | 0.7543 |
| TF-IDF + Logistic Regression | External test | 0.5757 | 0.5781 | 0.5714 |
| TF-IDF + ANN (MLP) | External test | 0.5898 | 0.5702 | 0.5983 |
| BiLSTM | External test | 0.5980 | 0.6107 | 0.5814 |

The existing paired bootstrap analysis compares ANN with the baseline only: the main-test difference is +0.002 (95% CI [-0.005, +0.010]); the external-test difference is +0.011 (95% CI [+0.006, +0.016]). It does not establish statistical significance for comparisons involving the BiLSTM. These intervals reflect test-sample randomness only; each model was trained once (seed 42).

### Findings

- On the in-domain splits, all three models are close; the BiLSTM has the highest observed aggregate scores in these runs.
- **In-domain, the ANN and the baseline are tied.** The ANN overfits after about 2 epochs on 50k sparse TF-IDF features, so extra capacity buys little.
- **Scores fall about 19 points on the external set.** Sharf's human labels and the main corpus's labels agree on only about 75.5% of the texts they share (mostly Sharf-Neutral texts labeled Negative or Positive in main), and the class mix differs (main 43% Negative, external 43% Neutral). Read 0.58 as the score under a different annotation standard, not as the model's "true accuracy".
- **The baseline and ANN over-predict Negative on external text** (about 36-37% of predictions vs 27% true) and under-predict Neutral (Neutral recall 0.52 for LogReg, 0.48 for the ANN).
- **The ANN's external gain** comes from higher Positive recall (0.56 to 0.63) and Negative recall (0.68 to 0.71), at the cost of Neutral recall.
- Probabilities are uncalibrated model scores, not measures of certainty.

| ANN, main test | ANN, external test |
|---|---|
| <img src="reports/ann_confusion_test.png" width="320"> | <img src="reports/ann_confusion_external_test.png" width="320"> |

| BiLSTM, main test | BiLSTM, external test |
|---|---|
| <img src="reports/bilstm_confusion_test.png" width="320" alt="BiLSTM test confusion matrix"> | <img src="reports/bilstm_confusion_external_test.png" width="320" alt="BiLSTM external-test confusion matrix"> |

<details>
<summary>Model configurations and training curves</summary>

- **Baseline:** TF-IDF (unigram, min_df 2, up to 300k features, sublinear tf) + Logistic Regression, C = 4, no class weights (8-config grid on validation; class weights made no meaningful difference).
- **ANN:** 50k unigram+bigram TF-IDF features, Linear(50k, 256) - ReLU - Dropout(0.3) - Linear(256, 128) - ReLU - Dropout(0.3) - Linear(128, 3), Adam lr 3e-4, weight decay 1e-5, batch 256, best epoch 2 (8-config grid, early stopping on validation Macro-F1).

<img src="reports/ann_training_curves.png" width="620">

</details>

---

## BiLSTM model and Streamlit app

### BiLSTM

The BiLSTM uses a 128-dimensional token embedding and a one-layer bidirectional LSTM. It concatenates masked max-pooling and mean-pooling, then applies a dropout/linear/ReLU classifier with three output classes. The selected run used `max_len=128`, `hidden=128`, `dropout=0.5`, `lr=0.001`, and `embed_dim=128`; the best epoch was 10, selected by validation Macro-F1. The vocabulary is fit on training text only, with unknown tokens mapped to `<unk>`.

| Split | Accuracy | Macro-F1 |
|---|---:|---:|
| Validation | 0.7871 | 0.7792 |
| Test | 0.7895 | 0.7829 |
| External test | 0.5982 | 0.5967 |

Detailed configuration, per-class scores and training history: [`reports/bilstm_metrics.json`](reports/bilstm_metrics.json). Training curves and confusion matrices are in `reports/`.

### Streamlit application

Try the deployed app: [bilingualsense-ai.streamlit.app](https://bilingualsense-ai.streamlit.app/)

Run `streamlit run app/streamlit_app.py` from the repository root. The app provides:

- **Sentiment Analyzer:** choose Baseline, ANN or BiLSTM; enter a message and view its predicted class and probabilities for all three sentiment classes.
- **Model Performance:** compare validation, test and external-test metrics, inspect per-class precision/recall/F1 and view test or external-test confusion matrices.
- **About & limitations:** explains supported language, label limitations, and that this is not a crisis or risk detector.

Empty input is handled with a validation message. Urdu-script input produces a warning because the models target Roman Urdu and English. Missing model artifacts produce an error; the development stub is disabled by default and clearly marked if deliberately enabled.

## Architecture and key components

| Component | Location | Responsibility |
|---|---|---|
| Dataset loading and split construction | `src/data/`, `scripts/make_splits.py` | Load the Hugging Face source datasets, create row IDs and write processed split CSVs. |
| Shared text normalization | `src/preprocessing/clean.py` | Normalize text consistently for training and inference. |
| Models and predictors | `src/models/` | Baseline, ANN and BiLSTM models, plus a shared prediction response interface. |
| Training | `src/training/` | Train each model; select configuration/epoch using validation Macro-F1 and evaluate held-out splits afterward. |
| Evaluation and comparison | `src/evaluation/`, `scripts/compare_models.py` | Compute metrics, save confusion matrices and build comparison reports from model metrics JSON files. |
| Streamlit application | `app/` | Sentiment analyzer, model selection, probabilities, performance dashboard and limitations page. |
| Tests | `tests/` | Unit tests for models/predictors and preprocessing contracts. |
| Artifacts and reports | `artifacts/`, `reports/` | Saved models, vocabularies, metrics, comparison tables, plots and confusion matrices. The `.pt` model files use Git LFS. |

## Quick start

From a fresh clone, install Git LFS before cloning so the model checkpoint is downloaded as an artifact rather than left as a pointer:

```bash
git lfs install
git clone https://github.com/ShahwarYasir/BilingualSense-AI.git
cd BilingualSense-AI
git lfs pull
python -m venv .venv
```

Activate the environment and install the project's dependencies:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

python -m pip install -r requirements.txt
```

Run the app from the repository root:

```bash
streamlit run app/streamlit_app.py
```

The app uses saved model artifacts and reports; it does not need the training datasets. For training, the four processed CSVs (`train.csv`, `val.csv`, `test.csv`, `external_test.csv`) must be available under `data/processed/`. These generated CSVs are Git-ignored. `python -m scripts.make_splits` downloads the source datasets and writes processed CSVs and split metadata under `data/`; it rebuilds split assignments, so use it only when intentionally preparing/rebuilding the splits.

## Training, evaluation and tests

The training scripts use the training split for fitting, validation Macro-F1 for model/configuration selection, and evaluate `test` and `external_test` after selection. The BiLSTM Colab workflow is in [`notebooks/04_bilstm_training.ipynb`](notebooks/04_bilstm_training.ipynb). Its `--quick` mode is a train/validation smoke test, not final evaluation.

GPU recommended: the ANN takes about 15-25 minutes on a Colab T4.

With the processed CSVs available, the project training commands are:

```bash
python -m src.data.audit                # raw audit -> reports/dataset_audit_raw.md
python -m src.training.baseline
python -m src.training.ann
python -m src.training.bilstm
python -m scripts.compare_models
```

The comparison command reads `reports/baseline_metrics.json`, `reports/ann_metrics.json` and `reports/bilstm_metrics.json`; it does not retrain or reevaluate models. It regenerates `reports/model_comparison.csv` and `reports/model_comparison.md`.

Run the unit tests with:

```bash
pytest -q tests/
```

## Using the models

The predictors share a response structure containing `sentiment_label`, `sentiment_scores`, `model_name`, `model_version` and `warnings`. For example, from the repository root with the BiLSTM artifacts available:

```python
from src.models.predictors import BiLSTMPredictor

predictor = BiLSTMPredictor()
result = predictor.predict("yeh movie bohat achi thi")
print(result["sentiment_label"])
print(result["sentiment_scores"])
```

Example output from `ANNPredictor().predict("yeh movie bohat achi thi")`:

```python
# {'sentiment_label': 'Positive',
#  'sentiment_scores': {'Negative': 0.003, 'Neutral': 0.011, 'Positive': 0.986},
#  'model_name': 'tfidf_mlp', 'model_version': 'v1', 'warnings': []}
```

The other available predictors are `BaselinePredictor` and `ANNPredictor`. Empty or whitespace-only input raises `ValueError`; Urdu-script input adds a warning. Scores are model outputs, not certainty.

## Limitations

- Roman Urdu / English only; Urdu-script text is unsupported.
- Sentiment only. Negative sentiment is not a crisis or risk signal, and the app does not diagnose anything.
- External-test performance is lower than validation and in-domain test performance (BiLSTM Macro-F1: 0.7829 on test vs 0.5967 on external test), indicating a generalization gap. The main corpus is partly LLM-labeled while the external set is human-labeled.
- Class mix differs between sources, so Macro-F1 is the headline metric.
- Probabilities are uncalibrated and can be very confident.
- Social-media text can contain offensive language and personal opinions.

## Credits and references

- Z. Sharf, *Roman Urdu Data Set*, UCI Machine Learning Repository (CC BY 4.0). Z. Sharf and S. U. Rahman, "Performing natural language processing on Roman Urdu datasets", IJCSNS, 2018.
- Inferencelab, *RomanUrdu-NLP-Sentiment-Corpus*, Hugging Face (check its dataset card for license terms).