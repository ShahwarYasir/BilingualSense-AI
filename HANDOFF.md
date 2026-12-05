# Hand-off: Member 01 -> Member 02

Everything below is done and committed. You own the **BiLSTM** and the **Streamlit app**. Start with this file, then `docs/DATA_CONTRACT.md`.

## 1. Set up (about 10 minutes)

```bash
pip install -r requirements.txt
python -m scripts.make_splits      # regenerates data/processed/*.csv from the shared splits
pytest
```
`make_splits` downloads both datasets from Hugging Face. Check you got the same data as Member 01:

| split | expected rows |
|---|---|
| train | 68,737 |
| val | 8,592 |
| test | 8,593 |
| external_test | 19,475 |

(`data/splits/split_summary.json` has the full counts. If your numbers differ, stop and tell Member 01.)
Optional fingerprint check, compare with Member 01's output:
```python
import json, hashlib
for n in ["train", "val", "test", "external_test"]:
    ids = json.load(open(f"data/splits/{n}_ids.json"))
    print(n, len(ids), hashlib.md5(",".join(ids).encode()).hexdigest()[:8])
```

## 2. The contract (short version)

- Labels, fixed order: `Negative=0, Neutral=1, Positive=2` (`data/splits/label_map.json`).
- Use the **`norm`** column of `data/processed/*.csv` (already passed through `normalize_text`). At inference, the predictor normalises raw text itself with the same function.
- Fit your vocabulary on **train only**. Pick epochs/hyperparameters on **val Macro-F1**. Evaluate **test** and **external_test** once, at the end. Never tune on them.
- Same rows as the other models: train/val/test from the CSVs, no re-splitting.
- `predict(text)` returns `{sentiment_label, sentiment_scores, model_name, model_version, warnings}`; empty input raises `ValueError`.

## 3. What you need to deliver

| Item | Path / format |
|---|---|
| BiLSTM training code | `src/training/bilstm.py` (and `src/models/bilstm.py` for the class) |
| Notebook (optional, for Colab) | `notebooks/04_bilstm_training.ipynb` |
| Checkpoint + vocab | `artifacts/bilstm.pt`, `artifacts/bilstm_vocab.json` (`artifacts/*.pt` is already tracked by Git LFS) |
| Metrics | `reports/bilstm_metrics.json`, same keys as `reports/ann_metrics.json` (`val`, `test`, `external_test`, each from `src.evaluation.metrics.evaluate`) |
| Confusion matrices | `reports/bilstm_confusion_test.png`, `reports/bilstm_confusion_external_test.png` (use `save_confusion`) |
| Training curves | `reports/bilstm_training_curves.png` |
| Predictor | `BiLSTMPredictor` in `src/models/predictors.py`, same interface as `ANNPredictor` |
| Comparison table | run `python -m scripts.compare_models` (it picks up `bilstm_metrics.json` automatically) |
| Streamlit app | `app/streamlit_app.py` + `app/components/` |
| Deployment + QA | live URL, notes in README section for Member 02 |

`src/training/ann.py` is a good template: seeds, early stopping on val Macro-F1, best-checkpoint saving, evaluation and plots are all there. Reuse `evaluate`, `save_confusion` and `save_json` from `src/evaluation/metrics.py`.

## 4. Results so far (so you know what to beat)

| Model | Val Macro-F1 | Test Macro-F1 | External Macro-F1 |
|---|---|---|---|
| TF-IDF + LogReg | 0.764 | 0.762 | 0.575 |
| TF-IDF + ANN | 0.762 | 0.764 | 0.586 |

Differences on the main test are not significant (paired bootstrap). The external set is human-labeled and scores about 19 points lower for both models; see `reports/dataset_audit.md` for why. The interesting question for the report is whether the BiLSTM helps on the external set, not only on the main test. Both existing models predict Negative too often on external text and under-predict Neutral.

## 5. Streamlit app notes

- Use `ANNPredictor` / `BaselinePredictor` now; add `BiLSTMPredictor` when ready. Build the UI against the predictor interface, so swapping models is one line.
- A development stub is fine locally but must be clearly marked, and **production must never return mock predictions**.
- Handle `ValueError` (empty input) and the `warnings` list (Urdu-script input) with friendly messages.
- Show a note that scores are model outputs, **not certainty**. The ANN is often very confident (0.98+ on easy examples) and is not calibrated.
- Metrics page: read `reports/model_comparison.csv` and the confusion-matrix PNGs.
- Limitations page: Roman Urdu / English only, sentiment only (not crisis detection), partly LLM-labeled training data.

## 6. Known gotchas

- **ANN checkpoint is about 51 MB** (`artifacts/ann_mlp.pt`) and is tracked with Git LFS. Run `git lfs install` before cloning/pulling. If Streamlit Cloud has trouble pulling LFS files, host the file elsewhere (e.g., a Hugging Face model repo) and download it at startup.
- **PyTorch on Streamlit Cloud:** the default wheel is large. If the deploy runs out of memory/disk, use the CPU wheel: add `--extra-index-url https://download.pytorch.org/whl/cpu` at the top of `requirements.txt`.
- Colab: switch to a T4 GPU for the BiLSTM; the ANN script takes about 15-25 minutes there.
- `data/processed/` is gitignored; always regenerate it with `python -m scripts.make_splits`.

## 7. Git workflow

- `main` is stable. Work on `feature/bilstm-streamlit`; open a pull request into `main`.
- Commit code, small metrics and docs. Do not commit secrets or Colab cache.
- Tag `data-contract-v1` marks the agreed data contract. If you need to change it, tell Member 01 first.

## 8. Questions

Ask Member 01 before changing anything in `src/data/`, `src/preprocessing/` or `data/splits/`.
