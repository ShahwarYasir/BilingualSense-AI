# Implementation Plan: Member 01 (Data + Baseline + ANN)

## Decisions locked
| Item | Decision |
|---|---|
| Task | 3-class sentiment: Negative / Neutral / Positive |
| Language coverage | **Roman Urdu** (with natural English mixing). Urdu script is NOT supported; documented as a limitation |
| Main dataset | Inferencelab/RomanUrdu-NLP-Sentiment-Corpus (~134k rows; partly LLM-labeled, human-validated). Train / val / test |
| External test | Sharf Roman Urdu dataset, kept whole (19,475 clean rows, human-labeled, CC BY 4.0). Main rows with the same text are removed from main. **Test only, never tuned on** |
| Crisis-risk model | Excluded (no risk labels). App is described as a sentiment classifier |
| Seed / split | 42; 80/10/10 stratified on main; dedupe + conflict removal first |
| Main metric | Macro-F1 (selected on validation) |

Urdu-script candidates found in literature but not adopted: Khan et al. 2022 (9,312 manually annotated reviews, 3 classes), SentiUrdu-1M (1.14M tweets, weak labels), and the 1,000-row USC. Download availability unconfirmed; a separate script would need its own tokenizer, so this is stretch/future work.

**Status:** Phases 1-6 done (audit, splits, baseline, ANN, evaluation, predictor wrapper, verified to match training pipeline). Remaining: final report section, optional error analysis, GitHub push, handoff to Member 02.

## Phase 0: Repo + contract (day 1)
- [ ] Create GitHub repo `BilingualSense-AI`, push this scaffold, protect `main`
- [ ] Create branch `feature/ann-baseline`; Member 02 creates `feature/bilstm-streamlit`
- [ ] Share `docs/DATA_CONTRACT.md` with Member 02 and agree on it

## Phase 1: Dataset audit
- [ ] `python -m src.data.audit` -> `reports/dataset_audit.md`
- [ ] Verify the actual HF column names/splits/license of both sets (loader assumes `message,label` and `sentence,sentiment`)
- [ ] Check: Urdu-script rows (expect ~0), duplicates, conflicting labels, empty rows, length distribution, class balance
- [ ] Notebook `01_dataset_audit.ipynb` with plots (class bars, length histogram)

## Phase 2: Splits (shared contract)
- [ ] `python -m scripts.make_splits` -> commit `data/splits/*_ids.json`, `label_map.json`, `split_summary.json`
- [ ] Confirm external test has zero overlap with main (enforced in code and tested)
- [ ] Tag commit `data-contract-v1` and notify Member 02

## Phase 3: TF-IDF + Logistic Regression baseline
- [ ] Word 1-2gram TF-IDF (+ optional char n-grams), fit on train only
- [ ] Small grid over C / n-gram range on **val** Macro-F1; class_weight only if imbalance justifies
- [ ] Save `artifacts/tfidf.pkl`, `artifacts/logreg.pkl`, config, metrics JSON
- [ ] Evaluate once on test and once on external test

## Phase 4: ANN / MLP (PyTorch, Colab)
- [ ] Input: TF-IDF (top ~20-50k features) -> Linear -> ReLU -> Dropout -> Linear -> Linear(3)
- [ ] Adam, early stopping and best checkpoint on val Macro-F1; fixed seeds
- [ ] Small justified sweep: hidden size, dropout, lr, weight decay
- [ ] Save checkpoint, config, curves (loss + val Macro-F1)

## Phase 5: Evaluation + error analysis
- [ ] Accuracy, Macro-F1, per-class P/R/F1, confusion matrix PNG: for test and external_test
- [ ] Compare ANN vs baseline on identical rows; export `reports/ann_metrics.json`, `baseline_metrics.json`
- [ ] Short error analysis (sarcasm, negation, spelling variants, short texts); non-sensitive examples only

## Phase 6: Handoff package
- [ ] `src/models/ann_predictor.py` with `predict(text) -> {sentiment_label, sentiment_scores, model_name, model_version}`
- [ ] Uses the same `normalize_text` and the saved vectorizer
- [ ] Test: wrapper output equals training-time pipeline on 100 val rows
- [ ] Host weights (Git LFS or Hugging Face) if too large; document loading

## Risks
| Risk | Mitigation |
|---|---|
| LLM-labeled main data has noisy labels | External human-labeled test; report the gap honestly |
| Dataset 2 overlaps dataset 1 (it does, almost fully) | Remove every main row whose normalised text is in Sharf before splitting; see reports/dataset_audit.md |
| Class imbalance | Report Macro-F1; class weights only if justified |
| Loader assumptions wrong | Phase 1 verification before splitting |
| Large artifacts | LFS or external host |

## CV honesty rule
Only quote numbers measured on the untouched test sets with the final selected model.
