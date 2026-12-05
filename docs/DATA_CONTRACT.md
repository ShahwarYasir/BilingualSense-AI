# Shared data contract v1

- **Labels (fixed order):** `Negative=0, Neutral=1, Positive=2` (`data/splits/label_map.json`)
- **Preprocessing:** `src.preprocessing.clean.normalize_text` (lowercase, NFKC, URL -> `<url>`, @mention -> `<user>`, repeated letters collapsed to 2, whitespace collapsed; negation, punctuation and emojis kept)
- **Row identity:** `row_id = sha1(normalized_text)[:12]`; splits are lists of row_ids in `data/splits/{train,val,test,external_test}_ids.json`. They survive re-ordering
- **Processed files** (`data/processed/*.csv`, gitignored, regenerate with `python -m scripts.make_splits`): columns `row_id, text, norm, label`
- **Fit rule:** vectorizers/vocabularies are fit on `train` only
- **Selection rule:** choose models on `val` Macro-F1; `test` and `external_test` are evaluated once at the end
- **Prediction interface:** `predict(text: str) -> {sentiment_label, sentiment_scores, model_name, model_version}`
- **Metrics handoff:** `reports/<model>_metrics.json` with keys `accuracy, macro_f1, per_class{precision,recall,f1,support}` for both `test` and `external_test`, plus `<model>_confusion_test.png`

## Addendum (v1 final)
- `external_test` = the whole human-labeled Sharf set after cleaning (19,475 rows). All main rows whose normalised text occurs in it were removed from main before splitting, so it shares no text with train/val/test.
- `predict()` may also return an optional `warnings` list (e.g. Urdu-script input); empty input raises `ValueError`.
- Row counts: train 68,737 / val 8,592 / test 8,593 / external_test 19,475.
