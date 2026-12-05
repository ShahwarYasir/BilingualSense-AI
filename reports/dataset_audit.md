# Dataset audit (Member 01)

## 1. Sources
| Role | Dataset | Raw rows | Labels |
|---|---|---|---|
| Main (train/val/test) | Inferencelab/RomanUrdu-NLP-Sentiment-Corpus (HF); columns `message, label, char_length, word_length`. Labels are LLM-assisted, human-validated | 134,053 | Negative / Neutral / Positive |
| External test | Sharf, *Roman Urdu Data Set* (UCI id 458, CC BY 4.0; HF `community-datasets/roman_urdu`). Manually tagged; reviews, Facebook comments, tweets | 20,229 | Positive / Negative / Neutral |

## 2. Raw audit
| | Main | External |
|---|---|---|
| Empty text | 130 | 113 |
| Exact duplicate texts | 24,643 (18%) | 568 (3%) |
| Rows with Urdu-script characters | 61 | 2 |
| Rows with Latin characters | 133,634 | 20,041 |
| Length chars mean / median / p95 | 67 / 41 / 201 | 68 / 47 / 197 |
| Negative / Neutral / Positive | 53,445 / 43,212 / 37,396 | 5,287 / 8,929 / 6,013 |

**Language/script coverage:** Roman Urdu (Latin script) with English mixing. Urdu-script rows are under 0.05% in both sets, so they are dropped and the product is scoped to **Roman Urdu / English only**. No crisis/risk labels exist, so the system is a sentiment classifier only.

## 3. Key finding: the two datasets overlap almost completely
- 19,506 unique Sharf texts also appear in the main corpus; essentially the whole Sharf dataset is inside the main set.
- On those shared texts, Sharf's human label and main's label (most frequent label per text; approximate) **agree on 75.5%**.

| Sharf (human) \ main | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | 4,709 | 203 | 322 |
| Neutral | 1,749 | 5,414 | 1,280 |
| Positive | 658 | 561 | 4,610 |

Main's labels call many Sharf-Neutral texts Negative or Positive (35% of Sharf-Neutral). This sets a rough ceiling on any model trained on main labels when scored against human labels.

## 4. Design decision history
1. **v0 (discarded):** external = Sharf rows not found in cleaned main. Because conflicted texts had been removed from main first, the leftover 3,711 rows were almost all label-conflicted texts (3,710 of 3,711), giving a meaningless 25% accuracy.
2. **v1 (final):** Sharf is kept whole (19,475 clean rows); **every main row whose normalised text appears in Sharf is removed from main** before splitting. No external text is seen in train/val/test.

## 5. Cleaning and final splits (seed 42, 80/10/10 stratified)
| Step | Main | External |
|---|---|---|
| Input rows | 134,053 | 20,229 |
| Removed: text found in Sharf | 36,013 | n/a |
| Removed: empty after normalisation | 130 | 113 |
| Removed: Urdu script | 61 | 2 |
| Removed: conflicting labels (texts / rows) | 144 / 445 | 29 / 138 |
| Removed: exact duplicates | 11,482 | 501 |
| **Final rows** | **85,922** | **19,475** |

| Split | Rows | Negative | Neutral | Positive |
|---|---|---|---|---|
| train | 68,737 | 29,508 | 23,257 | 15,972 |
| val | 8,592 | 3,689 | 2,907 | 1,996 |
| test | 8,593 | 3,689 | 2,907 | 1,997 |
| external_test | 19,475 | 5,232 | 8,434 | 5,809 |

## 6. Known limitations
- Main labels are partly LLM-generated; Sharf labels are human but from older, different sources.
- Class mix differs: main is 43% Negative, external is 43% Neutral.
- Roman Urdu spelling is non-standard, so vocabulary is large and sparse.
- Social-media text can contain offensive language and personal opinions; examples in reports should be non-sensitive.
