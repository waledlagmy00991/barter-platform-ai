# Datasets, splits and training

One table per model: what the repo holds, how it is rebuilt, and how the split is made.
"Verified" means re-run from a clean clone of this repository on 10 December 2026.

## Prices (`pricing/`)

| Item | Path | State | How it is made |
| --- | --- | --- | --- |
| Data | `pricing/data/prices.csv` | committed, 154 rows, 40 KB | collected by hand from 5 published sources; every row carries `source_name`, date and the published low/high band |
| Training | `pricing/src/price_model.py` | committed | log10 of the band midpoint, `HistGradientBoostingRegressor`, `GroupKFold` on `source_name`, nested inner CV for the band, then the final model is pickled |
| Split | none on disk, by design | — | leave-one-source-out: each fold holds out one whole source, so no source appears on both sides. Deterministic, no seed |
| Shipped estimator | `pricing/src/evaluate_estimator.py` | committed | measures the median-backoff estimator on the same folds and records it next to the model |
| Weights | `pricing/artifacts/price_model.pkl` | committed, 196 KB | output of `price_model.py` |
| Metrics | `pricing/artifacts/metrics.json` | committed | **both** scripts, in this order: `python -m pricing.src.price_model` then `python -m pricing.src.evaluate_estimator`. The first writes the model's CV block, the second adds `shipped_estimator` |

Verified: both scripts re-run; `metrics.json` came out byte-identical, including the 5.58%
shipped MAPE. The boosted model scores 15.4% on the same folds against a 5.7% baseline, which
is why the median ships and the model is kept only as a comparison.

## Intents (`chatbot/`)

| Item | Path | State | How it is made |
| --- | --- | --- | --- |
| Data | `chatbot/data/intents_train.jsonl` (445), `intents_test.jsonl` (207) | committed | `chatbot/scripts/make_intent_data.py`, `random.seed(7)`. Train and test use disjoint phrasing templates **and** disjoint material/quantity fillers, so the test score is generalisation to unseen wording |
| Training | `chatbot/scripts/train_intent.py` | committed | `random.seed(1)`; C chosen by 5-fold CV on the train file only; the test file is never read here |
| Weights | `chatbot/barter_bot/intent_model.json` | committed | output of `train_intent.py` |
| Evaluation | `chatbot/scripts/evaluate_intent.py`, `evaluate_retrieval.py` | committed | test file plus 51 hand-built retrieval questions |
| Prices | `chatbot/data/prices.csv` | committed | byte-identical copy of `pricing/data/prices.csv`, kept so the chatbot package runs on its own |

Verified: both data files regenerate byte-identical from seed 7; retraining picks the same C (20)
and the retrained model scores the same as the shipped one: accuracy 0.8696, macro F1 0.8415.

## NER (`ner/`)

| Item | Path | State | How it is made |
| --- | --- | --- | --- |
| Data | `ner/data/train.jsonl` (1680), `dev.jsonl` (210), `test.jsonl` (210) | committed, 352 KB | `ner/generate_data.py`, `random.seed(42)`; entity offsets are computed at generation time, so the annotation is exact. Also writes `data/labelstudio_tasks.json` (1.8 MB), which is generated and not committed |
| Training | `ner/train.py` | committed | `spacy.blank("ar")` + `ner`, seed 42, 30 epochs, best-on-dev kept, writes `ner/model/` |
| Weights | `ner/model/` | committed, 3.8 MB | output of `train.py` |
| Evaluation | `ner/evaluate.py` | committed | scores `ner/model` on all three splits with the same `Scorer` `train.py` uses |
| Metrics | `ner/results/metrics.json` | committed | output of `ner/evaluate.py` |

Verified: all three data files regenerate byte-identical from seed 42. Measured on the committed
model: train F1 0.993, dev 0.995, test P 0.976 / R 1.000 / F1 0.988, with 85% of test sentences
carrying exactly the right entity set. The test set comes from the same generator as training,
so that measures template coverage, not real ads.

`ner/user_model/` is a second pipeline with an entity ruler and ten labels (PRICE, UNIT,
CURRENCY, CONDITION, ...) used by the Telegram demo. It is not the model behind the number above.

## Photos (`vision/`)

| Item | Path | State | How it is made |
| --- | --- | --- | --- |
| Images | not committed | 188 MB removed 4 December 2026 | every manifest row keeps `path`, `label`, `sha256`, `license`, `source_page`, `group` and `fold` |
| Manifests | `vision/data/m9_manifest.json` (358 kept), `m10_manifest.json` (221), `m11_manifest.json` (267), `iron_gate_manifest.json` (267) | committed, 616 KB | `vision/src/m9_build.py` and `m10_build.py`: sha256 dedupe, then pHash (max hamming 8), then DINOv2 cosine (0.9 for duplicates, 0.88 for groups) |
| Split | inside the manifests | committed | `StratifiedGroupKFold(5, shuffle, seed 0)`: fold 0 is the locked test set, folds 1-4 train, and a source page never sits on both sides. The iron gate uses `GroupKFold(5)` on the same groups |
| Training | `vision/src/m9_train.py`, `vision/src/m10_train.py`, `vision/train_iron_gate.py` | committed | read `group` and `fold` straight from the manifest |
| Weights | `vision/artifacts/` | committed, 24 MB encoder + 94 KB of heads | outputs of those scripts |
| Metrics | `vision/artifacts/m9_metrics.json`, `m10_metrics.json`, `m11_metrics.json` | committed | written by the training scripts |

**What is not reproducible, said plainly: the pixels.** 259 of the 625 manifest rows carry a
direct image URL; the other 366 point at a supplier page or carry no source at all. Fetching
those 259 today does not reproduce the recorded `sha256` (Commons re-encodes thumbnails; 10 of
10 rows sampled differed), so the photo set cannot be rebuilt byte for byte from this
repository. The labels, groups and folds can be, because they are columns in the manifest.
Retraining the photo heads therefore needs the original image set, which is not here; the
trained heads and their measured numbers are.
