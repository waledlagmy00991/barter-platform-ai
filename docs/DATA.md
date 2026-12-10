# Data: where it comes from, and what it may be used for

Splits, seeds and the exact command that rebuilds each dataset are in `docs/DATASETS.md`.

## Prices (`pricing/data/prices.csv`)

154 rows of published Egyptian prices, 16 categories, 113 distinct items, 5 sources
(banker.news, busines24, borsaegy, afaq.news and one more), each row carrying its source name
and date. These are published asking prices from news and market reports, not deal prices.

What that means for use:

- A row is evidence of what a source published on a date, nothing more.
- 129 rows have unknown tax treatment, so the engine never compares across categories and
  never presents one number as the market price.
- Refresh by appending rows with source and date; the engine recomputes bands on load.

## Ad text (`ner/data/`, `chatbot/data/`)

Generated from Egyptian-Arabic ad templates plus hand-written sentences for the bot's intents.
Generated text is why the NER test score is 0.988 rather than a real-ads number: the test set
comes from the same generator.

The rule the project set itself: real Egyptian-market data only, no foreign or simulated data
presented as real. The generated sets are labelled as generated wherever they are used.

## Photos (`vision/data/`)

Manifests and review decisions only. The photos are not committed: 188 MB of images were
removed from this repository on 4 December 2026. The manifests record, per image, its label,
its source and whether a reviewer kept, relabelled or dropped it.

Licensing of the photo set is recorded in `THIRD_PARTY_LICENSES.md`. Half of the labelled
photos are non-Egyptian, which shows up directly in the iron classes' accuracy.

## Model weights

Committed on purpose, because the services have to run from a clone:

| File | Size | What |
| --- | --- | --- |
| `vision/artifacts/1-m11_dinov2_int8.onnx` | 24 MB | frozen DINOv2-small, int8 |
| `vision/artifacts/*.npz`, `*.pkl` | < 1 MB total | logistic heads and their metrics |
| `vision/artifacts/iron_{gate,type,rust}.npz`, `metal_cu_al.npz` | 94 KB total | the photo service's four heads. Their provenance is in `THIRD_PARTY_LICENSES.md`; `/vision/health` names any that are missing |
| `ner/model/`, `ner/user_model/` | 3.7 MB each | trained spaCy pipelines |
| `chatbot/barter_bot/intent_model.json` | small | linear intent model |

The search service's transformer NER (about 544 MB) is not committed. Point
`NER_MODEL_DIR` at a model built with `ner/train.py`, or at `ner/model`, or let the container
download it at build time.

## What is not in this repository

- Real marketplace listings and real user traffic. Nothing here has been validated on them.
- The photo set itself, and the private research workspace where its licences are recorded.
- Any credential. `.env` files are ignored; the search service's repository shows the shape
  it expects in its own `.env.example`.
