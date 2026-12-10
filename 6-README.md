# Barter platform AI

The AI layer for the barter marketplace (منصة المقايضة, shipping as BIKIA): an Arabic-first
B2B market for surplus building materials in Egypt. A trader writes a listing in Egyptian
Arabic, uploads a photo, and the backend needs four answers: what is this material, what is
it worth, is the price sane, and what does the user actually want.

This repository is the whole AI side of that. One folder per model, one service folder, one
FastAPI app that serves them.

Every model here refuses when it is not sure. Every response carries what it is not, and
none of them is validated for production decisions.

## What the backend can call

| Capability | Endpoint | Input | Output |
| --- | --- | --- | --- |
| Listing analysis | `POST /listing/analyze` | ad text, optional asking total | material, quantity, place, condition, price check |
| Price check | `POST /price/check` | category, unit, price | `position` (`below_published_band` / `within_published_band` / `above_published_band` / `cannot_say`) and the reason |
| Bot turn | `POST /chat/message` | session id, text, optional button | replies, buttons, intent, one structured action |
| Photo hint | `POST /vision/predict` | one photo (multipart `file`) | family, form, rust, or an abstention |
| Search + voice | `POST /ai/search`, `POST /ai/voice-search` | query text, or audio | ranked listing ids, parsed constraints, missing demand |

The first four run in one process (`app/`). Search and voice run as their own container
(`search/`), because it holds the embedding index and Whisper.

## Status, measured on this repository's data

These are the numbers the code produces today. They are small-sample numbers on
partly generated data, and the "honest limit" column is the part that matters.

| Model | What it does | Measured | Honest limit |
| --- | --- | --- | --- |
| Pricing | median backoff over published Egyptian prices (item+unit+tier -> item+unit -> category+unit -> category) | mean MAPE **5.58%**, leave-one-source-out, core categories, 90 rows from 5 sources | published asking prices, not deal prices; 129 of 154 rows have unknown tax treatment |
| NER | extracts MATERIAL, QUANTITY, LOCATION from ad text | **F1 1.000** on the 210-row generated test set | that set comes from the same generator as training, so it measures template coverage, not real ads |
| Chatbot | intent, slot filling, listing draft, refusal | **87.0%** accuracy, macro F1 0.84 on 178 held-out sentences; retrieval 51/51 on the hand-built eval set | the eval sentences are hand-written, not logged user traffic |
| Vision | photo -> material family, iron form, rust | **84.0%** accuracy, macro F1 0.8165 on 50 locked photos, 9 classes | hand-labelled photos, half of them non-Egyptian; it does not grade steel, estimate quantity or price, or give a safety verdict |
| Search | hybrid lexical + embedding over indexed listings, strict material gate | lexical/embedding blend with an unknown-query threshold of 0.875 | needs real listings to be indexed; the index in `data/` is empty until the backend pushes listings |

A trained pricing model was tried and lost to the median on the same split (15.4% vs 5.6%
error), so the median is what ships. The training code is kept in `pricing/src/price_model.py`
so the comparison can be repeated on better data.

## Layout

```
app/                  one FastAPI process: mounts the model services, /health lists them
docs/                 architecture, per-model detail, data provenance, deployment
integration/          ad text -> backend-ready JSON (the /listing/analyze path)
pricing/              price engine, price data, price model, HTTP wrapper
ner/                  training data, training code, trained spaCy models
vision/               training and evaluation code, artifacts, the photo service
chatbot/              intent model, dialogue, listing check, HTTP adapter
search/               search + voice service (own container, Azure deployment files)
telegram_demo/        a test front end for the bot. Not production
tests/                cross-model tests
```

Each model folder holds only the model and its training code. All explanation lives in this
file and in `docs/`, so nothing has to be re-read in six places.

## Quickstart

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest -q          # 240 passed, 4 skipped
uvicorn app.main:app --port 8000
curl -s localhost:8000/health
```

`/health` reports each mounted service and why one failed, if one did. On a fresh install it
looks like this, and that is the design working:

```json
{"status": "ok",
 "services": {"listing": {"mounted_at": "/listing", "error": null},
              "vision": {"mounted_at": null, "error": "ModuleNotFoundError: No module named 'onnxruntime'"}},
 "native": {"price": "not loaded", "chat": "not loaded"},
 "production_ready": false}
```

The photo service needs `onnxruntime`, `pillow` and its artifacts. Install its own
requirements to turn it on:

```bash
pip install -r vision/service/requirements.txt
```

## API, one example each

```bash
curl -s localhost:8000/listing/analyze \
  -H 'content-type: application/json' \
  -d '{"text": "عندي ٣٠ طن حديد تسليح في العاشر من رمضان، جديد", "asking_total_price": 900000}'
```

```bash
curl -s localhost:8000/price/check \
  -H 'content-type: application/json' \
  -d '{"category": "حديد تسليح", "unit": "طن", "price": 39000}'
```

```bash
curl -s localhost:8000/chat/message \
  -H 'content-type: application/json' \
  -d '{"session_id": "demo-1", "text": "عايز أبيع حديد خردة"}'
```

```bash
curl -s -F 'file=@photo.jpg' localhost:8000/vision/predict
```

The bot's action object is the only thing the backend acts on. The bot never publishes a
listing itself: `POST /chat/message` returns
`{"replies": [...], "buttons": [...], "intent": "...", "action": {...}, "state": "..."}` and
the backend decides.

## Data

Prices are published Egyptian prices with their sources and dates, in `pricing/data/prices.csv`.
Training text is generated from Egyptian-Arabic ad templates plus hand-written sentences, in
`ner/data/` and `chatbot/data/`. Photo labels and their review decisions are in `vision/data/`.
Provenance, licensing and what is deliberately excluded are in `docs/DATA.md`.

The one input this project does not have is real traffic: real ads, real photos from Egyptian
yards, real deal prices. Every limit in the table above comes back to that.

## Deployment

`docs/DEPLOYMENT.md`. In short: the unified app is one container, search is a second one with
its own GPU or CPU profile, and the vision service fits in about 660 MB of RAM, which is more
than a free 512 MB tier gives you.

## Conventions

- A model folder contains the model and its training code only. No READMEs inside model folders.
- Every model exposes `/health` and says what it cannot do.
- Refusals are answers, not errors: they come back 200 with a reason.
- Tests live next to the code they test, plus `tests/` for the cross-model paths.
