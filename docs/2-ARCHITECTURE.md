# Architecture

Four models, two services, one process in front. The point of the split is that each piece can
be tested, deployed and refused on its own.

```
                       +---------------------------+
   ad text  ---------> |  integration/pipeline.py  |
                       |  NER -> parse -> pricing  |----> listing JSON
                       +---------------------------+
                                  |
   photo   ---------> +---------------------------+
                       |  vision/service/main.py   |----> family / form / rust / abstain
                       +---------------------------+
                                  |
   chat    ----------> +---------------------------+
                       |  chatbot/barter_bot/      |----> replies + one action
                       +---------------------------+
                                  |
   search  ----------> +---------------------------+
   audio   ----------> |  search/app/              |----> listing ids, parsed query, missing demand
                       +---------------------------+
```

`app/main.py` is the single process. It imports each service from `app/registry.py`, mounts it
under a prefix, and reports in `/health` which ones loaded. A service that fails to import does
not stop the others: the registry records the error and the endpoint answers 503.

## Request flow: a listing from text

1. `integration/pipeline.py:analyze_ad()` normalises the Arabic text (diacritics, Arabic-Indic
   digits, spacing), then runs the spaCy NER model for MATERIAL / QUANTITY / LOCATION.
2. Rules fill what NER misses: material aliases ("حديد عز" -> "حديد تسليح"), condition keywords
   ("هالك", "سكراب" -> scrap), price and unit patterns.
3. The pricing engine answers whether the asking price is plausible for that material and unit,
   and returns `cannot_say` with a reason when the category is not in its price table.
4. The result is the JSON the backend consumes. Nothing is published from here.

## Request flow: a photo

1. `vision/service/main.py` loads one int8 DINOv2 encoder and four logistic heads.
2. Family gate first (metal or not), then iron gate, then copper/aluminium split, then the iron
   form and rust heads. Each level has its own threshold and may abstain.
3. A branch states only its own fields. `branch` in the response says which one ran, and
   `production_validated` is always `false`.

## Why the services are separate

- `search/` holds an embedding index, a spaCy model and Whisper. It needs its own memory
  profile, and it is deployed on Azure Container Apps with a GPU or CPU profile.
- `pricing/src/pricing_api.py` and `chatbot/barter_bot/service.py` use the standard library's
  HTTP server on purpose: no framework to pin, and they run anywhere Python runs.
- `integration/` and `vision/service/` are FastAPI, so they mount into `app/main.py` directly.

## Failure behaviour

| Failure | What happens |
| --- | --- |
| A model's dependencies are missing | `/health` lists it as unavailable with the import error; its endpoints answer 503 |
| NER finds nothing | the pipeline falls back to rules, then to a refusal with a reason |
| Price category unknown | `position: "cannot_say"` with the reason, HTTP 200 |
| Photo below a gate threshold | `abstained: true`, no material named |
| Search index empty | empty result with `missing_demand`, never a guess |
