# The models

One section per model: what it does, how, what it was measured on, and what it refuses.
Numbers were re-measured on 10 December 2026 from the files in this repository.

## Pricing (`pricing/`)

**Task.** Given a material, a unit and an asking price, say whether the price is below, in
range, or above the market, or refuse.

**How.** Median backoff over 154 published Egyptian prices: item+unit+tier -> item+unit ->
category+unit -> category. Each answer comes with the band it was compared against and the
number of prices behind it.

**Measured.** Leave-one-source-out cross-validation on the core categories (rebar, cement,
gypsum; 90 rows, 5 sources): mean MAPE 5.58%, per-fold 7.33 / 7.18 / 4.88 / 2.91. Interval
coverage 95 to 100%.

**What was tried and dropped.** A trained regressor on the same split reached 15.4% error
against the median's 5.6%. With 154 rows from one week of published prices, the model was
fitting the source, not the market. `pricing/src/price_model.py` keeps the code so the
comparison can be repeated when there are years of prices.

**Refuses when.** The category is not in the table, the unit does not match the category, or
the row count behind the band is too small. The refusal is a `cannot_say` position with a
reason, HTTP 200.

**Data.** `pricing/data/prices.csv`, 154 rows, 16 categories, 5 sources, with source name and
date per row. 129 rows have unknown tax treatment, which is why the engine compares within a
category and never claims a single "true" market price.

## NER (`ner/`)

**Task.** Extract MATERIAL, QUANTITY and LOCATION from an Egyptian-Arabic trader ad.

**How.** `spacy.blank("ar")` with a trained `ner` component, three labels, minibatched training
with a dev-set check each epoch and the best epoch kept. `ner/user_model/` is a second model
with an entity ruler for PRICE / UNIT / CURRENCY and ten labels, used by the bot path.

**Measured.** P 0.976 / R 1.000 / F1 0.988 on the 210-row generated test set (1680 train, 210 dev),
with 85% of sentences carrying exactly the right entity set. That number is not a real-ads number:
train, dev and test come from the same generator, so it measures how well the templates are
covered. `python ner/evaluate.py` reproduces it and writes `ner/results/metrics.json`.

**Refuses when.** Nothing is extracted: the pipeline falls back to alias and keyword rules and
then to a refusal, rather than guessing a material.

**Data.** `ner/data/*.jsonl`, generated from Egyptian-Arabic ad templates. Real ads are the
missing input, and the folder is built so they can be dropped in and re-trained with
`python ner/train.py`.

## Chatbot (`chatbot/`)

**Task.** One turn of the listing conversation: understand intent, ask the one question that is
missing, and hand the backend a structured action.

**How.** A linear intent classifier over character and word n-grams (`intent_model.json`, C=20),
a slot filler with an entity extractor, a price retriever over the same price table, and a
dialogue policy that asks one question at a time and shows a clean listing summary at the end.

**Measured.** 87.0% accuracy and macro F1 0.841 on 178 held-out sentences (445 train, 207
held-out file; 178 scored). Per intent: edit 1.00, price_lookup 0.97, barter_swap 0.91,
price_check 0.90, greeting 0.92, thanks 0.92, help 0.77, search_buy 0.74, out_of_scope 0.70,
cancel 0.50. Cancel is the weak one because it shares phrasing with search.

Retrieval evaluation: 51/51 on the hand-built test set (answer 29, clarify 6, abstain 16),
14/14 on dev. Those sets are small and written by hand, so treat 100% as "the rules fire as
intended", not as a quality score.

**Refuses when.** Intent is out of scope, or the request needs data the bot does not have. The
bot never publishes; it returns `action` for the backend.

## Vision (`vision/`)

**Task.** One photo in: what family is this, and if it is iron, what form and how rusty.

**How.** Frozen DINOv2-small int8 encoder (ONNX) plus small logistic-regression heads, run as a
cascade: family gate -> iron gate -> copper/aluminium split -> iron form and rust heads. Each
level has its own threshold and may abstain.

**Measured.** The training run kept in `vision/artifacts/m11_metrics.json`: 84.0% accuracy,
macro F1 0.8165 on 50 locked photos across 9 classes (n_train 217). Per class it is strong on
bricks, copper and brass and weak on plain structural steel (F1 0.40) and aluminium (0.63).
The deploy cascade's own gates, measured on the bundle's photo set: iron vs not-iron 0.957
(n=276), copper vs aluminium 0.927 grouped CV (n=55), iron form 0.755 (n=212), rust names only
none or heavy.

**Refuses when.** Any gate is below its threshold. It never grades steel, never estimates
quantity or price, never gives a rust percentage, never says a material is safe to reuse. Every
response has `production_validated: false`.

**Data.** `vision/data/*.json` hold the manifests and review decisions; the photos themselves
are not in the repository. Half the labelled photos are non-Egyptian, which is the main reason
the iron classes are the weakest.

## Search and voice (separate repository: `bikia-ai-service`)

**Task.** Free-text or spoken query over marketplace listings, with a strict material gate: a
search for iron never returns copper or aluminium.

**How.** Local spaCy NER over the query, a material lexicon and synonym map, price/quantity/
condition/place extraction with Arabic rules, then hybrid ranking between embedding similarity
(multilingual-e5-small) and lexical match. Unknown free queries need a lexical match or 0.875
similarity. When nothing matches, the service returns `missing_demand` instead of near-misses.
Voice is faster-whisper (`small` int8 on CPU, `turbo` float16 on GPU).

**Measured.** No held-out score. The service is deployed and answers, but there is no labelled
search set yet, so this repository does not claim one.

**Refuses when.** The query has no material match, or similarity is under the threshold. It
returns an empty result with the parsed query and a `missing_demand` object the backend can act
on, and it never invents a listing.
