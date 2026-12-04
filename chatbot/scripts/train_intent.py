"""Train the intent model (needs scikit-learn; the service itself does not).
C is chosen by 5-fold CV on the TRAIN file only. The held-out test file is not read here."""
import json, pathlib, random, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
from barter_bot.entities import build_material_lexicon, mask_for_intent
from barter_bot.intent import word_grams, char_grams
from barter_bot.retrieval import PriceRetriever

R = pathlib.Path(__file__).resolve().parent.parent
ret = PriceRetriever(R / "data" / "prices.csv")
lex = build_material_lexicon(ret.rows)
rows = [json.loads(l) for l in open(R / "data" / "intents_train.jsonl", encoding="utf-8")]
random.seed(1); random.shuffle(rows)
X = [mask_for_intent(r["text"], lex) for r in rows]; Y = [r["intent"] for r in rows]


def fit(Xs, Ys, C):
    wv = TfidfVectorizer(analyzer=word_grams, sublinear_tf=True, token_pattern=None, lowercase=False)
    cv = TfidfVectorizer(analyzer=char_grams, sublinear_tf=True, lowercase=False)
    A = hstack([wv.fit_transform(Xs), cv.fit_transform(Xs)]).tocsr()
    return wv, cv, LogisticRegression(C=C, max_iter=3000).fit(A, Ys)


best = None
for C in (1, 5, 20, 50):
    ok = 0
    for i in range(5):
        tr = [j for j in range(len(X)) if j % 5 != i]; te = [j for j in range(len(X)) if j % 5 == i]
        wv, cv, m = fit([X[j] for j in tr], [Y[j] for j in tr], C)
        B = hstack([wv.transform([X[j] for j in te]), cv.transform([X[j] for j in te])])
        ok += sum(p == Y[j] for p, j in zip(m.predict(B), te))
    print(f"C={C} cv_acc={ok/len(X):.4f}")
    if best is None or ok > best[1]: best = (C, ok)
wv, cv, m = fit(X, Y, best[0])
print("chosen C", best[0])
out = {"classes": list(m.classes_), "lexicon": sorted(lex), "C": best[0],
       "w_vocab": {k: int(v) for k, v in wv.vocabulary_.items()}, "w_idf": [float(x) for x in wv.idf_],
       "c_vocab": {k: int(v) for k, v in cv.vocabulary_.items()}, "c_idf": [float(x) for x in cv.idf_],
       "intercept": [float(x) for x in m.intercept_], "coef": [[round(float(x), 6) for x in row] for row in m.coef_]}
json.dump(out, open(R / "barter_bot" / "intent_model.json", "w", encoding="utf-8"), ensure_ascii=False)
print("saved; train rows", len(rows), "features", len(out["w_idf"]) + len(out["c_idf"]))
