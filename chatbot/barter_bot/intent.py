"""Intent classifier: TF-IDF (word 1-2 grams + character 2-4 grams) -> multinomial logistic regression.

Training uses scikit-learn (scripts/train_intent.py only). The trained weights are exported to plain JSON
and inference below is pure standard library, so the service has no third-party runtime dependency and
loads no pickles. Numbers, units and material words are masked before featurising so the model learns the
sentence pattern and not particular materials."""
import json
import math
import re
from collections import Counter

from .entities import mask_for_intent

INTENTS = ["create_listing", "price_lookup", "price_check", "search_buy", "barter_swap", "edit",
           "cancel", "greeting", "thanks", "help", "out_of_scope"]


def word_grams(masked: str):
    w = masked.split()
    return w + [a + " " + b for a, b in zip(w, w[1:])]


def char_grams(masked: str):
    out = []
    for w in masked.split():
        p = f" {w} "                       # same as sklearn analyzer="char_wb"
        for n in (2, 3, 4):
            out += [p[i:i + n] for i in range(len(p) - n + 1)] if len(p) >= n else []
    return out


def _vec(grams, vocab, idf):
    tf = Counter(g for g in grams if g in vocab)
    v = {vocab[g]: (1 + math.log(c)) * idf[vocab[g]] for g, c in tf.items()}
    n = math.sqrt(sum(x * x for x in v.values())) or 1.0
    return {k: x / n for k, x in v.items()}


class IntentClassifier:
    def __init__(self, d):
        self.d = d
        self.lexicon = set(d["lexicon"])

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def predict_proba(self, text: str):
        d = self.d
        m = mask_for_intent(text, self.lexicon)
        vw = _vec(word_grams(m), d["w_vocab"], d["w_idf"])
        vc = _vec(char_grams(m), d["c_vocab"], d["c_idf"])
        off = len(d["w_idf"])
        logits = []
        for k in range(len(d["classes"])):
            s = d["intercept"][k]
            row = d["coef"][k]
            s += sum(row[i] * x for i, x in vw.items())
            s += sum(row[off + i] * x for i, x in vc.items())
            logits.append(s)
        mx = max(logits)
        ex = [math.exp(x - mx) for x in logits]
        z = sum(ex)
        return {c: e / z for c, e in zip(d["classes"], ex)}

    def predict(self, text: str, min_conf: float = 0.0):
        """(intent, confidence); below min_conf the intent is 'unknown' and the bot asks instead of guessing."""
        p = self.predict_proba(text)
        c = max(p, key=p.get)
        return (c, p[c]) if p[c] >= min_conf else ("unknown", p[c])
