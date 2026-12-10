# -*- coding: utf-8 -*-
"""Score the committed pipeline on the committed splits, and write ner/results/metrics.json.

    python ner/evaluate.py

This is where the NER numbers in README.md and docs/MODELS.md come from: spacy.load("ner/model")
scored against data/{train,dev,test}.jsonl with the same Scorer that ner/train.py uses. Run it
after any retrain, and read the test row only: train and dev are printed for sanity, not as a
result.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import spacy  # noqa: E402

from train import LABELS, load_jsonl, score  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent


def main() -> None:
    nlp = spacy.load(ROOT / "model")
    out = {"model": "ner/model", "labels": LABELS, "splits": {}}
    for split in ("train", "dev", "test"):
        rows = load_jsonl(ROOT / "data" / ("%s.jsonl" % split))
        result = score(nlp, rows)
        keep = {k: result[k] for k in ("ents_p", "ents_r", "ents_f") if k in result}
        keep["n"] = len(rows)
        keep["per_type"] = result.get("ents_per_type", {})
        out["splits"][split] = keep
    dest = ROOT / "results" / "metrics.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for split, m in out["splits"].items():
        print("%-5s n=%-5d P=%.3f R=%.3f F1=%.3f"
              % (split, m["n"], m["ents_p"], m["ents_r"], m["ents_f"]))
    print("written", dest)


if __name__ == "__main__":
    main()
