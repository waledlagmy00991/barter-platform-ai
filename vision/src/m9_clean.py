"""Rank label problems in the 9-class set with cleanlab on grouped out-of-fold probabilities.

Writes the ranking a human then reads image by image; accepted rejections live in JUNK_SHA inside
m9_build.py so the manifest stays reproducible.

  python3 vision/src/m9_clean.py --images vision/data --manifest vision/data/m9_manifest.json --out vision/data/m9_label_issues.json
"""
import argparse, json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from cleanlab.filter import find_label_issues
from cleanlab.rank import get_label_quality_scores

from m9_train import embed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    manifest = json.load(open(args.manifest, encoding="utf-8"))
    classes, items = manifest["classes"], manifest["items"]
    y = np.array([classes.index(it["label"]) for it in items])
    groups = np.array([it["group"] for it in items])
    emb = embed(items, args.images)
    prob = np.zeros((len(items), len(classes)))
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(emb, y, groups):
        clf = LogisticRegression(C=10, class_weight="balanced", max_iter=2000).fit(emb[train], y[train])
        prob[np.ix_(test, clf.classes_)] = clf.predict_proba(emb[test])
    quality = get_label_quality_scores(y, prob)
    issues = set(int(i) for i in find_label_issues(y, prob, return_indices_ranked_by="self_confidence"))
    ranked = sorted(range(len(items)), key=lambda i: quality[i])
    payload = {
        "method": "cleanlab label quality on 5-fold grouped out-of-fold probabilities from DINOv2-small features",
        "oof_accuracy": round(float((prob.argmax(1) == y).mean()), 4),
        "n_flagged": len(issues),
        "ranking": [{"path": items[i]["path"], "label": items[i]["label"],
                     "predicted": classes[int(prob[i].argmax())],
                     "quality": round(float(quality[i]), 4), "flagged": i in issues} for i in ranked],
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"oof_accuracy": payload["oof_accuracy"], "n_flagged": payload["n_flagged"]}))


if __name__ == "__main__":
    main()
