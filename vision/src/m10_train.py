"""Fit and measure the 9-class head on the m10 manifest (frozen DINOv2-small + LogisticRegression, 0.60 abstain gate).

Reports the locked fold 0 (trained on folds 1-4) and, because that fold is tiny, grouped out-of-fold
numbers over all five folds, each also split by source type (commons vs egypt_supplier_site).

  python3 vision/src/m10_train.py --manifest vision/data/m10_manifest.json --out-dir vision/artifacts [--images DIR]

Embeddings are recomputed from --images (a flat directory of the photos) unless <manifest>.emb.npy exists.
"""
import argparse, json, os, pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

GATE = 0.60


def fit_predict(emb, y, tr, te, n_cls):
    clf = LogisticRegression(C=10, class_weight="balanced", max_iter=3000).fit(emb[tr], y[tr])
    prob = np.zeros((int(te.sum()), n_cls))
    prob[:, clf.classes_] = clf.predict_proba(emb[te])
    return clf, prob


def block(y, prob, labels, names):
    pred = prob.argmax(1)
    ans = prob.max(1) >= GATE
    out = {"n": int(len(y)), "accuracy": round(float(accuracy_score(y, pred)), 4),
           "macro_f1": round(float(f1_score(y, pred, average="macro", labels=sorted(set(y)), zero_division=0)), 4),
           "per_class": {n: {k: (round(v, 4) if k != "support" else int(v)) for k, v in r.items()}
                         for n, r in classification_report(y, pred, labels=labels, target_names=names,
                                                           output_dict=True, zero_division=0).items()
                         if n in names},
           "gate": {"threshold": GATE, "coverage": round(float(ans.mean()), 4), "n_answered": int(ans.sum()),
                    "accuracy_answered": round(float(accuracy_score(y[ans], pred[ans])), 4) if ans.any() else None,
                    "per_class_answered": {n: int(((pred == i) & ans).sum()) for i, n in enumerate(names)}}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--images", default=None)
    ap.add_argument("--tag", default="m10")
    a = ap.parse_args()
    man = json.load(open(a.manifest, encoding="utf-8"))
    classes, items = man["classes"], man["items"]
    if os.path.exists(a.manifest + ".emb.npy"):
        emb = np.load(a.manifest + ".emb.npy")
    else:
        from m9_train import embed
        emb = embed(items, a.images)
    y = np.array([classes.index(i["label"]) for i in items])
    fold = np.array([i["fold"] for i in items])
    src = np.array([i["source_type"] for i in items])
    labels = list(range(len(classes)))
    tr, te = fold != 0, fold == 0
    clf, prob = fit_predict(emb, y, tr, te, len(classes))
    res = {"model": "frozen DINOv2-small (CLS + mean patch, L2) + LogisticRegression(C=10, balanced)",
           "n_train": int(tr.sum()), "n_test": int(te.sum()),
           "locked_fold_0": block(y[te], prob, labels, classes)}
    oof = np.zeros((len(y), len(classes)))
    for f in range(5):
        t = fold == f
        oof[t] = fit_predict(emb, y, ~t, t, len(classes))[1]
    batches = np.array([i.get("batch", "") for i in items])
    if len(set(batches)) > 1:
        older = tr & np.isin(batches, ["labels", "labels_batch2"])
        _, p_old = fit_predict(emb, y, older, te, len(classes))
        res["locked_fold_0_trained_without_newest_batch"] = dict(
            n_train=int(older.sum()), **block(y[te], p_old, labels, classes))
    res["oof_all_folds"] = block(y, oof, labels, classes)
    res["oof_by_source"] = {s: block(y[src == s], oof[src == s], labels, classes) for s in sorted(set(src))}
    for s in res["oof_by_source"].values():
        s.pop("per_class")
    res["images_not_distributed"] = True
    final = LogisticRegression(C=10, class_weight="balanced", max_iter=3000).fit(emb, y)
    os.makedirs(a.out_dir, exist_ok=True)
    pickle.dump({"clf": final, "classes": classes, "gate": GATE, "backbone": man["protocol"]["backbone"]},
                open(os.path.join(a.out_dir, f"{a.tag}_head.pkl"), "wb"))
    json.dump(res, open(os.path.join(a.out_dir, f"{a.tag}_metrics.json"), "w", encoding="utf-8"), indent=1)
    L, O = res["locked_fold_0"], res["oof_all_folds"]
    print("locked", L["n"], L["accuracy"], L["macro_f1"], L["gate"]["coverage"], L["gate"]["accuracy_answered"])
    print("oof", O["n"], O["accuracy"], O["macro_f1"], O["gate"]["coverage"], O["gate"]["accuracy_answered"])
    for n, r in O["per_class"].items(): print(n, r["f1-score"], r["support"], "answered", O["gate"]["per_class_answered"][n])
    for s, r in res["oof_by_source"].items(): print(s, r["n"], r["accuracy"], r["gate"]["coverage"], r["gate"]["accuracy_answered"])


if __name__ == "__main__":
    main()
