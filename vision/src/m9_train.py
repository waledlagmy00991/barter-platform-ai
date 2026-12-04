"""Fit the shipped 9-class head: frozen DINOv2-small features + logistic regression, with a 0.60 abstain gate.

Trains on folds 1-4 of the manifest, measures once on the locked fold 0, writes the head and the metrics.

  python3 vision/src/m9_train.py --images vision/data --manifest vision/data/m9_manifest.json --out-dir vision/artifacts
"""
import argparse, json, os
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

DINO = "facebook/dinov2-small"
GATE = 0.60


def embed(items, images):
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(DINO)
    model = AutoModel.from_pretrained(DINO).eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(items), 16):
            batch = [Image.open(os.path.join(images, it["path"])).convert("RGB")
                     for it in items[k:k + 16]]
            hidden = model(**proc(images=batch, return_tensors="pt")).last_hidden_state
            vec = torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], 1)
            out.append(torch.nn.functional.normalize(vec, dim=1).numpy())
    return np.concatenate(out)


def gate_block(prob, y):
    answered = prob.max(1) >= GATE
    return {
        "threshold": GATE,
        "coverage": round(float(answered.mean()), 4),
        "n_answered": int(answered.sum()),
        "accuracy_answered": round(float(accuracy_score(y[answered], prob.argmax(1)[answered])), 4) if answered.any() else None,
        "macro_f1_answered": round(float(f1_score(y[answered], prob.argmax(1)[answered], average="macro")), 4) if answered.any() else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--finetune-metrics", default=None)
    args = ap.parse_args()
    manifest = json.load(open(args.manifest, encoding="utf-8"))
    classes, items = manifest["classes"], manifest["items"]
    y = np.array([classes.index(it["label"]) for it in items])
    fold = np.array([it["fold"] for it in items])
    emb = embed(items, args.images)
    train, test = fold != 0, fold == 0
    clf = LogisticRegression(C=10, class_weight="balanced", max_iter=3000).fit(emb[train], y[train])
    prob = np.zeros((int(test.sum()), len(classes)))
    prob[:, clf.classes_] = clf.predict_proba(emb[test])
    pred = prob.argmax(1)
    metrics = {
        "model": "frozen DINOv2-small (CLS + mean patch, L2) + LogisticRegression(C=10, balanced)",
        "train_folds": [1, 2, 3, 4], "test_fold": 0, "n_train": int(train.sum()), "n_test": int(test.sum()),
        "locked_fold": {
            "accuracy": round(float(accuracy_score(y[test], pred)), 4),
            "macro_f1": round(float(f1_score(y[test], pred, average="macro")), 4),
            "per_class": classification_report(y[test], pred, labels=list(range(len(classes))),
                                               target_names=classes, output_dict=True, zero_division=0),
        },
        "gate": gate_block(prob, y[test]),
        "images_not_distributed": True,
    }
    if args.finetune_metrics and os.path.exists(args.finetune_metrics):
        ft = json.load(open(args.finetune_metrics, encoding="utf-8"))
        metrics["finetune_reference"] = {
            "model": "ConvNeXt-small 224, stem+stages0-2 frozen (2 CPU / 2 GB box), 20 epochs",
            "note": "did not beat the frozen head; kept only as a recorded negative result",
            **{k: ft[k] for k in ("n_test", "temperature", "acc", "macro_f1", "abstain_060") if k in ft},
        }
    os.makedirs(args.out_dir, exist_ok=True)
    import pickle
    with open(os.path.join(args.out_dir, "m9_head.pkl"), "wb") as fh:
        pickle.dump({"clf": clf, "classes": classes, "gate": GATE, "backbone": DINO}, fh)
    with open(os.path.join(args.out_dir, "m9_metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"accuracy": metrics["locked_fold"]["accuracy"],
                      "macro_f1": metrics["locked_fold"]["macro_f1"], "gate": metrics["gate"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
