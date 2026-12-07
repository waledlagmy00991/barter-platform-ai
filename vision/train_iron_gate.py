"""Train and score the iron/not-iron photo gate.

Reproduces every number in vision/data/iron_gate_manifest.json:

  python3 vision/train_iron_gate.py --images /path/to/photos
  python3 vision/train_iron_gate.py --images /path/to/photos --write

--images holds the files named by the manifest (path field). Embeddings come from
the same int8 ONNX encoder the service ships, so the scored path is the live one.
--write saves vision/artifacts/4-iron_gate.npz trained on every manifest row.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MANIFEST = ROOT / "vision" / "data" / "iron_gate_manifest.json"
ARTIFACT = ROOT / "vision" / "artifacts" / "4-iron_gate.npz"
GATE = 0.6


def embed_all(items, images):
    from telegram_demo.vision_gate import embed
    return np.concatenate([embed(str(Path(images) / it["path"])) for it in items])


def fit(X, y):
    return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(X, y)


def table(y, pred, labels):
    out = {}
    for lab in sorted(set(labels)):
        m = labels == lab
        out[lab] = {"rate": round(float(pred[m].mean()), 3), "n": int(m.sum())}
    return out


def report(rows, X, y, labels, groups, sources):
    P = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        P[te] = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    print(f"in-pool, source-grouped 5-fold out-of-fold, n={len(y)}, groups={len(set(groups))}")
    for thr in (0.5, GATE, 0.7):
        pred = P >= thr
        print(f"  gate {thr}: iron recall {pred[y == 1].mean():.3f}  false-iron {pred[y == 0].mean():.3f}"
              f"  accuracy {(pred == y).mean():.3f}")
        print(f"    says-iron per material: {table(y, pred, labels)}")
    print("held out by source (no shared photos between train and test)")
    for a, b in (("commons", "egypt_supplier_site"), ("egypt_supplier_site", "commons")):
        tr = np.where(sources == a)[0]
        te = np.where(sources == b)[0]
        if not len(tr) or not len(te):
            continue
        p = fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        pred = p >= GATE
        print(f"  train {a} -> test {b}: n={len(te)} iron recall {pred[y[te] == 1].mean():.3f}"
              f"  false-iron {pred[y[te] == 0].mean():.3f}")
        print(f"    says-iron per material: {table(y[te], pred, labels[te])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--embeddings")
    a = ap.parse_args()
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    items = man["items"]
    iron = set(man["iron_classes"])
    y = np.array([1 if it["label"] in iron else 0 for it in items])
    labels = np.array([it["label"] for it in items])
    groups = np.array([it["group"] for it in items])
    sources = np.array([it["source_type"] for it in items])
    if a.embeddings:
        X = np.load(a.embeddings)
    else:
        X = embed_all(items, a.images)
    assert len(X) == len(items)
    report(None, X, y, labels, groups, sources)
    if a.write:
        c = fit(X, y)
        np.savez(ARTIFACT, coef=c.coef_, intercept=c.intercept_,
                 classes=np.array(["not_iron", "iron"]), gate=np.float64(GATE))
        print(f"wrote {ARTIFACT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
