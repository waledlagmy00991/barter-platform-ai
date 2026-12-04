"""Build the 9-class manifest from the 12-class Egyptian-supplier + Commons photo set (labels.csv, labels_batch2.csv).

Same protocol as m9_build.py (sha256 -> pHash -> DINOv2 cosine dedupe, source-page + embedding grouping,
StratifiedGroupKFold seed 0, fold 0 locked). A page never sits on both sides of the split.
Hand-review rejections (faucets/valves labelled brass, off-class photos) are read from --review as {sha256: reason}.
Images are not distributed.

  python3 vision/src/m10_build.py --images /path/flat_dir --labels labels.csv labels_batch2.csv \
      --review vision/data/m10_review.json --out vision/data/m10_manifest.json
"""
import argparse, csv, hashlib, json, os, re, urllib.parse
from collections import Counter

import imagehash
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

import m9_build as b

CLASS_MAP = {"aluminum": "aluminum", "brass": "brass", "brick": "bricks", "copper": "copper",
             "plastic": "plastics_pvc", "rusted_iron": "rusty_iron_scrap",
             "wood": "wood_mdf_plywood", "mdf": "wood_mdf_plywood", "plywood": "wood_mdf_plywood"}
OUT_OF_SCOPE = {"cement", "sand_gravel"}


def label_of(row):
    if row["class"] == "iron_steel":
        return "rebar_steel" if re.search(r"rebar|reinforc", row["title"], re.I) else "plain_structural_steel"
    return CLASS_MAP.get(row["class"])


def source_type(row):
    host = urllib.parse.urlparse(row["source_page"]).netloc
    return "commons" if "wikimedia" in host else "egypt_supplier_site"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--review", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    review = json.load(open(a.review)) if a.review and os.path.exists(a.review) else {}
    items, dropped = [], []
    for lab in a.labels:
        for row in csv.DictReader(open(lab, encoding="utf-8")):
            name = os.path.basename(row["file"])
            full = os.path.join(a.images, name)
            if row["class"] in OUT_OF_SCOPE:
                dropped.append({"path": name, "reason": "out_of_scope_class"}); continue
            try:
                im = Image.open(full).convert("RGB")
            except Exception:
                dropped.append({"path": name, "reason": "unreadable"}); continue
            sha = hashlib.sha256(open(full, "rb").read()).hexdigest()
            if sha in review:
                dropped.append({"path": name, "reason": "review:" + review[sha]}); continue
            items.append({"path": name, "fine": row["class"], "label": label_of(row), "sha": sha,
                          "phash": str(imagehash.phash(im)), "source_page": row["source_page"].strip(),
                          "source_type": source_type(row), "batch": os.path.splitext(os.path.basename(lab))[0], "license": row["license"].strip(),
                          "width": im.size[0], "height": im.size[1], "_full": full})
    kept, emb, sim = b.dedupe(items, dropped, b.dino_embedder())
    groups = b.groups_for(kept, sim)
    classes = sorted({it["label"] for it in kept})
    y = np.array([classes.index(it["label"]) for it in kept])
    folds = np.zeros(len(kept), dtype=int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(emb, y, np.array(groups))):
        folds[te] = f
    for it, g, f in zip(kept, groups, folds):
        it["group"], it["fold"] = int(g), int(f); it.pop("_full")
    man = {"classes": classes,
           "protocol": {"phash_max_hamming": b.PHASH_MAX, "embedding_dedup_cosine": b.EMB_DEDUP,
                        "embedding_group_cosine": b.EMB_GROUP, "backbone": b.DINO,
                        "split": "StratifiedGroupKFold(5, shuffle, seed 0); fold 0 locked, folds 1-4 train",
                        "images_not_distributed": True},
           "counts": {"kept": len(kept), "dropped": len(dropped),
                      "per_class": dict(Counter(i["label"] for i in kept)),
                      "per_class_source": {c: dict(Counter(i["source_type"] for i in kept if i["label"] == c)) for c in classes},
                      "per_fold": {str(f): int((folds == f).sum()) for f in range(5)}},
           "items": kept, "dropped": dropped}
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(man, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    np.save(a.out + ".emb.npy", emb)
    print(json.dumps(man["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
