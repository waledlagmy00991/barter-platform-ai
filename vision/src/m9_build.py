"""Build the 9-class vision manifest from the local image set.

Collapses the 29 fine classes to 9 separable ones, dedupes (sha256 -> pHash -> DINOv2 cosine),
drops out-of-scope classes and hand-checked junk, and assigns leak-free folds.

The images are not distributed with this repository. Run with --images pointing at a local
copy laid out as <images>/raw/<fine_class>/*.jpg and <images>/raw2/<fine_class>/*.jpg plus
provenance.csv / provenance2.csv (class,file,source_page,image_url,license,query).

  python3 vision/src/m9_build.py --images vision/data --out vision/data/m9_manifest.json
"""
import argparse, csv, hashlib, json, os
from collections import Counter

import imagehash
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

CLASS_MAP = {
    "steel_rebar": "rebar_steel",
    "steel_new": "plain_structural_steel", "steel_sections": "plain_structural_steel",
    "steel_sheet": "plain_structural_steel", "steel_pipes": "plain_structural_steel",
    "steel_rusted": "rusty_iron_scrap", "steel_scrap": "rusty_iron_scrap",
    "copper_red": "copper", "copper_scrap": "copper",
    "brass": "brass",
    "aluminum_profile": "aluminum", "aluminum_shavings": "aluminum", "aluminum_soft": "aluminum",
    "wood_new": "wood_mdf_plywood", "wood_used": "wood_mdf_plywood", "wood_swed": "wood_mdf_plywood",
    "wood_zan": "wood_mdf_plywood", "mdf": "wood_mdf_plywood", "plywood": "wood_mdf_plywood",
    "brick_red": "bricks", "brick_white": "bricks",
    "plastic_new": "plastics_pvc", "plastic_scrap": "plastics_pvc",
    "plastic_jerrican": "plastics_pvc", "plastic_pet": "plastics_pvc",
    "plastic_shredded": "plastics_pvc",
}
# Cement, gravel and sand stay out: grey dust reads the same as ash/sand and no class survives that.
OUT_OF_SCOPE = {"cement_bags", "gravel", "sand"}
# Images a human rejected after reading the cleanlab ranking: skyline, port, street x2, traffic,
# two brand logos, a scanned book page, a workshop bench. Keyed by sha256 so the list is stable.
JUNK_SHA = {
    "d086e2e75e2627fc55cd823dec0c750e77ce65ffe4f0f1d31a73ddbf8c0ff49e",
    "13e12ca0fc12e5baccbb840883138227a82421cac691c97308e2ca6a57bc6973",
    "08b4d34d8b91b04ede1701e3951bad8c80c6623613e36e76be6003d4dfc2db92",
    "777dff130e4f6ca55298e126aa357b803082b530b4a455709b918ffda23943bf",
    "f04079918cf3d68c520cf85b7c2796ec37b7168de6b9012f8e0a126fc5c2e53a",
    "0229b65bc396b804a5757e3336eede4e95cdda1fc435387a6947f1edbde5f0e9",
    "04f47c1e6bd2c54a26f5dc7d80cf1341abe76bf77207cfea5ddd56a7588cac18",
    "68a44be78bfde2e15e9aa99c2a99a665d09ab4654beb4ebed03b22c35cb30d29",
    "ad09bdaa6d2cf6b8f22e7e1fe6e10fdb22fba0ee980c4545b5bf8d86601c6292",
}
PHASH_MAX = 8        # Hamming distance treated as a near-duplicate
EMB_DEDUP = 0.90     # DINOv2 cosine above which two images are the same object
EMB_GROUP = 0.88     # cosine above which two images share a group (fold assignment)
DINO = "facebook/dinov2-small"


def load_provenance(images):
    prov = {}
    for name in ("provenance.csv", "provenance2.csv"):
        path = os.path.join(images, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                prov[(row["class"], row["file"])] = row
    return prov


def scan(images, prov):
    items, dropped = [], []
    for sub in ("raw", "raw2"):
        base = os.path.join(images, sub)
        if not os.path.isdir(base):
            continue
        for fine in sorted(os.listdir(base)):
            for name in sorted(os.listdir(os.path.join(base, fine))):
                rel = f"{sub}/{fine}/{name}"
                if fine in OUT_OF_SCOPE:
                    dropped.append({"path": rel, "reason": "out_of_scope_class"})
                    continue
                if fine not in CLASS_MAP:
                    dropped.append({"path": rel, "reason": "unmapped_class"})
                    continue
                full = os.path.join(base, fine, name)
                sha = hashlib.sha256(open(full, "rb").read()).hexdigest()
                row = prov.get((fine, name)) or next(
                    (v for (c, f), v in prov.items() if f == name), {})
                try:
                    im = Image.open(full).convert("RGB")
                except Exception:
                    dropped.append({"path": rel, "reason": "unreadable"})
                    continue
                items.append({
                    "path": rel, "fine": fine, "label": CLASS_MAP[fine], "sha": sha,
                    "phash": str(imagehash.phash(im)),
                    "source_page": (row.get("source_page") or "").strip(),
                    "license": (row.get("license") or "").strip(),
                    "width": im.size[0], "height": im.size[1],
                })
    return items, dropped


def dedupe(items, dropped, embed):
    seen, kept, hashes = set(), [], []
    for it in items:
        if it["sha"] in seen:
            dropped.append({"path": it["path"], "reason": "duplicate_sha256"})
            continue
        if it["sha"] in JUNK_SHA:
            dropped.append({"path": it["path"], "reason": "junk_human_review"})
            continue
        seen.add(it["sha"])
        ph = imagehash.hex_to_hash(it["phash"])
        dup = next((k for k, other in hashes if ph - other <= PHASH_MAX), None)
        if dup is not None:
            dropped.append({"path": it["path"], "reason": f"near_duplicate_phash:{kept[dup]['path']}"})
            continue
        hashes.append((len(kept), ph))
        kept.append(it)
    emb = embed(kept)
    sim = emb @ emb.T
    keep_idx, drop = [], set()
    for i in range(len(kept)):
        if i in drop:
            continue
        for j in range(i + 1, len(kept)):
            if j not in drop and sim[i, j] >= EMB_DEDUP:
                drop.add(j)
                dropped.append({"path": kept[j]["path"], "reason": f"near_duplicate_embedding:{kept[i]['path']}"})
        keep_idx.append(i)
    return [kept[i] for i in keep_idx], emb[keep_idx], sim[np.ix_(keep_idx, keep_idx)]


def groups_for(kept, sim):
    parent = list(range(len(kept)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    first = {}
    for i, it in enumerate(kept):
        key = it["source_page"] or f"nosource:{it['path']}"
        if key in first:
            union(i, first[key])
        else:
            first[key] = i
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if sim[i, j] >= EMB_GROUP:
                union(i, j)
    return [find(i) for i in range(len(kept))]


def dino_embedder():
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(DINO)
    model = AutoModel.from_pretrained(DINO).eval()

    def embed(items):
        out = []
        with torch.no_grad():
            for k in range(0, len(items), 16):
                batch = [Image.open(items[k + n]["_full"]).convert("RGB") for n in range(min(16, len(items) - k))]
                hidden = model(**proc(images=batch, return_tensors="pt")).last_hidden_state
                vec = torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], 1)
                out.append(torch.nn.functional.normalize(vec, dim=1).numpy())
        return np.concatenate(out)
    return embed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    prov = load_provenance(args.images)
    items, dropped = scan(args.images, prov)
    for it in items:
        it["_full"] = os.path.join(args.images, it["path"])
    kept, emb, sim = dedupe(items, dropped, dino_embedder())
    groups = groups_for(kept, sim)
    classes = sorted({it["label"] for it in kept})
    y = np.array([classes.index(it["label"]) for it in kept])
    folds = np.zeros(len(kept), dtype=int)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    for fold, (_, test) in enumerate(splitter.split(emb, y, np.array(groups))):
        folds[test] = fold
    for it, g, f in zip(kept, groups, folds):
        it["group"] = int(g)
        it["fold"] = int(f)
        it.pop("_full")
    manifest = {
        "classes": classes,
        "protocol": {
            "phash_max_hamming": PHASH_MAX, "embedding_dedup_cosine": EMB_DEDUP,
            "embedding_group_cosine": EMB_GROUP, "backbone": DINO,
            "split": "StratifiedGroupKFold(5, shuffle, seed 0); fold 0 locked, fold 1 validation, folds 2-4 train",
            "images_not_distributed": True,
        },
        "counts": {"kept": len(kept), "dropped": len(dropped),
                   "per_class": dict(Counter(it["label"] for it in kept)),
                   "per_fold": {str(f): int((folds == f).sum()) for f in range(5)}},
        "items": kept,
        "dropped": dropped,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    print(json.dumps(manifest["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
