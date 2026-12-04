"""Top-3 materials for one photo, with the mandatory abstain gate.

  python3 vision/src/m9_predict.py --head vision/artifacts/m9_head.pkl photo.jpg

Prints the classes and probabilities, or uncertain_metal when the top probability is below the gate.
Needs the DINOv2 weights from Hugging Face on first run; the images are not part of this repository.
"""
import argparse, json, os, pickle

import numpy as np
import torch
from PIL import Image


def load(head_path):
    with open(head_path, "rb") as fh:
        return pickle.load(fh)


def embed(paths, backbone):
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(backbone)
    model = AutoModel.from_pretrained(backbone).eval()
    out = []
    with torch.no_grad():
        for k in range(0, len(paths), 16):
            batch = [Image.open(p).convert("RGB") for p in paths[k:k + 16]]
            hidden = model(**proc(images=batch, return_tensors="pt")).last_hidden_state
            vec = torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], 1)
            out.append(torch.nn.functional.normalize(vec, dim=1).numpy())
    return np.concatenate(out)


def predict(head, paths):
    prob = head["clf"].predict_proba(embed(paths, head["backbone"]))
    rows = []
    for path, row in zip(paths, prob):
        full = np.zeros(len(head["classes"]))
        full[head["clf"].classes_] = row
        top = full.argsort()[::-1][:3]
        best = float(full[top[0]])
        rows.append({
            "image": os.path.basename(path),
            "material": head["classes"][top[0]] if best >= head["gate"] else "uncertain_metal",
            "confidence": round(best, 4),
            "top3": [{"material": head["classes"][i], "p": round(float(full[i]), 4)} for i in top],
            "needs_text_confirmation": bool(best < head["gate"]),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", default="vision/artifacts/m9_head.pkl")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    print(json.dumps(predict(load(args.head), args.images), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
