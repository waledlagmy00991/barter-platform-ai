# What ships here, and under which licence

## Model artifacts

| File | Origin | Licence |
| --- | --- | --- |
| `vision/artifacts/1-m11_dinov2_int8.onnx` | DINOv2-small (facebook/dinov2-small), int8-quantised by this project | Apache-2.0 (upstream) |
| `vision/artifacts/*.npz`, `*.pkl` | logistic heads trained here on hand-labelled photos | ours |

The photo service runs four small heads. Each was trained by this project on hand-labelled
photos from Wikimedia Commons and Openverse; they contain no third-party code or weights.

| File | Size | Origin | Licence |
| --- | --- | --- | --- |
| `vision/artifacts/iron_gate.npz` | 13 KB | trained here: iron vs not-iron, 276 photos, 190 uploader groups | ours |
| `vision/artifacts/iron_type.npz` | 43 KB | trained here: iron form (rebar, pipe, sheet, beam, wire, scrap, object), 212 photos | ours |
| `vision/artifacts/iron_rust.npz` | 25 KB | trained here: surface state, names only none or heavy | ours |
| `vision/artifacts/metal_cu_al.npz` | 13 KB | trained here: copper vs aluminium, 55 photos | ours |
| `ner/model/`, `ner/user_model/` | spaCy pipelines trained here on generated Egyptian-Arabic ads | ours, spaCy MIT |
| `chatbot/barter_bot/intent_model.json` | linear model trained here on hand-written sentences | ours |

## Photos

Training and test photos are not in this repository (188 MB removed on 4 December 2026).
Their sources and licences are recorded in the private research workspace, per image, in the
manifests under `vision/data/`. The deploy bundle's photo set is Wikimedia Commons and
Openverse material.

## Not used

Evaluated and rejected, not shipped: YOLO-World (GPL-3.0), Ultralytics (AGPL-3.0),
Minc-Materials-23 (accuracy), GroundingDINO (accuracy and memory).

Optional and off by default: `google/siglip-base-patch16-224` (Apache-2.0) for the zero-shot
family step, and `intfloat/multilingual-e5-small` plus Whisper models for the search service,
which are downloaded at run time and not redistributed here.

## Python dependencies

FastAPI MIT, Uvicorn BSD-3-Clause, onnxruntime MIT, NumPy BSD-3-Clause, Pillow MIT-CMU,
python-multipart Apache-2.0, pandas BSD-3-Clause, scikit-learn BSD-3-Clause, SciPy
BSD-3-Clause, spaCy MIT, rapidfuzz MIT, faster-whisper MIT, sentence-transformers Apache-2.0,
PyTorch BSD-3-Clause.
