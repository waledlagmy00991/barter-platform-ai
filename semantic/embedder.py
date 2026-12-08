"""multilingual-e5-small on onnxruntime: 384 dims, CPU, free, no torch.

e5 is trained with prefixes: "query: " for a search query and "passage: " for a document.
Vectors are L2-normalised, so cosine similarity is a plain dot product.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

DEFAULT_MODEL_DIR = os.environ.get("E5_MODEL_DIR", "/models/multilingual-e5-small")
DIM = 384
BATCH = 16
MAX_TOKENS = 512


class EmbedderUnavailable(RuntimeError):
    """The model files are not on this machine."""


class E5Embedder:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, threads: int | None = None):
        self.model_dir = Path(model_dir)
        self.threads = threads
        self._session = None
        self._tokenizer = None

    def _load(self):
        if self._session is not None:
            return
        model = self.model_dir / "model.onnx"
        tokenizer = self.model_dir / "tokenizer.json"
        if not model.exists() or not tokenizer.exists():
            raise EmbedderUnavailable(f"model files missing in {self.model_dir}")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if self.threads:
            options.intra_op_num_threads = self.threads
        self._session = ort.InferenceSession(str(model), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self._tokenizer = Tokenizer.from_file(str(tokenizer))
        self._tokenizer.enable_truncation(max_length=MAX_TOKENS)

    @property
    def dim(self) -> int:
        return DIM

    @property
    def name(self) -> str:
        return "intfloat/multilingual-e5-small"

    def embed(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        self._load()
        out: list[np.ndarray] = []
        for start in range(0, len(texts), BATCH):
            chunk = [prefix + (t or "") for t in texts[start:start + BATCH]]
            encodings = [self._tokenizer.encode(t) for t in chunk]
            width = max(len(e.ids) for e in encodings)
            ids = np.zeros((len(encodings), width), dtype=np.int64)
            mask = np.zeros((len(encodings), width), dtype=np.int64)
            for row, enc in enumerate(encodings):
                ids[row, :len(enc.ids)] = enc.ids
                mask[row, :len(enc.ids)] = 1
            feeds = {"input_ids": ids, "attention_mask": mask}
            if any(i.name == "token_type_ids" for i in self._session.get_inputs()):
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, feeds)[0]
            weights = mask[..., None].astype(np.float32)
            pooled = (hidden * weights).sum(1) / np.clip(weights.sum(1), 1e-9, None)
            pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
            out.append(pooled.astype(np.float32))
        if not out:
            return np.zeros((0, DIM), dtype=np.float32)
        return np.vstack(out)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed(texts, "passage: ")

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed(texts, "query: ")


def document_text(row: dict) -> str:
    """What the embedding sees: the words a buyer would use, not the numbers."""
    bits: Iterable[str] = (
        row.get("title") or "",
        row.get("category") or "",
        row.get("condition_label") or row.get("condition") or "",
        row.get("city") or "",
        row.get("governorate") or "",
        row.get("description") or "",
    )
    return " | ".join(b for b in bits if b)
