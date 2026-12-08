"""The listing vector index: vectors.npy + rows.json + meta.json, written atomically."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

VECTORS = "vectors.npy"
ROWS = "rows.json"
META = "meta.json"


@dataclass
class ListingIndex:
    ids: list[str] = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 384), dtype=np.float32))
    rows: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, rows: Sequence[dict], vectors: np.ndarray, meta: dict) -> "ListingIndex":
        return cls(ids=[str(r["id"]) for r in rows], vectors=vectors.astype(np.float32),
                   rows=[dict(r) for r in rows], meta=dict(meta))

    def upsert(self, rows: Sequence[dict], vectors: np.ndarray) -> int:
        """Add or replace rows by id. Returns how many were new."""
        by_id = {rid: i for i, rid in enumerate(self.ids)}
        added = 0
        for row, vector in zip(rows, vectors):
            rid = str(row["id"])
            if rid in by_id:
                self.rows[by_id[rid]] = dict(row)
                self.vectors[by_id[rid]] = vector
            else:
                by_id[rid] = len(self.ids)
                self.ids.append(rid)
                self.rows.append(dict(row))
                self.vectors = np.vstack([self.vectors, vector.reshape(1, -1)])
                added += 1
        return added

    def drop(self, ids: Sequence[str]) -> int:
        gone = {str(i) for i in ids}
        if not gone:
            return 0
        keep = [i for i, rid in enumerate(self.ids) if rid not in gone]
        removed = len(self.ids) - len(keep)
        self.ids = [self.ids[i] for i in keep]
        self.rows = [self.rows[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), dtype=np.float32)
        return removed

    def replace_row(self, row: dict) -> None:
        rid = str(row["id"])
        if rid in self.ids:
            self.rows[self.ids.index(rid)] = dict(row)

    # ------------------------------------------------------------------ query
    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.size else 384

    def scores(self, vector: np.ndarray) -> np.ndarray:
        if not self.ids:
            return np.zeros((0,), dtype=np.float32)
        return self.vectors @ vector.reshape(-1).astype(np.float32)

    # ------------------------------------------------------------------- disk
    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(dir=directory))
        np.save(tmp / VECTORS, self.vectors)
        (tmp / ROWS).write_text(json.dumps(self.rows, ensure_ascii=False), encoding="utf-8")
        (tmp / META).write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")
        for name in (VECTORS, ROWS, META):
            os.replace(tmp / name, directory / name)
        tmp.rmdir()

    @classmethod
    def load(cls, directory: str | Path) -> "ListingIndex | None":
        directory = Path(directory)
        if not all((directory / n).exists() for n in (VECTORS, ROWS, META)):
            return None
        vectors = np.load(directory / VECTORS)
        rows = json.loads((directory / ROWS).read_text(encoding="utf-8"))
        meta = json.loads((directory / META).read_text(encoding="utf-8"))
        return cls(ids=[str(r["id"]) for r in rows], vectors=vectors.astype(np.float32),
                   rows=rows, meta=meta)
