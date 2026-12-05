"""Shared retrieval pipeline used by both the API and CLI."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from config import DOCS_PATH, EMBEDDING_MODEL, INDEX_PATH, MIN_DISTANCE_THRESHOLD, TOP_K


class RAGPipeline:
    def __init__(self, index_path: Path = INDEX_PATH, docs_path: Path = DOCS_PATH,
                 model_name: str = EMBEDDING_MODEL, top_k: int = TOP_K,
                 distance_threshold: float = MIN_DISTANCE_THRESHOLD,
                 model: Any | None = None) -> None:
        self.index_path, self.docs_path = Path(index_path), Path(docs_path)
        self.top_k, self.distance_threshold = top_k, distance_threshold
        self.model = model
        self.index = None
        self.docs: list[dict[str, Any]] = []
        self._load_vectorstore()
        if self.model is None:
            self.model = SentenceTransformer(model_name)

    def _load_vectorstore(self) -> None:
        if not self.index_path.is_file() or not self.docs_path.is_file():
            raise FileNotFoundError(
                "Vector store not found. Run 'python -m server.ingest' from the project root."
            )
        self.index = faiss.read_index(str(self.index_path))
        with self.docs_path.open("r", encoding="utf-8") as file:
            self.docs = json.load(file)
        if not isinstance(self.docs, list):
            raise ValueError("chunks.json must contain a JSON list.")
        if self.index.ntotal != len(self.docs):
            raise ValueError(
                f"Vector store mismatch: index has {self.index.ntotal} vectors "
                f"but chunks.json has {len(self.docs)} records. Rebuild the index."
            )

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []
        k = self.top_k if top_k is None else top_k
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("top_k must be a positive integer.")
        k = min(k, self.index.ntotal)
        if k == 0:
            return []
        vector = self.model.encode([query], convert_to_numpy=True)
        vector = np.asarray(vector, dtype="float32")
        if vector.ndim != 2 or vector.shape[1] != self.index.d:
            raise ValueError("Query embedding dimensions do not match the FAISS index.")
        distances, indices = self.index.search(vector, k)
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.docs):
                continue
            record = self.docs[int(idx)]
            results.append({
                "question": record["question"], "answer": record["answer"],
                "category": record.get("category") or "", "distance": float(distance)
            })
        return results

    def ask(self, question: str) -> dict[str, Any]:
        results = self.retrieve(question)
        best = results[0] if results else None
        matched = best is not None and best["distance"] <= self.distance_threshold
        return {
            "answer": best["answer"] if matched else None,
            # Keep this value for compatibility with the existing frontend.
            "source": "rag" if matched else "gemini_needed",
            "distance": best["distance"] if best else None,
            "retrieved": results,
        }
