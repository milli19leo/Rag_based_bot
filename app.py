"""
IR-MARSgpt Flask Backend
Integrates FAISS RAG pipeline with Gemini fallback
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import json
import faiss
import numpy as np

app = Flask(__name__)
CORS(app)  # Allow frontend to call this API

# ─── CONFIG ──────────────────────────────────────────
INDEX_PATH = "vectorstore/index.faiss"
DOCS_PATH  = "vectorstore/chunks.json"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 3
MIN_DISTANCE_THRESHOLD = 1.2   # L2 distance; lower = more confident match

# ─── LOAD MODELS & INDEX (once at startup) ───────────
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(EMBEDDING_MODEL)

index = None
docs  = []

def load_vectorstore():
    global index, docs
    if os.path.exists(INDEX_PATH) and os.path.exists(DOCS_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(DOCS_PATH, "r", encoding="utf-8") as f:
            docs = json.load(f)
        print(f"[RAG] Loaded {len(docs)} docs from vectorstore.")
    else:
        print("[RAG] WARNING: vectorstore not found. Run ingest.py first.")

load_vectorstore()

# ─── RETRIEVER ────────────────────────────────────────
def retrieve(query: str, top_k: int = TOP_K):
    if index is None or not docs:
        return []
    vec = model.encode([query], convert_to_numpy=True).astype("float32")
    distances, indices = index.search(vec, top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < len(docs):
            results.append({
                "answer":   docs[idx]["answer"],
                "question": docs[idx]["question"],
                "category": docs[idx].get("category", ""),
                "distance": float(dist)
            })
    return results

# ─── GENERATOR ────────────────────────────────────────
def generate(query: str):
    """
    1. Try RAG: return best match if confident enough.
    2. Otherwise return None so the frontend falls back to Gemini.
    """
    results = retrieve(query, top_k=TOP_K)
    if not results:
        return None, []

    best = results[0]
    # Only trust the RAG answer when the vector distance is small
    if best["distance"] <= MIN_DISTANCE_THRESHOLD:
        return best["answer"], results
    return None, results   # low confidence → let Gemini handle it

# ─── ROUTES ───────────────────────────────────────────

@app.route("/api/ask", methods=["POST"])
def ask():
    """
    POST { "question": "..." }
    Returns:
      { "answer": "...", "source": "rag"|"gemini_needed",
        "retrieved": [...], "confidence": float }
    """
    data = request.get_json(force=True)
    question = (data.get("question") or "").strip()
    if not question:
        return jsonify({"error": "question is required"}), 400

    answer, retrieved = generate(question)

    confidence = 0.0
    if retrieved:
        # Convert L2 distance to a 0-1 confidence score (lower distance = higher confidence)
        confidence = round(max(0, 1 - retrieved[0]["distance"] / 2), 3)

    if answer:
        return jsonify({
            "answer":     answer,
            "source":     "rag",
            "confidence": confidence,
            "retrieved":  retrieved[:TOP_K]
        })
    else:
        # Signal to the frontend that it should call Gemini
        return jsonify({
            "answer":     None,
            "source":     "gemini_needed",
            "confidence": confidence,
            "retrieved":  retrieved[:TOP_K]
        })


@app.route("/api/search", methods=["POST"])
def search():
    """Raw retrieval endpoint — returns top-k chunks."""
    data = request.get_json(force=True)
    query = (data.get("query") or "").strip()
    k     = int(data.get("top_k", TOP_K))
    if not query:
        return jsonify({"error": "query is required"}), 400
    results = retrieve(query, top_k=k)
    return jsonify({"results": results})


@app.route("/api/status", methods=["GET"])
def status():
    return jsonify({
        "status":    "ok",
        "docs":      len(docs),
        "index_ready": index is not None
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)