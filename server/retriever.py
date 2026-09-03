import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = "vectorstore/index.faiss"
DOCS_PATH = "vectorstore/chunks.json"

model = SentenceTransformer("all-MiniLM-L6-v2")

# load once (not per request in production)
index = faiss.read_index(INDEX_PATH)

with open(DOCS_PATH, "r", encoding="utf-8") as f:
    docs = json.load(f)


def retrieve(query, top_k=1):
    query_vec = model.encode([query], convert_to_numpy=True).astype("float32")

    distances, indices = index.search(query_vec, top_k)

    results = []

    for i in indices[0]:
        if i < len(docs):
            results.append(docs[i])
        else:
            print("Index mismatch detected")

    return results
