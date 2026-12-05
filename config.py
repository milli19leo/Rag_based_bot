"""Central configuration for the RAG service."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = Path(os.getenv("RAG_DATA_PATH", PROJECT_ROOT / "data" / "dataset.txt"))
VECTORSTORE_DIR = Path(os.getenv("RAG_VECTORSTORE_DIR", PROJECT_ROOT / "vectorstore"))
INDEX_PATH = VECTORSTORE_DIR / "index.faiss"
DOCS_PATH = VECTORSTORE_DIR / "chunks.json"
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
TOP_K = int(os.getenv("RAG_TOP_K", "3"))
MIN_DISTANCE_THRESHOLD = float(os.getenv("RAG_MIN_DISTANCE_THRESHOLD", "1.2"))
MAX_TOP_K = int(os.getenv("RAG_MAX_TOP_K", "10"))
