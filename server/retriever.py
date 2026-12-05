"""Compatibility adapter for imports of server.retriever.retrieve."""
from server.pipeline import RAGPipeline
_pipeline = None

def retrieve(query: str, top_k: int = 3):
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline.retrieve(query, top_k=top_k)
