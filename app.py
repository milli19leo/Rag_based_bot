"""Flask API for the CRIS RAG chatbot."""
from flask import Flask, jsonify, request
from flask_cors import CORS
from config import MAX_TOP_K, TOP_K
from server.pipeline import RAGPipeline


def create_app(pipeline=None):
    app = Flask(__name__)
    CORS(app)
    rag = pipeline

    def get_pipeline():
        nonlocal rag
        if rag is None:
            rag = RAGPipeline()
        return rag

    @app.get("/api/status")
    def status():
        try:
            service = get_pipeline()
            return jsonify({"status": "ok", "docs": len(service.docs),
                            "index_ready": service.index is not None})
        except (FileNotFoundError, ValueError) as exc:
            return jsonify({"status": "not_ready", "docs": 0,
                            "index_ready": False, "error": str(exc)}), 503

    @app.post("/api/ask")
    def ask():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        question = data.get("question")
        if not isinstance(question, str) or not question.strip():
            return jsonify({"error": "question must be a non-empty string."}), 400
        try:
            result = get_pipeline().ask(question.strip())
        except (FileNotFoundError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 503
        distance = result["distance"]
        # Legacy heuristic retained for frontend compatibility; not calibrated confidence.
        heuristic = round(max(0.0, 1.0 - distance / 2.0), 3) if distance is not None else 0.0
        return jsonify({"answer": result["answer"], "source": result["source"],
                        "confidence": heuristic, "distance": distance,
                        "retrieved": result["retrieved"][:TOP_K]})

    @app.post("/api/search")
    def search():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        query = data.get("query")
        if not isinstance(query, str) or not query.strip():
            return jsonify({"error": "query must be a non-empty string."}), 400
        raw_k = data.get("top_k", TOP_K)
        try:
            if isinstance(raw_k, bool):
                raise ValueError
            k = int(raw_k)
            if str(k) != str(raw_k).strip() or not 1 <= k <= MAX_TOP_K:
                raise ValueError
        except (TypeError, ValueError, AttributeError):
            return jsonify({"error": f"top_k must be an integer between 1 and {MAX_TOP_K}."}), 400
        try:
            results = get_pipeline().retrieve(query.strip(), top_k=k)
        except (FileNotFoundError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 503
        return jsonify({"results": results})

    return app


app = create_app()
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
