from app import create_app


class FakePipeline:
    docs = [{"question": "Q", "answer": "A"}]
    index = object()

    def ask(self, question):
        return {
            "answer": "A" if question == "Q" else None,
            "source": "rag" if question == "Q" else "gemini_needed",
            "distance": 0.2,
            "retrieved": [{"question": "Q", "answer": "A", "category": "", "distance": 0.2}],
        }

    def retrieve(self, query, top_k=3):
        return [{"question": query, "answer": "A", "distance": 0.2}][:top_k]


def test_ask_returns_retrieved_answer():
    client = create_app(FakePipeline()).test_client()
    response = client.post("/api/ask", json={"question": "Q"})

    assert response.status_code == 200
    assert response.get_json()["answer"] == "A"
    assert response.get_json()["source"] == "rag"


def test_ask_rejects_empty_question():
    client = create_app(FakePipeline()).test_client()
    response = client.post("/api/ask", json={"question": "  "})

    assert response.status_code == 400


def test_search_validates_top_k():
    client = create_app(FakePipeline()).test_client()
    response = client.post("/api/search", json={"query": "hello", "top_k": 100})

    assert response.status_code == 400


def test_search_returns_results():
    client = create_app(FakePipeline()).test_client()
    response = client.post("/api/search", json={"query": "hello", "top_k": 2})

    assert response.status_code == 200
    assert len(response.get_json()["results"]) == 1
