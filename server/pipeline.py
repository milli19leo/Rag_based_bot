from app.retriever import retrieve


class RAGPipeline:
    def __init__(self):
        pass

    def ask(self, question: str):
        results = retrieve(question, top_k=1)

        if not results:
            return "No relevant answer found."

        return results[0]["answer"]
