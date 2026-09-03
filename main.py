from app.pipeline import RAGPipeline

rag = RAGPipeline()

while True:
    q = input("Ask: ")
    print(rag.ask(q))
