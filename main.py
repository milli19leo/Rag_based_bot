"""Interactive command-line interface for the RAG chatbot."""
from server.pipeline import RAGPipeline

def main():
    rag = RAGPipeline()
    print("RAG chatbot ready. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("\nAsk: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        if not question:
            continue
        result = rag.ask(question)
        if result["answer"]:
            print(f"Answer: {result['answer']}")
        else:
            print("No sufficiently close match found in the local dataset.")
        if result["distance"] is not None:
            print(f"Nearest-match L2 distance: {result['distance']:.4f}")

if __name__ == "__main__":
    main()
