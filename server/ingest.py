"""Build the FAISS vector store. Run with: python -m server.ingest"""
from __future__ import annotations
import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from config import DATA_PATH, EMBEDDING_MODEL, VECTORSTORE_DIR


def parse_dataset(path: str | Path) -> list[dict[str, str]]:
    """Parse Q:/A: records; supports multiline answers and optional Category: lines."""
    docs = []
    question = None
    answer_lines = []
    category = ""
    mode = None

    def save_record():
        if question and answer_lines:
            answer = "\n".join(answer_lines).strip()
            if answer:
                docs.append({"question": question.strip(), "answer": answer,
                             "category": category.strip()})

    with Path(path).open("r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            prefix, separator, value = line.partition(":")
            key = prefix.strip().lower()
            if separator and key == "q":
                save_record()
                question, answer_lines, category, mode = value.strip(), [], "", "question"
            elif separator and key == "a":
                if question is None:
                    continue
                answer_lines = [value.strip()] if value.strip() else []
                mode = "answer"
            elif separator and key in {"category", "topic"} and question is not None:
                category = value.strip()
            elif mode == "answer":
                answer_lines.append(line)
    save_record()
    return docs


def build_vectorstore(data_path: str | Path = DATA_PATH,
                      vectorstore_dir: str | Path = VECTORSTORE_DIR,
                      model_name: str = EMBEDDING_MODEL) -> int:
    docs = parse_dataset(data_path)
    if not docs:
        raise ValueError(f"No Q/A records found in {data_path}")
    model = SentenceTransformer(model_name)
    vectors = model.encode([d["question"] for d in docs],
                           convert_to_numpy=True, show_progress_bar=True)
    vectors = np.asarray(vectors, dtype="float32")
    if vectors.ndim != 2 or vectors.shape[0] != len(docs):
        raise ValueError("Embedding model returned an unexpected vector shape.")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    output_dir = Path(vectorstore_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_dir / "index.faiss"))
    with (output_dir / "chunks.json").open("w", encoding="utf-8") as file:
        json.dump(docs, file, ensure_ascii=False, indent=2)
    print(f"Indexed {len(docs)} Q/A records in {output_dir}")
    return len(docs)


if __name__ == "__main__":
    build_vectorstore()
