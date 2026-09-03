import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_PATH = "data/dataset.txt"
INDEX_PATH = "vectorstore/index.faiss"
CHUNKS_PATH = "vectorstore/chunks.json"

model = SentenceTransformer("all-MiniLM-L6-v2")


def parse_dataset(path):

    docs = []

    current_q = None
    current_a_lines = []
    current_category = None

    mode = None

    with open(path, encoding="utf-8") as f:

        for raw in f:

            line = raw.rstrip()

            if not line:
                continue

            lower = line.lower()

            # NEW QUESTION
            if lower.startswith("q:"):

                # save previous
                if current_q and current_a_lines:

                    docs.append({
                        "question": current_q,
                        "answer": "\n".join(current_a_lines).strip(),
                        "category": current_category
                    })

                current_q = line.split(":",1)[1].strip()

                current_a_lines = []
                current_category = None

                mode = "q"


            # START ANSWER
            elif lower.startswith("a:"):

                answer_part = line.split(":",1)[1].strip()

                if "," in answer_part:

                    answer_part, current_category = answer_part.rsplit(",",1)

                    answer_part = answer_part.strip()
                    current_category = current_category.strip()

                current_a_lines.append(answer_part)

                mode = "a"


            # CONTINUE ANSWER
            elif mode == "a":

                current_a_lines.append(line)


    # save last entry
    if current_q and current_a_lines:

        docs.append({
            "question": current_q,
            "answer": "\n".join(current_a_lines).strip(),
            "category": current_category
        })

    return docs

def embed(texts):
    vectors = model.encode(texts, convert_to_numpy=True)
    return vectors.astype("float32")


def run():
    os.makedirs("vectorstore", exist_ok=True)

    docs = parse_dataset(DATA_PATH)

    print(f"Parsed {len(docs)} Q/A pairs")

    # embed only questions (retrieval key)
    question_texts = [doc["question"] for doc in docs]
    vectors = embed(question_texts)

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, INDEX_PATH)

    # store full structured docs
    import json
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2)

    print("Ingestion complete.")


if __name__ == "__main__":
    run()
