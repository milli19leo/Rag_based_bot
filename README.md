# CRIS RAG-Based Chatbot

A retrieval-based chatbot prototype built around a railway question-and-answer dataset. It uses Sentence Transformers to encode questions, FAISS for nearest-neighbour retrieval, and Flask to expose the retrieval pipeline to a frontend.

> **Scope:** This repository currently implements semantic retrieval and extractive answer selection. It does not contain a backend LLM call or an Ollama integration. When the nearest result is outside the configured distance threshold, the API returns `source: "gemini_needed"` so an existing frontend can invoke its own fallback.

## What it does

- Embeds dataset questions with `all-MiniLM-L6-v2`.
- Builds a FAISS `IndexFlatL2` index.
- Retrieves the nearest question records for a user query.
- Returns the stored answer only when the nearest L2 distance passes a configurable threshold.
- Exposes ask, search, and status endpoints through Flask.
- Shares one retrieval implementation between the API and command-line interface.

## Architecture

### Ingestion

```text
data/dataset.txt
      |
      v
Parse Q:/A: records (multi-line answers supported)
      |
      v
Sentence Transformers embeddings
      |
      v
FAISS IndexFlatL2
      |
      +----> vectorstore/index.faiss
      |
      +----> vectorstore/chunks.json
```

### Runtime query

```text
Client
  |
  v
Flask API (/api/ask or /api/search)
  |
  v
RAGPipeline
  |
  +--> SentenceTransformer query embedding
  |
  +--> FAISS nearest-neighbour search
  |
  +--> Distance threshold
         |
         +--> Match: return stored answer
         |
         +--> No match: source = "gemini_needed"
```

The generator is extractive: it returns an answer stored in the retrieved record. It does not synthesize a new answer from multiple chunks.

## Repository layout

```text
Rag_based_bot/
├── app.py                  # Flask application and REST endpoints
├── config.py               # Environment-driven settings and absolute paths
├── main.py                 # Interactive CLI
├── requirements.txt
├── data/
│   └── dataset.txt         # Source Q&A dataset
├── server/
│   ├── __init__.py
│   ├── ingest.py           # Dataset parser and FAISS index builder
│   ├── pipeline.py         # Shared retrieval and answer-selection pipeline
│   ├── retriever.py        # Compatibility adapter to shared pipeline
│   └── generator.py        # Extractive answer helper
├── tests/
│   ├── test_api.py
│   └── test_ingest.py
└── vectorstore/
    ├── index.faiss         # Generated FAISS index
    └── chunks.json         # Generated records aligned with the index
```

## Setup

Python 3.10+ is recommended.

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/milli19leo/Rag_based_bot.git
cd Rag_based_bot
python -m venv .venv
```

Activate it:

**Windows**
```powershell
.venv\Scripts\activate
```

**Linux/macOS**
```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Build or rebuild the vector store

Run from the repository root:

```bash
python -m server.ingest
```

This reads `data/dataset.txt` and creates `vectorstore/index.faiss` and `vectorstore/chunks.json`. Re-run ingestion whenever the dataset or embedding model changes. The index and JSON records must always be regenerated together.

### 4. Start the API

```bash
python app.py
```

The API listens on `http://127.0.0.1:5000`.

### 5. Run the CLI

```bash
python main.py
```

Type `exit` or `quit` to stop.

### 6. Run tests

```bash
pytest -q
```

## API

### Ask a question

**POST** `/api/ask`

Request:
```json
{
  "question": "What is CRIS?"
}
```

Successful retrieval:
```json
{
  "answer": "Answer stored in the dataset",
  "source": "rag",
  "confidence": 0.9,
  "distance": 0.2,
  "retrieved": [
    {
      "question": "What is CRIS?",
      "answer": "Answer stored in the dataset",
      "category": "",
      "distance": 0.2
    }
  ]
}
```

If the nearest match is outside the threshold, `answer` is `null` and `source` is `gemini_needed`. This preserves the existing frontend fallback contract; the backend itself does not call Gemini.

### Search retrieved records

**POST** `/api/search`

Request:
```json
{
  "query": "railway information system",
  "top_k": 3
}
```

`top_k` must be an integer from 1 to 10.

### Service status

**GET** `/api/status`

Returns readiness and the number of loaded records. If the vector store is missing or inconsistent, the endpoint returns HTTP 503 with an error message.

## Configuration

Settings can be supplied through environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `RAG_EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence Transformer model |
| `RAG_TOP_K` | `3` | Number of records retrieved |
| `RAG_MIN_DISTANCE_THRESHOLD` | `1.2` | Maximum L2 distance accepted for direct answer selection |
| `RAG_MAX_TOP_K` | `10` | API upper bound for requested result count |
| `RAG_DATA_PATH` | `data/dataset.txt` | Input dataset path |
| `RAG_VECTORSTORE_DIR` | `vectorstore/` | Generated index and JSON directory |

The `confidence` response field is retained for compatibility with the existing frontend. It is a simple distance-derived heuristic, **not** a calibrated probability or an evaluation metric. The L2 threshold is also a heuristic and should be tuned against a labelled validation set.

## Dataset format

Records use `Q:` and `A:` prefixes. Answers may span multiple lines. An optional `Category:` line can be included.

```text
Q: What is CRIS?
A: The Centre for Railway Information Systems.
It develops information systems for Indian Railways.
Category: Organization
```

Commas inside answers are preserved.

## Current limitations

- Retrieval is based on question embeddings; answer text is not independently indexed.
- The answer is selected from one retrieved record; there is no LLM-based synthesis.
- The threshold and confidence heuristic have not been calibrated through a documented retrieval evaluation.
- There is no authentication or rate limiting in this prototype.
- CORS is enabled broadly for development; restrict allowed origins before deployment.
- Automated tests cover parser and API behavior, but not live embedding quality or end-to-end model performance.

## Next engineering steps

1. Add a labelled evaluation set and report Recall@K, MRR, and threshold precision/recall.
2. Add a genuine generation stage with grounded context, source attribution, and prompt-injection handling if generative answers are required.
3. Add production configuration for CORS, authentication, logging, timeouts, and deployment.
4. Consider hybrid lexical + semantic retrieval only after measuring the current baseline.

## Acknowledgement

This prototype was developed as part of AI/ML internship work at the Centre for Railway Information Systems (CRIS).
