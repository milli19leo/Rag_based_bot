# CRIS RAG-Based Chatbot

A Retrieval-Augmented Generation (RAG) chatbot prototype built for the Centre for Railway Information Systems (CRIS). The repository implements semantic retrieval over a structured railway question-and-answer dataset using **Sentence Transformers** and **FAISS**, with a Flask API exposing the retrieval workflow to a frontend.

> **Implementation note:** The current code in this repository does not contain an Ollama integration. The Flask API returns a `gemini_needed` signal when the retrieved result does not meet its confidence threshold, leaving the fallback generation step to the frontend. The README documents the code currently present in the repository rather than claiming an Ollama-based generation path.

## Features

- **Semantic retrieval:** Encodes user queries with `all-MiniLM-L6-v2` and searches the FAISS index.
- **FAISS vector search:** Uses `IndexFlatL2` with L2 distance to retrieve the nearest question embeddings.
- **Structured knowledge base:** Parses question-and-answer entries, including optional categories, from `data/dataset.txt`.
- **Confidence-gated answers:** The Flask API returns a retrieved answer only when the best match is within the configured L2 distance threshold.
- **REST API:** Provides endpoints for asking questions, inspecting raw retrieval results, and checking service/index status.
- **CORS support:** Allows a separate frontend application to call the Flask API.

## Architecture

### Data ingestion

```text
data/dataset.txt
      |
      v
Parse Q&A records
      |
      v
Encode questions with all-MiniLM-L6-v2
      |
      v
Build FAISS IndexFlatL2
      |
      +----> vectorstore/index.faiss
      |
      +----> vectorstore/chunks.json
```

### Query flow

```text
User question
     |
     v
Flask API: POST /api/ask
     |
     v
Sentence Transformer query embedding
     |
     v
FAISS nearest-neighbour search (Top-K)
     |
     v
L2 distance threshold check
     |
     +---- Match within threshold ----> Return retrieved answer
     |
     +---- Low-confidence / no match -> Return "gemini_needed"
                                          for frontend fallback
```

The current Flask backend performs retrieval and confidence gating. It does not itself invoke an LLM to generate a new answer.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| API backend | Flask |
| Cross-origin requests | Flask-CORS |
| Embedding model | Sentence Transformers — `all-MiniLM-L6-v2` |
| Vector index | FAISS — `IndexFlatL2` |
| Numerical operations | NumPy |
| Knowledge store | JSON chunks + FAISS index |

## Repository Structure

```text
Rag_based_bot/
├── app.py                  # Flask API, retrieval and confidence gating
├── config.py               # Configuration values
├── main.py                 # CLI entry point (see implementation note below)
├── requirements.txt
├── data/
│   └── dataset.txt         # Source Q&A dataset
├── server/
│   ├── ingest.py           # Dataset parsing, embedding and FAISS index creation
│   ├── retriever.py        # Standalone retrieval module
│   ├── generator.py        # Direct-answer generator for retrieved context
│   └── pipeline.py         # Simple RAG pipeline wrapper
├── vectorstore/
│   ├── index.faiss         # Persisted FAISS index
│   └── chunks.json         # Q&A records aligned with the index
└── embeddings/
```

## Getting Started

### Prerequisites

- Python 3.10 or later
- pip

### 1. Clone the repository

```bash
git clone https://github.com/milli19leo/Rag_based_bot.git
cd Rag_based_bot
```

### 2. Create and activate a virtual environment

**Windows (PowerShell / Command Prompt):**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Build the FAISS vector store

Run ingestion from the repository root:

```bash
python server/ingest.py
```

This reads `data/dataset.txt`, embeds each question, creates a FAISS `IndexFlatL2` index, and writes:

- `vectorstore/index.faiss`
- `vectorstore/chunks.json`

Run ingestion again whenever the source dataset changes.

### 5. Start the Flask API

```bash
python app.py
```

The API starts on:

```text
http://localhost:5000
```

The embedding model is loaded when the Flask application starts. Ensure the vector-store files exist before starting the API.

## API Reference

### Ask a question

**Endpoint:** `POST /api/ask`

**Request:**

```json
{
  "question": "Enter your question here"
}
```

**Successful RAG-match response:**

```json
{
  "answer": "Retrieved answer from the knowledge base",
  "source": "rag",
  "confidence": 0.85,
  "retrieved": [
    {
      "answer": "Retrieved answer from the knowledge base",
      "question": "Related question from the dataset",
      "category": "Example category",
      "distance": 0.3
    }
  ]
}
```

When no sufficiently close match is found, the API returns `source: "gemini_needed"` and `answer: null`. The frontend can use this signal to invoke its configured fallback.

### Retrieve matching records

**Endpoint:** `POST /api/search`

**Request:**

```json
{
  "query": "Enter a search query",
  "top_k": 3
}
```

Returns the nearest records from the FAISS index, including their question, answer, category and L2 distance.

### Check service status

**Endpoint:** `GET /api/status`

Returns the service status, number of loaded records and whether the FAISS index is available.

## Configuration

The Flask API currently defines these retrieval settings in `app.py`:

| Setting | Current value | Purpose |
|---|---:|---|
| Embedding model | `all-MiniLM-L6-v2` | Encodes dataset questions and user queries |
| `TOP_K` | `3` | Maximum number of nearest records retrieved |
| `MIN_DISTANCE_THRESHOLD` | `1.2` | Maximum L2 distance accepted for a direct RAG answer |

For the current `IndexFlatL2` implementation, a smaller distance indicates a closer vector match. The threshold is a project-specific heuristic and should be validated against representative queries before being treated as a calibrated confidence score.

## Important Repository Notes

- `app.py` is the Flask API entry point and implements the threshold-based RAG response flow.
- `server/ingest.py` builds the vector store from the question-and-answer dataset.
- The current `main.py` imports `app.pipeline`, but the repository contains `server/pipeline.py` rather than an `app` package. Treat this CLI entry point as outdated until the import/package structure is reconciled.
- `config.py` contains configuration values, including an LLM model setting, but those values are not wired into the Flask retrieval flow shown in `app.py`.
- The current API's `confidence` field is a distance-derived heuristic, not a statistically calibrated probability.

## Potential Improvements

- Consolidate the duplicate retrieval paths into one maintained pipeline.
- Move model names, paths, Top-K and threshold settings into a single configuration module.
- Add request validation, structured error handling and retrieval tests.
- Evaluate retrieval quality on a held-out query set and tune the distance threshold empirically.
- Integrate and document the actual LLM fallback in the backend if server-side generation is required.
- Add source identifiers or citations to retrieved answers.

## Acknowledgements

Developed as part of AI/ML internship work at the **Centre for Railway Information Systems (CRIS)**.
