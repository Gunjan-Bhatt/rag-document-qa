# RAG-Based Document Question Answering System

A Retrieval-Augmented Generation (RAG) starter application that answers questions using the content of local text and Markdown documents. It demonstrates document loading, chunking, embeddings, vector search, and answer synthesis.

## Architecture
Documents → text chunks → embeddings → local vector index → relevant context → LLM answer.

## Features
- Load .txt and .md documents from `data/documents/`.
- Split long documents into overlapping chunks.
- Build a local Chroma vector index with sentence-transformer embeddings.
- Retrieve the most relevant chunks for a question.
- Generate an answer using an optional OpenAI-compatible chat model.
- If no LLM key is configured, show retrieved evidence rather than pretending to generate an LLM answer.

## Setup
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Add your own .txt or .md files under `data/documents/`, then build the index:
```bash
python -m src.ingest
```

Ask a question:
```bash
python -m src.ask "What does the document say about the project timeline?"
```

## Configuration
Copy `.env.example` to `.env` and set `OPENAI_API_KEY` if you want LLM answer synthesis. Keep secrets out of Git. The default embedding model is downloaded by sentence-transformers on first use.

## Notes
This is a reproducible starter implementation. It does not claim a benchmark score. Answer quality depends on the documents, chunking, embedding model, and configured LLM.

## Layout
- `src/ingest.py`: loads, chunks, embeds, and indexes documents.
- `src/ask.py`: retrieves evidence and optionally calls an LLM.
- `src/config.py`: shared paths and configuration.
- `data/documents/`: place source documents here.

## License
MIT
