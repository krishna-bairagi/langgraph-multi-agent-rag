# LangGraph Multi-Agent RAG

[![CI](https://github.com/krishna-bairagi/langgraph-multi-agent-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/langgraph-multi-agent-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-oriented, stateful **Multi-Agent Retrieval-Augmented Generation (RAG)** pipeline built with **LangGraph**, **hybrid BM25 + dense cosine retrieval**, **multi-layer safety guardrails**, **running conversation summarization**, and **FastAPI**.

Runs completely offline with a deterministic `LocalSynthesisLLM` for zero-key demos and CI tests, and supports pluggable **Google Gemini**, **OpenAI**, **OpenSearch**, and **Qdrant** adapters.

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> GI[guardrail_input<br/>Injection / Safety / Topic Filter]
    GI --> RT[router<br/>Intent & Policy Routing]

    RT -->|rag| RET[rag_retrieve<br/>Hybrid BM25 + Dense Cosine + RRF]
    RT -->|direct| DIR[direct_response<br/>Conversational Agent]
    RT -->|blocked| BLK[blocked_response<br/>Policy Refusal Agent]

    RET --> GRD[grade_documents<br/>Relevance Grading]
    GRD -->|relevant docs found<br/>or max retries reached| GEN[generate_answer<br/>Grounded Synthesis]
    GRD -->|no relevant docs<br/>and retries remaining| RW[rewrite_query<br/>Query Reformulation]
    RW --> RET

    GEN --> GO[guardrail_output<br/>Safety Check & Secret Redaction]
    DIR --> GO
    BLK --> GO

    GO --> SUM[summarize_history<br/>Running Context Compaction]
    SUM --> END([END])
```

---

## Key Features

- **Stateful LangGraph `StateGraph`**: Typed `AgentState` tracking active queries, routing decisions, retrieved documents, document relevance grades, guardrail flags, execution trace, conversation history, and running summaries.
- **Multi-Layer Safety Guardrails (`guardrails.py`)**:
  - Prompt-injection detection (instruction overrides, system-prompt exfiltration, jailbreak patterns)
  - Blocked / harmful content filtering
  - Configurable disallowed and allowlisted topic boundaries
  - Output secret & PII redaction (API keys, bearer tokens, SSNs)
- **Hybrid Retrieval & Reranking (`retriever.py`)**:
  - `HybridLocalRetriever` combining Okapi BM25 lexical scoring, dense cosine similarity over pluggable `BaseEmbedder` (with zero-dependency `HashingEmbedder`), Reciprocal Rank Fusion (RRF), phrase-match boosting, and progressive fallback
  - Pluggable `OpenSearchRetriever` and `QdrantRetriever` adapters
- **Corrective RAG Loop (`agents.py` & `graph.py`)**: Grades retrieved documents and conditionally triggers `rewrite_query -> rag_retrieve` when initial hits fall below the relevance threshold.
- **Running Conversation Summarizer (`summarizer.py`)**: Automatically compacts older turns into a bounded running summary whenever turn-count or token thresholds are exceeded.
- **Pluggable LLM Backends (`llm.py`)**: Zero-key deterministic `LocalSynthesisLLM` plus `GeminiLLM` (`google-genai`) and `OpenAILLM` (`openai`).
- **FastAPI Service (`api.py`)**: Typed Pydantic v2 endpoints (`POST /ingest`, `POST /chat`, `GET /health`).

---

## Project Structure

```text
src/multi_agent_rag/
├── state.py        # Typed AgentState and Pydantic v2 domain models
├── guardrails.py   # Multi-layer input & output safety guardrails
├── retriever.py    # BaseRetriever, HybridLocalRetriever, OpenSearch & Qdrant adapters
├── summarizer.py   # Turn- and token-aware running conversation summarizer
├── llm.py          # Pluggable LLM interface (LocalSynthesisLLM, GeminiLLM, OpenAILLM)
├── agents.py       # Specialized LangGraph agent nodes
├── graph.py        # Compiled LangGraph StateGraph + MultiAgentRAGPipeline facade
└── api.py          # FastAPI application (POST /chat, POST /ingest, GET /health)
```

---

## Quickstart

### 1. Install with `uv`

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Optional cloud provider extras:

```bash
uv pip install --python .venv/bin/python -e ".[gemini,openai,opensearch,qdrant]"
```

### 2. Run the Offline Quickstart Script

```bash
.venv/bin/python examples/quickstart.py
```

### 3. Use in Python

```python
from multi_agent_rag import MultiAgentRAGPipeline, RetrievedDocument

pipeline = MultiAgentRAGPipeline()
pipeline.ingest_documents([
    RetrievedDocument(
        doc_id="doc-1",
        content="LangGraph models agent workflows as stateful graphs with conditional edges.",
        metadata={"source": "docs"},
    ),
])

result = pipeline.run("How does LangGraph model agent workflows?", session_id="user-1")
print(result["route"])          # "rag"
print(result["trace"])          # ['guardrail_input', 'router', 'rag_retrieve', ...]
print(result["final_answer"])
```

---

## FastAPI Service

Start the local API server:

```bash
.venv/bin/uvicorn multi_agent_rag.api:app --reload --port 8000
```

### Health Check

```bash
curl http://localhost:8000/health
```

### Ingest Documents

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "doc_id": "rag-1",
        "content": "Hybrid retrieval combines BM25 lexical scoring with dense vector cosine similarity.",
        "metadata": {"category": "retrieval"}
      }
    ]
  }'
```

### Chat

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "session-42",
    "query": "How does hybrid retrieval work?"
  }'
```

---

## Running Tests & Linting

```bash
.venv/bin/pytest -v
.venv/bin/ruff check src tests
```

---

## License

MIT License — Copyright (c) 2026 Krishna Bairagi. See [LICENSE](LICENSE).
