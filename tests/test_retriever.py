"""Unit tests for hybrid local retrieval and external retriever adapters."""

from __future__ import annotations

from typing import Any

from multi_agent_rag.retriever import (
    BaseEmbedder,
    HybridLocalRetriever,
    OpenSearchRetriever,
    QdrantRetriever,
)
from multi_agent_rag.state import RetrievedDocument


class _KeywordEmbedder(BaseEmbedder):
    """Minimal deterministic embedder over three semantic dimensions for testing."""

    def embed(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if "graph" in lowered or "workflow" in lowered else 0.0,
            1.0 if "vector" in lowered or "dense" in lowered else 0.0,
            1.0 if "fastapi" in lowered or "endpoint" in lowered else 0.0,
        ]


def _sample_docs() -> list[RetrievedDocument]:
    return [
        RetrievedDocument(
            doc_id="doc-langgraph",
            content=(
                "LangGraph builds stateful multi-agent workflows using typed StateGraph "
                "nodes and conditional edges."
            ),
            metadata={"domain": "agents"},
        ),
        RetrievedDocument(
            doc_id="doc-hybrid",
            content=(
                "Hybrid search combines BM25 lexical scoring with dense vector cosine "
                "similarity and reciprocal rank fusion."
            ),
            metadata={"domain": "retrieval"},
        ),
        RetrievedDocument(
            doc_id="doc-fastapi",
            content=(
                "FastAPI exposes typed POST /chat and POST /ingest endpoints using "
                "Pydantic v2 validation schemas."
            ),
            metadata={"domain": "api"},
        ),
    ]


def test_hybrid_local_retriever_ranks_most_relevant_first() -> None:
    retriever = HybridLocalRetriever(_sample_docs())
    results = retriever.retrieve("How does hybrid BM25 and dense vector search work?", top_k=2)

    assert len(results) == 2
    assert results[0].doc_id == "doc-hybrid"
    assert results[0].score > results[1].score
    assert results[0].lexical_score > 0.0
    assert results[0].dense_score > 0.0


def test_hybrid_local_retriever_metadata_filter_and_progressive_fallback() -> None:
    retriever = HybridLocalRetriever(_sample_docs(), enable_progressive_fallback=True)

    filtered = retriever.retrieve("FastAPI endpoints", top_k=2, metadata_filter={"domain": "api"})
    assert len(filtered) == 1
    assert filtered[0].doc_id == "doc-fastapi"

    # Non-existent metadata filter falls back gracefully across the corpus
    fallback = retriever.retrieve(
        "LangGraph StateGraph workflows",
        top_k=2,
        metadata_filter={"domain": "nonexistent"},
    )
    assert len(fallback) == 2
    assert fallback[0].doc_id == "doc-langgraph"


def test_hybrid_local_retriever_supports_custom_embedder() -> None:
    retriever = HybridLocalRetriever(
        _sample_docs(),
        embedder=_KeywordEmbedder(),
        lexical_weight=0.2,
        dense_weight=0.8,
    )
    results = retriever.retrieve("dense vector", top_k=1)

    assert len(results) == 1
    assert results[0].doc_id == "doc-hybrid"
    assert results[0].dense_score == 1.0


def test_opensearch_retriever_adapter_with_mock_client() -> None:
    class MockOpenSearchClient:
        def __init__(self) -> None:
            self.indexed: list[dict[str, Any]] = []

        def index(self, *, index: str, id: str, body: dict[str, Any]) -> dict[str, Any]:
            self.indexed.append({"index": index, "id": id, "body": body})
            return {"result": "created"}

        def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
            _ = (index, body)
            return {
                "hits": {
                    "hits": [
                        {
                            "_id": "os-1",
                            "_score": 0.92,
                            "_source": {
                                "doc_id": "os-1",
                                "content": "OpenSearch hybrid BM25 + kNN pipeline.",
                                "metadata": {"engine": "opensearch"},
                            },
                        }
                    ]
                }
            }

    mock_client = MockOpenSearchClient()
    retriever = OpenSearchRetriever(index_name="rag-idx", client=mock_client)
    added = retriever.add_documents(
        [RetrievedDocument(doc_id="os-1", content="OpenSearch hybrid BM25 + kNN pipeline.")]
    )
    hits = retriever.retrieve(
        "OpenSearch hybrid",
        top_k=3,
        metadata_filter={"engine": "opensearch"},
    )

    assert added == 1
    assert len(mock_client.indexed) == 1
    assert len(hits) == 1
    assert hits[0].doc_id == "os-1"
    assert hits[0].score == 0.92


def test_qdrant_retriever_adapter_with_mock_client() -> None:
    class MockPoint:
        def __init__(self, pid: str, score: float, payload: dict[str, Any]) -> None:
            self.id = pid
            self.score = score
            self.payload = payload

    class MockQdrantClient:
        def __init__(self) -> None:
            self.upserted: list[dict[str, Any]] = []

        def upsert(self, *, collection_name: str, points: list[dict[str, Any]]) -> None:
            _ = collection_name
            self.upserted.extend(points)

        def search(self, **kwargs: Any) -> list[MockPoint]:
            _ = kwargs
            return [
                MockPoint(
                    "qd-1",
                    0.88,
                    {
                        "doc_id": "qd-1",
                        "content": "Qdrant vector similarity search with payload filters.",
                        "metadata": {"engine": "qdrant"},
                    },
                )
            ]

    mock_client = MockQdrantClient()
    retriever = QdrantRetriever(collection_name="rag-col", client=mock_client)
    added = retriever.add_documents(
        [RetrievedDocument(doc_id="qd-1", content="Qdrant vector similarity search.")]
    )
    hits = retriever.retrieve("Qdrant vector search", top_k=2)

    assert added == 1
    assert len(mock_client.upserted) == 1
    assert len(hits) == 1
    assert hits[0].doc_id == "qd-1"
    assert hits[0].dense_score == 0.88
