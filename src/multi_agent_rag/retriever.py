"""Pluggable hybrid retrievers (local BM25 + dense cosine, OpenSearch, and Qdrant)."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from multi_agent_rag.state import RetrievedDocument

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer."""
    return _TOKEN_RE.findall(text.lower())


class BaseEmbedder(ABC):
    """Abstract interface for dense text embeddings."""

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """Compute a dense embedding vector for a single string."""

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Compute dense embeddings for a sequence of strings."""
        return [self.embed(t) for t in texts]


class HashingEmbedder(BaseEmbedder):
    """Deterministic feature-hashing embedder over word tokens and char n-grams.

    Produces L2-normalized dense vectors offline with zero external dependencies,
    preserving both lexical and subword similarity for cosine retrieval.
    """

    def __init__(self, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self.dimensions = dimensions

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        raw = int.from_bytes(digest, "big")
        bucket = raw % self.dimensions
        sign = 1.0 if ((raw >> 1) & 1) == 0 else -1.0
        return bucket, sign

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = tokenize(text)
        if not tokens:
            return vec

        for tok in tokens:
            idx, sign = self._hash_feature(f"w:{tok}")
            vec[idx] += sign * 2.0
            padded = f"<{tok}>"
            for i in range(max(0, len(padded) - 2)):
                trigram = padded[i : i + 3]
                t_idx, t_sign = self._hash_feature(f"c:{trigram}")
                vec[t_idx] += t_sign * 0.5

        for i in range(len(tokens) - 1):
            b_idx, b_sign = self._hash_feature(f"b:{tokens[i]}_{tokens[i + 1]}")
            vec[b_idx] += b_sign * 1.5

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity mapped into [0.0, 1.0] for retrieval scoring."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    raw = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, raw))


@dataclass
class DocumentRecord:
    """Internal indexed representation of a document."""

    doc_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    tokens: list[str] = field(default_factory=list)
    term_freqs: Counter[str] = field(default_factory=Counter)
    embedding: list[float] = field(default_factory=list)


class BaseRetriever(ABC):
    """Abstract retriever contract used across the LangGraph pipeline."""

    @abstractmethod
    def add_documents(self, documents: Sequence[RetrievedDocument]) -> int:
        """Index documents into the retriever backend and return count added."""

    @abstractmethod
    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        """Retrieve ranked documents for a query."""

    @property
    def document_count(self) -> int:
        """Total number of indexed documents (optional for remote stores)."""
        return 0


class HybridLocalRetriever(BaseRetriever):
    """In-memory hybrid retriever combining BM25 lexical scoring and dense cosine similarity.

    Features:
    - Okapi BM25 lexical scoring with normalized scores
    - Dense cosine similarity over any pluggable `BaseEmbedder`
    - Weighted hybrid fusion + Reciprocal Rank Fusion (RRF) + phrase-match reranking
    - Progressive fallback when strict score or metadata constraints return too few hits
    """

    def __init__(
        self,
        documents: Sequence[RetrievedDocument] = (),
        *,
        embedder: BaseEmbedder | None = None,
        lexical_weight: float = 0.55,
        dense_weight: float = 0.45,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        enable_progressive_fallback: bool = True,
    ) -> None:
        if lexical_weight < 0 or dense_weight < 0 or (lexical_weight + dense_weight) == 0:
            raise ValueError("lexical_weight and dense_weight must be non-negative with sum > 0")
        total = lexical_weight + dense_weight
        self.lexical_weight = lexical_weight / total
        self.dense_weight = dense_weight / total
        self.bm25_k1 = bm25_k1
        self.bm25_b = bm25_b
        self.enable_progressive_fallback = enable_progressive_fallback
        self.embedder = embedder or HashingEmbedder()

        self._records: dict[str, DocumentRecord] = {}
        self._doc_freqs: Counter[str] = Counter()
        self._avg_doc_len: float = 0.0

        if documents:
            self.add_documents(documents)

    @property
    def document_count(self) -> int:
        return len(self._records)

    def add_documents(self, documents: Sequence[RetrievedDocument]) -> int:
        added = 0
        for doc in documents:
            tokens = tokenize(doc.content)
            embedding = self.embedder.embed(doc.content)
            self._records[doc.doc_id] = DocumentRecord(
                doc_id=doc.doc_id,
                content=doc.content,
                metadata=dict(doc.metadata),
                tokens=tokens,
                term_freqs=Counter(tokens),
                embedding=embedding,
            )
            added += 1
        self._rebuild_corpus_stats()
        return added

    def _rebuild_corpus_stats(self) -> None:
        self._doc_freqs = Counter()
        total_len = 0
        for record in self._records.values():
            total_len += len(record.tokens)
            for term in record.term_freqs:
                self._doc_freqs[term] += 1
        self._avg_doc_len = total_len / len(self._records) if self._records else 0.0

    def _matches_filter(
        self,
        metadata: dict[str, Any],
        metadata_filter: dict[str, Any] | None,
    ) -> bool:
        if not metadata_filter:
            return True
        return all(metadata.get(k) == v for k, v in metadata_filter.items())

    def _bm25_score(self, query_tokens: list[str], record: DocumentRecord) -> float:
        if not query_tokens or not record.tokens:
            return 0.0
        n_docs = len(self._records)
        doc_len = len(record.tokens)
        avg_len = self._avg_doc_len or 1.0
        score = 0.0
        for term in query_tokens:
            tf = record.term_freqs.get(term, 0)
            if tf == 0:
                continue
            df = self._doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + self.bm25_k1 * (1.0 - self.bm25_b + self.bm25_b * (doc_len / avg_len))
            score += idf * ((tf * (self.bm25_k1 + 1.0)) / denom)
        return score

    def _score_candidates(
        self,
        query: str,
        candidates: Iterable[DocumentRecord],
    ) -> list[RetrievedDocument]:
        records = list(candidates)
        if not records:
            return []

        query_tokens = tokenize(query)
        query_embedding = self.embedder.embed(query)
        lowered_query = " ".join(query_tokens)

        raw_lexical = [self._bm25_score(query_tokens, rec) for rec in records]
        max_lex = max(raw_lexical) if raw_lexical else 0.0
        norm_lexical = [
            (val / max_lex) if max_lex > 0.0 else 0.0 for val in raw_lexical
        ]
        dense_scores = [cosine_similarity(query_embedding, rec.embedding) for rec in records]

        # Reciprocal Rank Fusion ranks over lexical and dense orderings
        lex_order = sorted(range(len(records)), key=lambda i: raw_lexical[i], reverse=True)
        dense_order = sorted(range(len(records)), key=lambda i: dense_scores[i], reverse=True)
        lex_rank = {idx: rank + 1 for rank, idx in enumerate(lex_order)}
        dense_rank = {idx: rank + 1 for rank, idx in enumerate(dense_order)}

        scored: list[RetrievedDocument] = []
        rrf_k = 60.0
        max_rrf = 2.0 / (rrf_k + 1.0)

        for idx, rec in enumerate(records):
            lex = norm_lexical[idx]
            dense = dense_scores[idx]
            weighted = self.lexical_weight * lex + self.dense_weight * dense
            has_signal = lex > 0.0 or dense > 0.08
            rrf = (
                ((1.0 / (rrf_k + lex_rank[idx])) + (1.0 / (rrf_k + dense_rank[idx]))) / max_rrf
                if has_signal
                else 0.0
            )

            # Lightweight phrase-match rerank boost
            phrase_boost = (
                0.08
                if (len(query_tokens) >= 2 and lowered_query in " ".join(rec.tokens))
                else 0.0
            )

            combined = min(1.0, 0.80 * weighted + 0.20 * rrf + phrase_boost) if has_signal else 0.0
            scored.append(
                RetrievedDocument(
                    doc_id=rec.doc_id,
                    content=rec.content,
                    metadata=dict(rec.metadata),
                    score=round(combined, 4),
                    lexical_score=round(lex, 4),
                    dense_score=round(dense, 4),
                )
            )

        scored.sort(key=lambda d: (d.score, d.lexical_score, d.dense_score), reverse=True)
        return scored

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        if not self._records or not query.strip() or top_k <= 0:
            return []

        filtered_records = [
            rec
            for rec in self._records.values()
            if self._matches_filter(rec.metadata, metadata_filter)
        ]

        # Stage 1: Strict hybrid search with requested metadata filter and min_score
        scored = self._score_candidates(query, filtered_records)
        strict_hits = [doc for doc in scored if doc.score >= min_score]
        if strict_hits or not self.enable_progressive_fallback:
            return strict_hits[:top_k]

        # Stage 2: Relaxed score threshold on filtered candidates
        if scored:
            relaxed_threshold = min_score * 0.5
            relaxed_hits = [doc for doc in scored if doc.score >= relaxed_threshold]
            if relaxed_hits:
                return relaxed_hits[:top_k]
            return scored[:top_k]

        # Stage 3: Fallback across unfiltered corpus if metadata filter yielded zero docs
        if metadata_filter:
            unfiltered = self._score_candidates(query, self._records.values())
            return unfiltered[:top_k]

        return []


class OpenSearchRetriever(BaseRetriever):
    """Adapter for OpenSearch hybrid/BM25+kNN retrieval.

    Accepts either a pre-configured `opensearch-py` client or lazily constructs one
    from `url`. Keeps `opensearch-py` optional at runtime.
    """

    def __init__(
        self,
        *,
        index_name: str = "knowledge-base",
        url: str = "http://localhost:9200",
        embedder: BaseEmbedder | None = None,
        client: Any | None = None,
    ) -> None:
        self.index_name = index_name
        self.url = url
        self.embedder = embedder or HashingEmbedder()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from opensearchpy import OpenSearch
            except ImportError as exc:
                raise ImportError(
                    "opensearch-py is required for OpenSearchRetriever. "
                    "Install with `pip install '.[opensearch]'`."
                ) from exc
            self._client = OpenSearch(hosts=[self.url])
        return self._client

    def add_documents(self, documents: Sequence[RetrievedDocument]) -> int:
        client = self._get_client()
        for doc in documents:
            body = {
                "doc_id": doc.doc_id,
                "content": doc.content,
                "metadata": doc.metadata,
                "embedding": self.embedder.embed(doc.content),
            }
            client.index(index=self.index_name, id=doc.doc_id, body=body)
        return len(documents)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        client = self._get_client()
        must_clauses: list[dict[str, Any]] = [{"match": {"content": query}}]
        filter_clauses = [
            {"term": {f"metadata.{k}": v}} for k, v in (metadata_filter or {}).items()
        ]
        body: dict[str, Any] = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": must_clauses,
                    "filter": filter_clauses,
                }
            },
        }
        response = client.search(index=self.index_name, body=body)
        hits = response.get("hits", {}).get("hits", [])
        results: list[RetrievedDocument] = []
        for hit in hits:
            score = float(hit.get("_score") or 0.0)
            if score < min_score:
                continue
            source = hit.get("_source", {})
            results.append(
                RetrievedDocument(
                    doc_id=str(source.get("doc_id") or hit.get("_id", "")),
                    content=str(source.get("content", "")),
                    metadata=dict(source.get("metadata") or {}),
                    score=score,
                    lexical_score=score,
                )
            )
        return results


class QdrantRetriever(BaseRetriever):
    """Adapter for Qdrant vector search with metadata payload filtering.

    Accepts a pre-configured `qdrant_client.QdrantClient` or lazily connects via `url`.
    """

    def __init__(
        self,
        *,
        collection_name: str = "knowledge-base",
        url: str = "http://localhost:6333",
        embedder: BaseEmbedder | None = None,
        client: Any | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.url = url
        self.embedder = embedder or HashingEmbedder()
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:
                raise ImportError(
                    "qdrant-client is required for QdrantRetriever. "
                    "Install with `pip install '.[qdrant]'`."
                ) from exc
            self._client = QdrantClient(url=self.url)
        return self._client

    def add_documents(self, documents: Sequence[RetrievedDocument]) -> int:
        client = self._get_client()
        points = [
            {
                "id": doc.doc_id,
                "vector": self.embedder.embed(doc.content),
                "payload": {
                    "doc_id": doc.doc_id,
                    "content": doc.content,
                    "metadata": doc.metadata,
                },
            }
            for doc in documents
        ]
        client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievedDocument]:
        client = self._get_client()
        query_vector = self.embedder.embed(query)
        response = client.search(
            collection_name=self.collection_name,
            query_vector=query_vector,
            limit=top_k,
            score_threshold=min_score if min_score > 0 else None,
            query_filter=metadata_filter,
        )
        results: list[RetrievedDocument] = []
        for point in response:
            payload = getattr(point, "payload", None) or (
                point.get("payload", {}) if isinstance(point, dict) else {}
            )
            score = float(
                getattr(point, "score", 0.0)
                if not isinstance(point, dict)
                else point.get("score", 0.0)
            )
            results.append(
                RetrievedDocument(
                    doc_id=str(payload.get("doc_id") or getattr(point, "id", "")),
                    content=str(payload.get("content", "")),
                    metadata=dict(payload.get("metadata") or {}),
                    score=score,
                    dense_score=score,
                )
            )
        return results
