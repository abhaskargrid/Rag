from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Protocol

import chromadb
import numpy as np
from chromadb.config import Settings
from google import genai
from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

try:
    from langfuse import get_client as get_langfuse_client
    from langfuse import observe
except Exception:  # pragma: no cover - app should still run without tracing configured
    get_langfuse_client = None

    def observe(*args, **kwargs):  # type: ignore[no-redef]
        def decorator(func):
            return func

        return decorator


class SearchableVectorStore(Protocol):
    collection_name: str

    def count(self) -> int:
        ...

    def search(
        self,
        query_embedding: List[float],
        n_results: int,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        ...


def normalize_metadata(metadata: Optional[Dict[str, Any]], default_data_type: str = "text") -> Dict[str, Any]:
    cleaned = dict(metadata or {})
    cleaned["data_type"] = str(cleaned.get("data_type") or default_data_type)
    if "source_file" not in cleaned and "source" in cleaned:
        cleaned["source_file"] = cleaned["source"]
    return cleaned


def metadata_matches(metadata: Dict[str, Any], metadata_filter: Optional[Dict[str, Any]]) -> bool:
    if not metadata_filter:
        return True

    page = metadata.get("page")
    try:
        page_number = int(page) if page is not None else None
    except (TypeError, ValueError):
        page_number = None

    page_min = metadata_filter.get("page_min")
    page_max = metadata_filter.get("page_max")
    if page_min is not None and (page_number is None or page_number < int(page_min)):
        return False
    if page_max is not None and (page_number is None or page_number > int(page_max)):
        return False

    data_types = metadata_filter.get("data_types")
    if data_types:
        normalized = {str(item).lower() for item in data_types}
        if str(metadata.get("data_type", "text")).lower() not in normalized:
            return False

    return True


def qdrant_filter(metadata_filter: Optional[Dict[str, Any]]) -> Optional[models.Filter]:
    if not metadata_filter:
        return None

    must: List[models.Condition] = []
    page_min = metadata_filter.get("page_min")
    page_max = metadata_filter.get("page_max")
    if page_min is not None or page_max is not None:
        must.append(
            models.FieldCondition(
                key="page",
                range=models.Range(
                    gte=float(page_min) if page_min is not None else None,
                    lte=float(page_max) if page_max is not None else None,
                ),
            )
        )

    data_types = metadata_filter.get("data_types")
    if data_types:
        must.append(
            models.FieldCondition(
                key="data_type",
                match=models.MatchAny(any=[str(item) for item in data_types]),
            )
        )

    return models.Filter(must=must) if must else None


class EmbeddingManager:
    """Handles query/document embeddings using SentenceTransformer."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        dimension = self.model.get_sentence_embedding_dimension()
        if dimension:
            return int(dimension)
        return int(len(self.generate_embeddings(["dimension probe"])[0]))

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([])
        return self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)


class ChromaVectorStore:
    """Compatibility wrapper for the persisted Chroma stores produced by the notebooks."""

    def __init__(self, collection_name: str, persist_directory: str, default_data_type: str = "text"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.default_data_type = default_data_type
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
            tenant="default_tenant",
            database="default_database",
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def count(self) -> int:
        return int(self.collection.count())

    def all_points(self, batch_size: int = 256) -> Iterable[Dict[str, Any]]:
        total = self.count()
        for offset in range(0, total, batch_size):
            batch = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas", "embeddings"],
            )
            for doc_id, content, metadata, embedding in zip(
                batch.get("ids", []),
                batch.get("documents", []),
                batch.get("metadatas", []),
                batch.get("embeddings", []),
            ):
                yield {
                    "id": str(doc_id),
                    "content": content or "",
                    "metadata": normalize_metadata(metadata, self.default_data_type),
                    "embedding": list(embedding),
                }

    @staticmethod
    def _parse_chroma_results(
        results: Dict[str, Any],
        metadata_filter: Optional[Dict[str, Any]] = None,
        default_data_type: str = "text",
    ) -> List[Dict[str, Any]]:
        parsed_docs: List[Dict[str, Any]] = []
        if results.get("documents") and results["documents"][0]:
            for doc_id, document, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                normalized_metadata = normalize_metadata(metadata, default_data_type)
                if not metadata_matches(normalized_metadata, metadata_filter):
                    continue
                parsed_docs.append(
                    {
                        "id": doc_id,
                        "content": document,
                        "metadata": normalized_metadata,
                        "vector_similarity": 1 - distance,
                    }
                )
        return parsed_docs

    def search(
        self,
        query_embedding: List[float],
        n_results: int,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        fetch_k = min(max(n_results * 4, n_results), max(self.count(), 1))
        results = self.collection.query(query_embeddings=[query_embedding], n_results=fetch_k)
        return self._parse_chroma_results(results, metadata_filter, self.default_data_type)[:n_results]


class QdrantVectorStore:
    """Production vector store used by the Streamlit app and Docker stack."""

    def __init__(
        self,
        collection_name: str,
        url: str,
        vector_size: int,
        default_data_type: str = "text",
    ):
        self.collection_name = collection_name
        self.default_data_type = default_data_type
        self.client = QdrantClient(url=url)
        self.vector_size = vector_size

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(size=self.vector_size, distance=models.Distance.COSINE),
            )

    def count(self) -> int:
        self.ensure_collection()
        result = self.client.count(collection_name=self.collection_name, exact=True)
        return int(result.count)

    def search(
        self,
        query_embedding: List[float],
        n_results: int,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        self.ensure_collection()
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding,
            query_filter=qdrant_filter(metadata_filter),
            limit=n_results,
            with_payload=True,
        )
        parsed_docs: List[Dict[str, Any]] = []
        for point in results.points:
            payload = point.payload or {}
            metadata = normalize_metadata(payload.get("metadata"), self.default_data_type)
            metadata.update(
                {
                    key: value
                    for key, value in payload.items()
                    if key not in {"content", "metadata"} and key not in metadata
                }
            )
            parsed_docs.append(
                {
                    "id": str(payload.get("original_id") or point.id),
                    "content": str(payload.get("content") or ""),
                    "metadata": metadata,
                    "vector_similarity": float(point.score),
                }
            )
        return parsed_docs

    def upsert_from_chroma(self, source: ChromaVectorStore, batch_size: int = 128) -> int:
        self.ensure_collection()
        points: List[models.PointStruct] = []
        total = 0
        for item in source.all_points(batch_size=batch_size):
            metadata = normalize_metadata(item["metadata"], source.default_data_type)
            payload = {
                "content": item["content"],
                "metadata": metadata,
                "original_id": item["id"],
                **metadata,
            }
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.collection_name}:{item['id']}")),
                    vector=item["embedding"],
                    payload=payload,
                )
            )
            if len(points) >= batch_size:
                self.client.upsert(collection_name=self.collection_name, points=points)
                total += len(points)
                points = []

        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)
            total += len(points)
        return total


class CrossEncoderReRanker:
    """Re-ranks candidate chunks with a cross-encoder model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    @observe(name="cross_encoder_rerank")
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        if not documents:
            return []
        pairs = [[query, doc["content"]] for doc in documents]
        scores = self.model.predict(pairs)
        for i, doc in enumerate(documents):
            doc["cross_encoder_score"] = float(scores[i])
        return sorted(documents, key=lambda x: x["cross_encoder_score"], reverse=True)[:top_k]


class IntegratedRAGRetriever:
    """Searches text DB + visuals DB, then fuses and re-ranks results."""

    def __init__(
        self,
        vs_text: SearchableVectorStore,
        vs_visuals: SearchableVectorStore,
        embedding_manager: EmbeddingManager,
        reranker: Optional[CrossEncoderReRanker] = None,
    ):
        self.vs_text = vs_text
        self.vs_visuals = vs_visuals
        self.embedding_manager = embedding_manager
        self.reranker = reranker

    @observe(name="retrieve")
    def retrieve(
        self,
        query: str,
        final_top_k: int = 5,
        fetch_k_per_store: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
        include_visuals: bool = True,
    ) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.generate_embeddings([query])[0].tolist()

        text_docs = self.vs_text.search(query_embedding, fetch_k_per_store, metadata_filter)
        visual_docs = (
            self.vs_visuals.search(query_embedding, fetch_k_per_store, metadata_filter)
            if include_visuals
            else []
        )
        combined_docs = text_docs + visual_docs

        if not combined_docs:
            return []

        if self.reranker:
            return self.reranker.rerank(query, combined_docs, top_k=final_top_k)

        return sorted(combined_docs, key=lambda x: x["vector_similarity"], reverse=True)[:final_top_k]


@dataclass
class RAGConfig:
    text_store_path: str = "data/vector_store_text"
    visuals_store_path: str = "data/vector_store_visuals"
    text_collection: str = "pdf_standard_text"
    visuals_collection: str = "pdf_tables_and_visuals"
    qdrant_url: str = os.environ.get("QDRANT_URL", "http://localhost:6333")
    store_backend: str = os.environ.get("RAG_VECTOR_BACKEND", "qdrant")
    auto_migrate_qdrant: bool = os.environ.get("RAG_AUTO_MIGRATE_QDRANT", "true").lower() == "true"
    embedding_model: str = "all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    answer_model: str = "gemini-2.5-flash"


def init_gemini_client() -> genai.Client:
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT_ID")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION") or os.environ.get("GCP_LOCATION", "us-central1")
    return genai.Client(vertexai=True, project=project_id, location=location)


def build_context_for_generation(retrieved_docs: List[Dict[str, Any]]) -> str:
    context_blocks: List[str] = []
    for i, doc in enumerate(retrieved_docs):
        meta = doc.get("metadata", {})
        source = meta.get("source_file", "Unknown Document")
        page = meta.get("page", "Unknown Page")
        data_type = meta.get("data_type", "text")
        header = f"--- Source {i + 1}: {source} (Page {page}) [{str(data_type).upper()}] ---\n"

        if data_type == "table" and "raw_markdown" in meta:
            content = meta["raw_markdown"]
        else:
            content = doc.get("content", "")

        context_blocks.append(header + content)

    return "\n\n".join(context_blocks)


def stream_gemini_text(client: genai.Client, model: str, prompt: str) -> str:
    chunks: List[str] = []
    for chunk in client.models.generate_content_stream(model=model, contents=prompt):
        text = getattr(chunk, "text", None)
        if text:
            chunks.append(text)
    return "".join(chunks)


def current_langfuse_trace_url() -> Optional[str]:
    if get_langfuse_client is None:
        return None
    if not os.environ.get("LANGFUSE_PUBLIC_KEY"):
        return None
    try:
        langfuse = get_langfuse_client()
        trace_id = langfuse.get_current_trace_id()
        return langfuse.get_trace_url(trace_id=trace_id) if trace_id else None
    except Exception:
        return None


@observe(name="generate_final_answer")
def generate_final_answer(
    query: str,
    retriever: IntegratedRAGRetriever,
    client: genai.Client,
    answer_model: str = "gemini-2.5-flash",
    final_top_k: int = 5,
    fetch_k_per_store: int = 5,
    metadata_filter: Optional[Dict[str, Any]] = None,
    include_visuals: bool = True,
) -> Dict[str, Any]:
    retrieved_docs = retriever.retrieve(
        query=query,
        final_top_k=final_top_k,
        fetch_k_per_store=fetch_k_per_store,
        metadata_filter=metadata_filter,
        include_visuals=include_visuals,
    )
    if not retrieved_docs:
        return {
            "answer": "I could not find any relevant information in the documents to answer your question.",
            "retrieved_docs": [],
            "context": "",
            "trace_url": current_langfuse_trace_url(),
        }

    final_context = build_context_for_generation(retrieved_docs)

    prompt = f"""
You are an expert financial analyst. Your task is to answer the user's question using ONLY the provided Context.

The Context contains data retrieved from financial documents, which may include standard text, visual descriptions, and structured Markdown tables.

INSTRUCTIONS:
1. Base your answer strictly on the Context provided below. Do not use outside knowledge.
2. If the answer requires data from a Markdown table, carefully align the rows and columns before extracting the number.
3. If the user asks for a calculation, perform the math step-by-step using the extracted table data.
4. If a value in a table is wrapped in parentheses like "(464)", treat it as a negative number/loss according to standard accounting principles.
5. If the answer cannot be found in the Context, reply exactly with: "I cannot answer this based on the provided documents."

=========================
CONTEXT:
{final_context}
=========================

USER QUESTION:
{query}

Answer clearly, professionally, and concisely:
""".strip()

    answer = stream_gemini_text(client=client, model=answer_model, prompt=prompt)

    return {
        "answer": answer,
        "retrieved_docs": retrieved_docs,
        "context": final_context,
        "trace_url": current_langfuse_trace_url(),
    }


def sync_chroma_to_qdrant(config: RAGConfig, embedding_dimension: int) -> Dict[str, int]:
    chroma_text = ChromaVectorStore(config.text_collection, config.text_store_path, default_data_type="text")
    chroma_visuals = ChromaVectorStore(config.visuals_collection, config.visuals_store_path, default_data_type="visual")
    qdrant_text = QdrantVectorStore(config.text_collection, config.qdrant_url, embedding_dimension, "text")
    qdrant_visuals = QdrantVectorStore(config.visuals_collection, config.qdrant_url, embedding_dimension, "visual")

    migrated: Dict[str, int] = {}
    if qdrant_text.count() == 0:
        migrated[config.text_collection] = qdrant_text.upsert_from_chroma(chroma_text)
    if qdrant_visuals.count() == 0:
        migrated[config.visuals_collection] = qdrant_visuals.upsert_from_chroma(chroma_visuals)
    return migrated


def build_pipeline(config: Optional[RAGConfig] = None, enable_reranker: bool = True) -> Dict[str, Any]:
    cfg = config or RAGConfig()

    embedding_manager = EmbeddingManager(model_name=cfg.embedding_model)
    active_backend = cfg.store_backend.lower()

    if active_backend == "qdrant":
        try:
            if cfg.auto_migrate_qdrant:
                sync_chroma_to_qdrant(cfg, embedding_manager.dimension)
            vs_text: SearchableVectorStore = QdrantVectorStore(
                collection_name=cfg.text_collection,
                url=cfg.qdrant_url,
                vector_size=embedding_manager.dimension,
                default_data_type="text",
            )
            vs_visuals: SearchableVectorStore = QdrantVectorStore(
                collection_name=cfg.visuals_collection,
                url=cfg.qdrant_url,
                vector_size=embedding_manager.dimension,
                default_data_type="visual",
            )
            vs_text.count()
            vs_visuals.count()
        except Exception as exc:
            active_backend = "chroma"
            vs_text = ChromaVectorStore(
                collection_name=cfg.text_collection,
                persist_directory=cfg.text_store_path,
                default_data_type="text",
            )
            vs_visuals = ChromaVectorStore(
                collection_name=cfg.visuals_collection,
                persist_directory=cfg.visuals_store_path,
                default_data_type="visual",
            )
            qdrant_error = str(exc)
        else:
            qdrant_error = None
    else:
        vs_text = ChromaVectorStore(
            collection_name=cfg.text_collection,
            persist_directory=cfg.text_store_path,
            default_data_type="text",
        )
        vs_visuals = ChromaVectorStore(
            collection_name=cfg.visuals_collection,
            persist_directory=cfg.visuals_store_path,
            default_data_type="visual",
        )
        qdrant_error = None

    reranker = CrossEncoderReRanker(model_name=cfg.reranker_model) if enable_reranker else None
    retriever = IntegratedRAGRetriever(
        vs_text=vs_text,
        vs_visuals=vs_visuals,
        embedding_manager=embedding_manager,
        reranker=reranker,
    )
    client = init_gemini_client()

    return {
        "config": cfg,
        "embedding_manager": embedding_manager,
        "vs_text": vs_text,
        "vs_visuals": vs_visuals,
        "reranker": reranker,
        "retriever": retriever,
        "client": client,
        "active_backend": active_backend,
        "qdrant_error": qdrant_error,
    }
