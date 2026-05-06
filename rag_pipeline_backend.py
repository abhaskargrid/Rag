from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import chromadb
import numpy as np
from chromadb.config import Settings
from google import genai
from sentence_transformers import CrossEncoder, SentenceTransformer


class EmbeddingManager:
    """Handles query/document embeddings using SentenceTransformer."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.array([])
        return self.model.encode(texts, show_progress_bar=False)


class VectorStore:
    """Thin wrapper around a persistent Chroma collection."""

    def __init__(self, collection_name: str, persist_directory: str):
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False, allow_reset=True),
            tenant="default_tenant",
            database="default_database",
        )
        self.collection = self.client.get_or_create_collection(name=collection_name)


class CrossEncoderReRanker:
    """Re-ranks candidate chunks with a cross-encoder model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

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
        vs_text: VectorStore,
        vs_visuals: VectorStore,
        embedding_manager: EmbeddingManager,
        reranker: Optional[CrossEncoderReRanker] = None,
    ):
        self.vs_text = vs_text
        self.vs_visuals = vs_visuals
        self.embedding_manager = embedding_manager
        self.reranker = reranker

    @staticmethod
    def _parse_chroma_results(results: Dict[str, Any]) -> List[Dict[str, Any]]:
        parsed_docs: List[Dict[str, Any]] = []
        if results.get("documents") and results["documents"][0]:
            for doc_id, document, metadata, distance in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                parsed_docs.append(
                    {
                        "id": doc_id,
                        "content": document,
                        "metadata": metadata or {},
                        "vector_similarity": 1 - distance,
                    }
                )
        return parsed_docs

    def retrieve(self, query: str, final_top_k: int = 5, fetch_k_per_store: int = 5) -> List[Dict[str, Any]]:
        query_embedding = self.embedding_manager.generate_embeddings([query])[0].tolist()
        search_params = {"query_embeddings": [query_embedding], "n_results": fetch_k_per_store}

        text_docs = self._parse_chroma_results(self.vs_text.collection.query(**search_params))
        visual_docs = self._parse_chroma_results(self.vs_visuals.collection.query(**search_params))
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


def generate_final_answer(
    query: str,
    retriever: IntegratedRAGRetriever,
    client: genai.Client,
    answer_model: str = "gemini-2.5-flash",
    final_top_k: int = 5,
    fetch_k_per_store: int = 5,
) -> Dict[str, Any]:
    retrieved_docs = retriever.retrieve(
        query=query,
        final_top_k=final_top_k,
        fetch_k_per_store=fetch_k_per_store,
    )
    if not retrieved_docs:
        return {
            "answer": "I could not find any relevant information in the documents to answer your question.",
            "retrieved_docs": [],
            "context": "",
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

    response = client.models.generate_content(model=answer_model, contents=prompt)

    return {
        "answer": response.text,
        "retrieved_docs": retrieved_docs,
        "context": final_context,
    }


def build_pipeline(config: Optional[RAGConfig] = None, enable_reranker: bool = True) -> Dict[str, Any]:
    cfg = config or RAGConfig()

    embedding_manager = EmbeddingManager(model_name=cfg.embedding_model)
    vs_text = VectorStore(collection_name=cfg.text_collection, persist_directory=cfg.text_store_path)
    vs_visuals = VectorStore(collection_name=cfg.visuals_collection, persist_directory=cfg.visuals_store_path)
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
    }
