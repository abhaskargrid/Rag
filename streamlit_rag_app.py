from __future__ import annotations

import streamlit as st

from rag_pipeline_backend import RAGConfig, build_pipeline, generate_final_answer


st.set_page_config(page_title="Multimodal RAG Chat", page_icon="📄", layout="wide")
st.title("Multimodal RAG Chat")
st.caption("Ask multiple questions in one chat session using Qdrant-backed text + image/table RAG stores.")

with st.sidebar:
    st.header("Settings")
    use_reranker = st.toggle("Enable re-ranking", value=True)
    include_visuals = st.toggle("Search visual/table store", value=True)
    final_top_k = st.slider("Final top-k", min_value=1, max_value=10, value=5, step=1)
    fetch_k_per_store = st.slider("Fetch-k per store", min_value=1, max_value=20, value=5, step=1)
    st.subheader("Metadata filters")
    content_type = st.selectbox("Content type", ["All", "Text", "Table", "Visual", "Chart", "Image"])
    page_min, page_max = st.slider("Page range", min_value=0, max_value=150, value=(0, 150), step=1)
    show_context = st.toggle("Show context per answer", value=False)
    show_chunks = st.toggle("Show retrieved chunks per answer", value=True)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


@st.cache_resource(show_spinner=True)
def load_pipeline(enable_reranker: bool):
    cfg = RAGConfig()
    return build_pipeline(config=cfg, enable_reranker=enable_reranker)


try:
    with st.spinner("Loading embedding model and vector stores..."):
        pipeline = load_pipeline(use_reranker)
except Exception as exc:
    st.error(f"Failed to initialize pipeline: {exc}")
    st.stop()

if content_type == "All" and page_min == 0 and page_max == 150:
    metadata_filter = None
else:
    metadata_filter = {
        "page_min": page_min if page_min > 0 else None,
        "page_max": page_max if page_max < 150 else None,
        "data_types": None if content_type == "All" else [content_type.lower()],
    }

st.success(
    f"Pipeline ready | Backend: {pipeline['active_backend']} | "
    f"Text chunks: {pipeline['vs_text'].count()} | Visual/Table chunks: {pipeline['vs_visuals'].count()}"
)
if pipeline.get("qdrant_error"):
    st.warning(f"Qdrant unavailable; using Chroma fallback. Error: {pipeline['qdrant_error']}")

if "messages" not in st.session_state:
    st.session_state.messages = []


def render_retrieved_chunks(retrieved_docs):
    with st.expander("Retrieved chunks", expanded=False):
        for idx, doc in enumerate(retrieved_docs, start=1):
            meta = doc.get("metadata", {})
            st.markdown(
                f"**Rank {idx}** | Similarity: `{doc.get('vector_similarity', 0):.4f}` | "
                f"Type: `{meta.get('data_type', 'text')}` | Page: `{meta.get('page', 'N/A')}`"
            )
            st.caption(f"Source: {meta.get('source_file', 'Unknown')}")
            if doc.get("cross_encoder_score") is not None:
                st.caption(f"Cross-encoder score: {doc['cross_encoder_score']:.4f}")
            st.write(doc.get("content", ""))
            if meta.get("data_type") == "table" and meta.get("raw_markdown"):
                st.code(meta["raw_markdown"], language="markdown")
            st.markdown("---")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            if show_chunks and msg.get("retrieved_docs"):
                render_retrieved_chunks(msg["retrieved_docs"])

            if show_context and msg.get("context"):
                with st.expander("Context sent to LLM", expanded=False):
                    st.code(msg["context"], language="markdown")
            if msg.get("trace_url"):
                st.caption(f"Langfuse trace: {msg['trace_url']}")


user_prompt = st.chat_input("Ask about the document...")

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving and generating answer..."):
            try:
                result = generate_final_answer(
                    query=user_prompt.strip(),
                    retriever=pipeline["retriever"],
                    client=pipeline["client"],
                    answer_model=pipeline["config"].answer_model,
                    final_top_k=final_top_k,
                    fetch_k_per_store=fetch_k_per_store,
                    metadata_filter=metadata_filter,
                    include_visuals=include_visuals,
                )
                answer_text = result.get("answer", "No answer generated.")
            except Exception as exc:
                answer_text = f"RAG pipeline failed: {exc}"
                result = {"retrieved_docs": [], "context": "", "trace_url": None}

        st.markdown(answer_text)

        if show_chunks and result.get("retrieved_docs"):
            render_retrieved_chunks(result["retrieved_docs"])

        if show_context and result.get("context"):
            with st.expander("Context sent to LLM", expanded=False):
                st.code(result["context"], language="markdown")
        if result.get("trace_url"):
            st.caption(f"Langfuse trace: {result['trace_url']}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "retrieved_docs": result.get("retrieved_docs", []),
            "context": result.get("context", ""),
            "trace_url": result.get("trace_url"),
        }
    )

st.caption("Qdrant is the default backend. The app can auto-migrate the checked-in Chroma vectors when Qdrant is empty.")
