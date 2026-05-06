from __future__ import annotations

import streamlit as st

from rag_pipeline_backend import RAGConfig, build_pipeline, generate_final_answer


st.set_page_config(page_title="Multimodal RAG Chat", page_icon="📄", layout="wide")
st.title("Multimodal RAG Chat")
st.caption("Ask multiple questions in one chat session using your text + image/table RAG stores.")

with st.sidebar:
    st.header("Settings")
    use_reranker = st.toggle("Enable re-ranking", value=True)
    final_top_k = st.slider("Final top-k", min_value=1, max_value=10, value=5, step=1)
    fetch_k_per_store = st.slider("Fetch-k per store", min_value=1, max_value=20, value=5, step=1)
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

st.success(
    f"Pipeline ready | Text chunks: {pipeline['vs_text'].collection.count()} | "
    f"Visual/Table chunks: {pipeline['vs_visuals'].collection.count()}"
)

if "messages" not in st.session_state:
    st.session_state.messages = []


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            if show_chunks and msg.get("retrieved_docs"):
                with st.expander("Retrieved chunks", expanded=False):
                    for idx, doc in enumerate(msg["retrieved_docs"], start=1):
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

            if show_context and msg.get("context"):
                with st.expander("Context sent to LLM", expanded=False):
                    st.code(msg["context"], language="markdown")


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
                )
                answer_text = result.get("answer", "No answer generated.")
            except Exception as exc:
                answer_text = f"RAG pipeline failed: {exc}"
                result = {"retrieved_docs": [], "context": ""}

        st.markdown(answer_text)

        if show_chunks and result.get("retrieved_docs"):
            with st.expander("Retrieved chunks", expanded=False):
                for idx, doc in enumerate(result["retrieved_docs"], start=1):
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

        if show_context and result.get("context"):
            with st.expander("Context sent to LLM", expanded=False):
                st.code(result["context"], language="markdown")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "retrieved_docs": result.get("retrieved_docs", []),
            "context": result.get("context", ""),
        }
    )

st.caption("This app reads your existing vector stores and does not modify the notebook.")
