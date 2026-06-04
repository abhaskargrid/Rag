# RAG Capstone: Multimodal Financial RAG

This project implements the capstone RAG pipeline for the IFC 2024 Annual Report financials. The running app now uses Qdrant by default, with the existing Chroma notebook stores available only as an auto-migration source or local fallback.

## What Is Included

- Gemini 2.5 Flash on Vertex AI via the Google GenAI SDK, using Application Default Credentials rather than API keys.
- Streamlit chat UI with multi-turn history, source chunks, page filters, content-type filters, re-ranking controls, and Langfuse trace links when Langfuse credentials are configured.
- Qdrant production retrieval for `pdf_standard_text` and `pdf_tables_and_visuals`; FAISS and Qdrant benchmarking remains in the notebook.
- Cross-encoder re-ranking with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- RAGAS evaluation script for faithfulness, answer relevancy, context precision, and context recall.
- Structured Gemini judge script that uses `response_mime_type="application/json"` and a Pydantic response schema.
- Phase 6 visual-retrieval baseline using Vertex `multimodalembedding@001` page-image embeddings in Qdrant. This is the simplified single-vector option, not full ColPali patch MaxSim.

## Run With Docker

Authenticate to Google Cloud on the host first:

```bash
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"
```

Optional Langfuse tracing:

```bash
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_HOST="https://cloud.langfuse.com"
```

Start the app and Qdrant:

```bash
docker compose up --build
```

Open `http://localhost:8501`. On first startup, the app copies the checked-in Chroma vectors into Qdrant if the Qdrant collections are empty.

## Run Locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
docker compose up -d qdrant
python scripts/migrate_chroma_to_qdrant.py
streamlit run streamlit_rag_app.py
```

If Qdrant is not running, the app shows a warning and falls back to the existing Chroma stores so development remains possible.

## Evaluation

The canonical evaluation CSV lives at:

```text
resources/datasets/rag_evaluation_dataset.csv
```

Run the mandatory RAGAS metrics:

```bash
python scripts/run_ragas_evaluation.py --variant baseline --limit 5 --output eval_results/ragas_baseline.csv
python scripts/run_ragas_evaluation.py --variant reranker --limit 5 --output eval_results/ragas_reranker.csv
python scripts/run_ragas_evaluation.py --variant multimodal --limit 5 --output eval_results/ragas_multimodal.csv
```

Run the supplementary structured Gemini judge:

```bash
python scripts/structured_gemini_judge.py --limit 5
```

## Phase 6 Visual Retrieval

Index each PDF page as an image embedding:

```bash
python scripts/phase6_visual_retrieval.py --project "$GOOGLE_CLOUD_PROJECT" --location "$GOOGLE_CLOUD_LOCATION"
```

Query the visual page index:

```bash
python scripts/phase6_visual_retrieval.py --project "$GOOGLE_CLOUD_PROJECT" --query "chart showing FY24 net income trend"
```

This Phase 6 implementation uses Vertex `multimodalembedding@001` to embed complete page images and text queries into one shared vector space, then stores those vectors in Qdrant. Compared with the Phase 5 table/caption pipeline, it can retrieve visually relevant pages even when text extraction misses chart layout cues. It does not implement ColPali-style patch segmentation or late-interaction MaxSim; those would be the next upgrade if exact ColPali behavior is required.

## Notebook Artifacts

The exploratory notebooks are in `notebooks/`:

- `rag_faiss_qdrant_comparison.ipynb` covers PDF chunking, embeddings, FAISS, Qdrant, and benchmark comparison.
- `Chat_with_pdf_images_tables.ipynb` covers Gemini page extraction, table markdown, visual descriptions, re-ranking, and the original custom judge experiment.
