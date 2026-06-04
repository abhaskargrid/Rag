from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import Dataset
from langchain_google_vertexai import ChatVertexAI, VertexAIEmbeddings
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

sys.path.append(str(Path(__file__).resolve().parents[1]))

from rag_pipeline_backend import build_pipeline, build_context_for_generation, generate_final_answer


DEFAULT_DATASET = Path("resources/datasets/rag_evaluation_dataset.csv")


def make_metadata_filter(row: Dict[str, Any]) -> Dict[str, Any] | None:
    data_type = str(row.get("Context_Content_Type", "")).strip().lower()
    page_number = row.get("Page_Number")

    filter_dict: Dict[str, Any] = {}
    if data_type and data_type != "nan":
        filter_dict["data_types"] = [data_type]
    try:
        page = int(page_number)
    except (TypeError, ValueError):
        page = None
    if page is not None:
        filter_dict["page_min"] = max(page - 1, 0)
        filter_dict["page_max"] = page + 1

    return filter_dict or None


def collect_examples(dataset_path: Path, limit: int | None, variant: str) -> List[Dict[str, Any]]:
    use_reranker = variant in {"reranker", "multimodal"}
    include_visuals = variant == "multimodal"
    pipeline = build_pipeline(enable_reranker=use_reranker)
    df = pd.read_csv(dataset_path)
    if limit:
        df = df.head(limit)

    examples: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        question = str(row["Question"])
        result = generate_final_answer(
            query=question,
            retriever=pipeline["retriever"],
            client=pipeline["client"],
            answer_model=pipeline["config"].answer_model,
            final_top_k=5,
            fetch_k_per_store=8,
            metadata_filter=make_metadata_filter(row.to_dict()),
            include_visuals=include_visuals,
        )
        contexts = [build_context_for_generation([doc]) for doc in result.get("retrieved_docs", [])]
        examples.append(
            {
                "user_input": question,
                "retrieved_contexts": contexts,
                "response": result.get("answer", ""),
                "reference": str(row["Ground_Truth_Answer"]),
            }
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAGAS over the provided RAG evaluation dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--variant", choices=["baseline", "reranker", "multimodal"], default="multimodal")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("eval_results/ragas_scores.csv"))
    parser.add_argument("--judge-model", default="gemini-2.5-flash")
    parser.add_argument("--embedding-model", default="text-embedding-005")
    args = parser.parse_args()

    project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT_ID")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION") or os.environ.get("GCP_LOCATION", "us-central1")

    examples = collect_examples(args.dataset, args.limit, args.variant)
    eval_dataset = Dataset.from_list(examples)
    judge_llm = ChatVertexAI(model=args.judge_model, project=project, location=location, temperature=0)
    judge_embeddings = VertexAIEmbeddings(model=args.embedding_model, project=project, location=location)

    result = evaluate(
        eval_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
        raise_exceptions=False,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result_df = result.to_pandas()
    result_df.insert(0, "variant", args.variant)
    result_df.to_csv(args.output, index=False)
    print(result_df)
    print(f"Saved RAGAS scores to {args.output}")


if __name__ == "__main__":
    main()
