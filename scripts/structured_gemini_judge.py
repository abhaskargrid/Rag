from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

sys.path.append(str(Path(__file__).resolve().parents[1]))

from rag_pipeline_backend import build_context_for_generation, build_pipeline, generate_final_answer, init_gemini_client


class JudgeScores(BaseModel):
    context_relevance: int = Field(ge=1, le=5)
    faithfulness: int = Field(ge=1, le=5)
    answer_relevance: int = Field(ge=1, le=5)
    reason: str


def judge(
    client: genai.Client,
    model: str,
    question: str,
    retrieved_context: str,
    generated_answer: str,
    ground_truth_context: str,
    ground_truth_answer: str,
) -> JudgeScores:
    prompt = f"""
Score the RAG answer using the rubric below.

Return JSON only with these fields:
- context_relevance: integer 1-5
- faithfulness: integer 1-5
- answer_relevance: integer 1-5
- reason: one concise sentence

Question: {question}
Retrieved context: {retrieved_context}
Generated answer: {generated_answer}
Ground-truth context: {ground_truth_context}
Ground-truth answer: {ground_truth_answer}
""".strip()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=JudgeScores,
        ),
    )
    if getattr(response, "parsed", None):
        return response.parsed
    return JudgeScores.model_validate_json(response.text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Supplementary structured Gemini LLM judge.")
    parser.add_argument("--dataset", type=Path, default=Path("resources/datasets/rag_evaluation_dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("eval_results/structured_judge_scores.jsonl"))
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--model", default="gemini-2.5-flash")
    args = parser.parse_args()

    pipeline = build_pipeline(enable_reranker=True)
    client = init_gemini_client()
    df = pd.read_csv(args.dataset).head(args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as fh:
        for _, row in df.iterrows():
            result = generate_final_answer(
                query=str(row["Question"]),
                retriever=pipeline["retriever"],
                client=pipeline["client"],
                answer_model=pipeline["config"].answer_model,
                final_top_k=5,
                fetch_k_per_store=8,
                include_visuals=True,
            )
            retrieved_context = build_context_for_generation(result.get("retrieved_docs", []))
            scores = judge(
                client=client,
                model=args.model,
                question=str(row["Question"]),
                retrieved_context=retrieved_context,
                generated_answer=result.get("answer", ""),
                ground_truth_context=str(row["Ground_Truth_Context"]),
                ground_truth_answer=str(row["Ground_Truth_Answer"]),
            )
            record = {"question": row["Question"], **scores.model_dump()}
            fh.write(json.dumps(record) + "\n")
            print(record)

    print(f"Saved structured judge scores to {args.output}")


if __name__ == "__main__":
    main()
