from __future__ import annotations

import argparse
import uuid
from pathlib import Path
from typing import List

import fitz
import vertexai
from qdrant_client import QdrantClient, models
from vertexai.vision_models import Image, MultiModalEmbeddingModel


def render_pdf_pages(pdf_path: Path, output_dir: Path, dpi: int = 150) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    rendered: List[Path] = []
    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)
    for page_index in range(len(doc)):
        output_path = output_dir / f"page_{page_index + 1:03d}.png"
        if not output_path.exists():
            pixmap = doc[page_index].get_pixmap(matrix=matrix, alpha=False)
            pixmap.save(output_path)
        rendered.append(output_path)
    return rendered


def ensure_collection(client: QdrantClient, collection_name: str, dimension: int) -> None:
    if client.collection_exists(collection_name):
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
    )


def index_pages(
    pdf_path: Path,
    qdrant_url: str,
    collection_name: str,
    project: str | None,
    location: str,
    limit: int | None,
) -> None:
    vertexai.init(project=project, location=location)
    model = MultiModalEmbeddingModel.from_pretrained("multimodalembedding@001")
    client = QdrantClient(url=qdrant_url)
    page_images = render_pdf_pages(pdf_path, Path("data/page_images"))
    if limit:
        page_images = page_images[:limit]

    first_embedding = model.get_embeddings(image=Image.load_from_file(str(page_images[0]))).image_embedding
    ensure_collection(client, collection_name, len(first_embedding))

    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection_name}:{page_images[0].name}")),
            vector=first_embedding,
            payload={"page": 1, "source_file": str(pdf_path), "image_path": str(page_images[0]), "data_type": "page_image"},
        )
    ]
    for page_number, image_path in enumerate(page_images[1:], start=2):
        embedding = model.get_embeddings(image=Image.load_from_file(str(image_path))).image_embedding
        points.append(
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{collection_name}:{image_path.name}")),
                vector=embedding,
                payload={
                    "page": page_number,
                    "source_file": str(pdf_path),
                    "image_path": str(image_path),
                    "data_type": "page_image",
                },
            )
        )
    client.upsert(collection_name=collection_name, points=points)
    print(f"Indexed {len(points)} page-image embeddings into {collection_name}.")


def query_pages(
    query: str,
    qdrant_url: str,
    collection_name: str,
    project: str | None,
    location: str,
    top_k: int,
) -> None:
    vertexai.init(project=project, location=location)
    model = MultiModalEmbeddingModel.from_pretrained("multimodalembedding@001")
    client = QdrantClient(url=qdrant_url)
    embedding = model.get_embeddings(contextual_text=query).text_embedding
    results = client.query_points(
        collection_name=collection_name,
        query=embedding,
        limit=top_k,
        with_payload=True,
    )
    for rank, point in enumerate(results.points, start=1):
        payload = point.payload or {}
        print(
            f"{rank}. page={payload.get('page')} score={point.score:.4f} "
            f"image={payload.get('image_path')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 6 visual retrieval baseline using Vertex multimodalembedding@001. "
            "This is a single-vector page-image pipeline, not ColPali MaxSim late interaction."
        )
    )
    parser.add_argument("--pdf", type=Path, default=Path("data/pdf/ifc-annual-report-2024-financials.pdf"))
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="pdf_page_image_embeddings")
    parser.add_argument("--project", default=None)
    parser.add_argument("--location", default="us-central1")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--query", default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.query:
        query_pages(args.query, args.qdrant_url, args.collection, args.project, args.location, args.top_k)
    else:
        index_pages(args.pdf, args.qdrant_url, args.collection, args.project, args.location, args.limit)


if __name__ == "__main__":
    main()
