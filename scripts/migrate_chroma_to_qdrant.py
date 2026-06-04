from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from rag_pipeline_backend import RAGConfig, sync_chroma_to_qdrant


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy persisted Chroma vectors into Qdrant collections.")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--embedding-dimension", type=int, default=384)
    args = parser.parse_args()

    config = RAGConfig(qdrant_url=args.qdrant_url, auto_migrate_qdrant=False)
    migrated = sync_chroma_to_qdrant(config, embedding_dimension=args.embedding_dimension)

    if not migrated:
        print("Qdrant collections already contain vectors; nothing migrated.")
        return

    for collection_name, count in migrated.items():
        print(f"Migrated {count} points into {collection_name}.")


if __name__ == "__main__":
    main()
