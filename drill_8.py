"""Module 8 — Core Skills Drill: RAG Basics.

Three operational primitives for RAG: embed a sentence, verify a Weaviate
connection, ingest a small set of objects with externally-supplied vectors.

Submit by branching `drill-8-rag-basics`, opening a PR, pasting the PR URL
into TalentLMS → Module 8 → Core Skills Drill.
"""

import numpy as np
import weaviate
from sentence_transformers import SentenceTransformer


# Load model once for speed
_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(text: str) -> np.ndarray:
    """Return a 384-dim float32 numpy vector for the input string."""
    vector = _model.encode(text, convert_to_numpy=True)
    return vector.astype(np.float32)


def weaviate_ready(url: str) -> bool:
    """Return True if Weaviate at `url` is reachable and ready, else False."""
    try:
        client = weaviate.Client(url)
        return bool(client.is_ready())
    except Exception:
        return False


def ingest_corpus(client: weaviate.Client, class_name: str, items: list[dict]) -> int:
    """Ingest items into the named class. Return the count of ingested objects."""

    schema = client.schema.get()
    existing_classes = [c["class"] for c in schema.get("classes", [])]

    if class_name not in existing_classes:
        class_schema = {
            "class": class_name,
            "vectorizer": "none",
            "properties": [
                {
                    "name": "title",
                    "dataType": ["text"],
                },
                {
                    "name": "text",
                    "dataType": ["text"],
                },
            ],
        }
        client.schema.create_class(class_schema)

    with client.batch as batch:
        for item in items:
            batch.add_data_object(
                data_object={
                    "title": item["title"],
                    "text": item["text"],
                },
                class_name=class_name,
                vector=item["vector"],
            )

    result = client.query.aggregate(class_name).with_meta_count().do()
    count = result["data"]["Aggregate"][class_name][0]["meta"]["count"]

    return int(count)