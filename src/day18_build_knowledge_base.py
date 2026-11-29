import json
import os

import faiss
import numpy as np

from sentence_transformers import (
    SentenceTransformer
)

from src.knowledge_documents import (
    collect_documents,
    create_chunks
)


# ============================================================
# 1. SETTINGS
# ============================================================

MODEL_NAME = (
    "sentence-transformers/"
    "all-MiniLM-L6-v2"
)

OUTPUT_DIRECTORY = (
    "models/knowledge_base"
)

INDEX_PATH = os.path.join(
    OUTPUT_DIRECTORY,
    "retailmind.faiss"
)

DOCUMENTS_PATH = os.path.join(
    OUTPUT_DIRECTORY,
    "documents.json"
)

CONFIG_PATH = os.path.join(
    OUTPUT_DIRECTORY,
    "config.json"
)

CHUNK_SIZE = 700

CHUNK_OVERLAP = 120

BATCH_SIZE = 32


# ============================================================
# 2. OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIRECTORY,
    exist_ok=True
)


# ============================================================
# 3. COLLECT AND CHUNK DATA
# ============================================================

source_documents = (
    collect_documents()
)

chunks = create_chunks(
    documents=source_documents,

    chunk_size=CHUNK_SIZE,

    chunk_overlap=CHUNK_OVERLAP
)


if not chunks:
    raise ValueError(
        "No knowledge-base chunks were "
        "created."
    )


texts = [
    chunk.page_content
    for chunk in chunks
]


print("=" * 70)
print("BUILDING RETAILMIND KNOWLEDGE BASE")
print("=" * 70)

print(
    "Source documents:",
    len(source_documents)
)

print(
    "Chunks:",
    len(chunks)
)

print(
    "Embedding model:",
    MODEL_NAME
)


# ============================================================
# 4. LOAD EMBEDDING MODEL
# ============================================================

embedding_model = (
    SentenceTransformer(
        MODEL_NAME
    )
)


# ============================================================
# 5. GENERATE NORMALIZED EMBEDDINGS
# ============================================================

embeddings = embedding_model.encode(
    texts,

    batch_size=BATCH_SIZE,

    show_progress_bar=True,

    normalize_embeddings=True,

    convert_to_numpy=True
)


embeddings = np.asarray(
    embeddings,
    dtype="float32"
)


print(
    "Embedding shape:",
    embeddings.shape
)


# ============================================================
# 6. CREATE FAISS INDEX
# ============================================================

embedding_dimension = (
    embeddings.shape[1]
)


# Inner product of normalized vectors is
# equivalent to cosine similarity.
index = faiss.IndexFlatIP(
    embedding_dimension
)


index.add(
    embeddings
)


if index.ntotal != len(chunks):
    raise RuntimeError(
        "FAISS vector count does not "
        "match document count."
    )


# ============================================================
# 7. SAVE FAISS INDEX
# ============================================================

faiss.write_index(
    index,
    INDEX_PATH
)


# ============================================================
# 8. SAVE ORDERED DOCUMENT METADATA
# ============================================================

document_records = []


for chunk in chunks:

    document_records.append({
        "chunk_id": chunk.metadata[
            "chunk_id"
        ],

        "text": chunk.page_content,

        "metadata": chunk.metadata
    })


with open(
    DOCUMENTS_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        document_records,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 9. SAVE CONFIGURATION
# ============================================================

configuration = {
    "embedding_model": MODEL_NAME,

    "embedding_dimension": int(
        embedding_dimension
    ),

    "normalised_embeddings": True,

    "similarity": "cosine",

    "faiss_index": "IndexFlatIP",

    "source_document_count": len(
        source_documents
    ),

    "chunk_count": len(chunks),

    "chunk_size": CHUNK_SIZE,

    "chunk_overlap": CHUNK_OVERLAP
}


with open(
    CONFIG_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        configuration,
        file,
        indent=4
    )


print("\nKnowledge base saved:")

print(
    "FAISS index:",
    INDEX_PATH
)

print(
    "Documents:",
    DOCUMENTS_PATH
)

print(
    "Configuration:",
    CONFIG_PATH
)

print(
    "Indexed vectors:",
    index.ntotal
)