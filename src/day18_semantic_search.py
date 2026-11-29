import argparse
import json
import os

import faiss
import numpy as np

from sentence_transformers import (
    SentenceTransformer
)


# ============================================================
# 1. PATHS
# ============================================================

KNOWLEDGE_DIRECTORY = (
    "models/knowledge_base"
)

INDEX_PATH = os.path.join(
    KNOWLEDGE_DIRECTORY,
    "retailmind.faiss"
)

DOCUMENTS_PATH = os.path.join(
    KNOWLEDGE_DIRECTORY,
    "documents.json"
)

CONFIG_PATH = os.path.join(
    KNOWLEDGE_DIRECTORY,
    "config.json"
)


# ============================================================
# 2. SEMANTIC SEARCH
# ============================================================

class RetailMindKnowledgeBase:

    def __init__(self):

        required_files = [
            INDEX_PATH,
            DOCUMENTS_PATH,
            CONFIG_PATH
        ]

        for file_path in required_files:

            if not os.path.exists(
                file_path
            ):

                raise FileNotFoundError(
                    f"Knowledge-base file "
                    f"not found: {file_path}\n"
                    "Run python -m "
                    "src.build_knowledge_base"
                )

        with open(
            CONFIG_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.config = json.load(file)

        with open(
            DOCUMENTS_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.documents = json.load(
                file
            )

        self.index = faiss.read_index(
            INDEX_PATH
        )

        if self.index.ntotal != len(
            self.documents
        ):

            raise RuntimeError(
                "FAISS index and document "
                "metadata are out of sync."
            )

        self.embedding_model = (
            SentenceTransformer(
                self.config[
                    "embedding_model"
                ]
            )
        )

    def search(
        self,
        query,
        top_k=5,
        minimum_score=None,
        source_type=None
    ):
        """
        Perform semantic search.

        source_type may be:
        - product
        - faq
        - policy
        - None
        """

        query = str(query).strip()

        if not query:
            raise ValueError(
                "Search query cannot be empty."
            )

        candidate_count = min(
            max(
                int(top_k) * 5,
                int(top_k)
            ),
            len(self.documents)
        )

        query_embedding = (
            self.embedding_model.encode(
                [query],

                normalize_embeddings=True,

                convert_to_numpy=True
            )
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype="float32"
        )

        similarity_scores, indices = (
            self.index.search(
                query_embedding,
                candidate_count
            )
        )

        results = []

        for score, index_position in zip(
            similarity_scores[0],
            indices[0]
        ):

            if index_position < 0:
                continue

            document = self.documents[
                int(index_position)
            ]

            metadata = document[
                "metadata"
            ]

            if (
                source_type is not None
                and metadata.get(
                    "source_type"
                ) != source_type
            ):
                continue

            score = float(score)

            if (
                minimum_score is not None
                and score < minimum_score
            ):
                continue

            results.append({
                "rank": len(results) + 1,

                "score": round(
                    score,
                    4
                ),

                "chunk_id": document[
                    "chunk_id"
                ],

                "text": document[
                    "text"
                ],

                "metadata": metadata
            })

            if len(results) >= top_k:
                break

        return results


# ============================================================
# 3. DISPLAY RESULTS
# ============================================================

def print_results(results):

    if not results:

        print(
            "No relevant passages found."
        )

        return

    for result in results:

        print("\n" + "=" * 70)

        print(
            "Rank:",
            result["rank"]
        )

        print(
            "Similarity:",
            result["score"]
        )

        print(
            "Source type:",
            result["metadata"].get(
                "source_type"
            )
        )

        print(
            "Title:",
            result["metadata"].get(
                "title"
            )
        )

        print(
            "Source:",
            result["metadata"].get(
                "source"
            )
        )

        print("\nPassage:")

        print(
            result["text"]
        )


# ============================================================
# 4. COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Search RetailMind products, "
            "policies and FAQs."
        )
    )

    parser.add_argument(
        "query",
        type=str
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    parser.add_argument(
        "--source-type",
        choices=[
            "product",
            "faq",
            "policy"
        ],
        default=None
    )

    parser.add_argument(
        "--minimum-score",
        type=float,
        default=None
    )

    arguments = parser.parse_args()

    knowledge_base = (
        RetailMindKnowledgeBase()
    )

    search_results = (
        knowledge_base.search(
            query=arguments.query,

            top_k=arguments.top_k,

            minimum_score=(
                arguments.minimum_score
            ),

            source_type=(
                arguments.source_type
            )
        )
    )

    print_results(
        search_results
    )