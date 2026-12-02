import json
import os
import re
from collections import defaultdict

from langchain_core.documents import (
    Document
)

from langchain_community.retrievers import (
    BM25Retriever
)

from src.semantic_search import (
    RetailMindKnowledgeBase
)


DOCUMENTS_PATH = (
    "models/knowledge_base/documents.json"
)


def tokenize_text(text):
    """
    Basic lowercase alphanumeric tokenization
    for BM25 retrieval.
    """

    return re.findall(
        r"[a-z0-9]+",
        str(text).lower()
    )


class HybridRetriever:

    def __init__(
        self,
        vector_candidates=12,
        keyword_candidates=12,
        rrf_k=60
    ):

        if not os.path.exists(
            DOCUMENTS_PATH
        ):
            raise FileNotFoundError(
                f"Documents not found: "
                f"{DOCUMENTS_PATH}\n"
                "Run Day 18 first."
            )

        self.vector_candidates = int(
            vector_candidates
        )

        self.keyword_candidates = int(
            keyword_candidates
        )

        self.rrf_k = int(
            rrf_k
        )

        self.vector_store = (
            RetailMindKnowledgeBase()
        )

        with open(
            DOCUMENTS_PATH,
            "r",
            encoding="utf-8"
        ) as file:
            self.document_records = (
                json.load(file)
            )

        self.document_lookup = {
            record["chunk_id"]: record

            for record in (
                self.document_records
            )
        }

        langchain_documents = []

        for record in (
            self.document_records
        ):

            metadata = dict(
                record["metadata"]
            )

            metadata["chunk_id"] = (
                record["chunk_id"]
            )

            langchain_documents.append(
                Document(
                    page_content=(
                        record["text"]
                    ),
                    metadata=metadata
                )
            )

        self.bm25_retriever = (
            BM25Retriever.from_documents(
                langchain_documents,
                preprocess_func=tokenize_text
            )
         )

        self.bm25_retriever.k = (
            self.keyword_candidates
        )

    def _vector_search(
        self,
        query
    ):

        return self.vector_store.search(
            query=query,
            top_k=self.vector_candidates
        )

    def _keyword_search(
        self,
        query
    ):

        documents = (
            self.bm25_retriever.invoke(
                query
            )
        )

        results = []

        for rank, document in enumerate(
            documents,
            start=1
        ):

            results.append({
                "rank": rank,

                "chunk_id": (
                    document.metadata[
                        "chunk_id"
                    ]
                ),

                "text": (
                    document.page_content
                ),

                "metadata": {
                    key: value

                    for key, value in (
                        document.metadata.items()
                    )

                    if key != "chunk_id"
                }
            })

        return results

    def _reciprocal_rank_fusion(
        self,
        vector_results,
        keyword_results
    ):
        """
        RRF score:

        sum(1 / (rrf_k + rank))
        """

        fused_scores = defaultdict(
            float
        )

        vector_scores = {}

        vector_ranks = {}

        keyword_ranks = {}

        for rank, result in enumerate(
            vector_results,
            start=1
        ):

            chunk_id = result[
                "chunk_id"
            ]

            fused_scores[chunk_id] += (
                1.0
                /
                (
                    self.rrf_k
                    + rank
                )
            )

            vector_scores[chunk_id] = (
                result.get(
                    "score"
                )
            )

            vector_ranks[chunk_id] = rank

        for rank, result in enumerate(
            keyword_results,
            start=1
        ):

            chunk_id = result[
                "chunk_id"
            ]

            fused_scores[chunk_id] += (
                1.0
                /
                (
                    self.rrf_k
                    + rank
                )
            )

            keyword_ranks[chunk_id] = rank

        ordered_chunk_ids = sorted(
            fused_scores,

            key=lambda chunk_id: (
                fused_scores[chunk_id]
            ),

            reverse=True
        )

        fused_results = []

        for fused_rank, chunk_id in enumerate(
            ordered_chunk_ids,
            start=1
        ):

            record = self.document_lookup[
                chunk_id
            ]

            fused_results.append({
                "rank": fused_rank,

                "chunk_id": chunk_id,

                "text": record["text"],

                "metadata": (
                    record["metadata"]
                ),

                "rrf_score": round(
                    fused_scores[
                        chunk_id
                    ],
                    8
                ),

                "vector_score": (
                    vector_scores.get(
                        chunk_id
                    )
                ),

                "vector_rank": (
                    vector_ranks.get(
                        chunk_id
                    )
                ),

                "keyword_rank": (
                    keyword_ranks.get(
                        chunk_id
                    )
                )
            })

        return fused_results

    def retrieve(
        self,
        query,
        candidate_count=15,
        source_type=None
    ):

        query = str(query).strip()

        if not query:
            raise ValueError(
                "Query cannot be empty."
            )

        vector_results = (
            self._vector_search(
                query
            )
        )

        keyword_results = (
            self._keyword_search(
                query
            )
        )

        fused_results = (
            self._reciprocal_rank_fusion(
                vector_results,
                keyword_results
            )
        )

        if source_type is not None:

            fused_results = [
                result

                for result in fused_results

                if result[
                    "metadata"
                ].get(
                    "source_type"
                ) == source_type
            ]

        return fused_results[
            :int(candidate_count)
        ]


if __name__ == "__main__":

    retriever = HybridRetriever()

    results = retriever.retrieve(
        (
            "Can I return a damaged "
            "product?"
        ),
        candidate_count=10
    )

    for result in results:

        print("\n" + "-" * 70)

        print(
            "Rank:",
            result["rank"]
        )

        print(
            "Title:",
            result["metadata"].get(
                "title"
            )
        )

        print(
            "RRF:",
            result["rrf_score"]
        )

        print(
            "Vector rank:",
            result["vector_rank"]
        )

        print(
            "Keyword rank:",
            result["keyword_rank"]
        )