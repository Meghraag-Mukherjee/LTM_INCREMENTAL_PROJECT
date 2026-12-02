import json
import os

from src.hybrid_retriever import (
    HybridRetriever
)

from src.reranker import (
    CrossEncoderReranker
)

from src.llm_client import (
    call_llm
)


# ============================================================
# 1. SETTINGS
# ============================================================

ABSTENTION_MESSAGE = (
    "I don't have enough information in the "
    "RetailMind knowledge base to answer that."
)

RESULT_DIRECTORY = (
    "results/day20_answers"
)


SYSTEM_PROMPT = """
You are the RetailMind grounded assistant.

Answer the question using only the supplied context.

STRICT RULES:

1. Every factual claim must be supported by the context.
2. Do not use outside knowledge.
3. Cite supporting sources using [Source 1], [Source 2], etc.
4. Do not cite a source that does not support the claim.
5. If the context does not explicitly contain the requested
   information, respond exactly:

   I don't have enough information in the RetailMind
   knowledge base to answer that.

6. Do not invent policy details, prices, warranties, product
   capabilities, delivery dates, order status, or account
   information.
7. Keep the answer concise.
"""


class AdvancedRAGAssistant:

    def __init__(
        self,
        hybrid_candidates=15,
        final_top_k=4,
        minimum_reranker_score=-3.0
    ):

        self.hybrid_candidates = int(
            hybrid_candidates
        )

        self.final_top_k = int(
            final_top_k
        )

        self.minimum_reranker_score = float(
            minimum_reranker_score
        )

        self.hybrid_retriever = (
            HybridRetriever()
        )

        self.reranker = (
            CrossEncoderReranker()
        )

        os.makedirs(
            RESULT_DIRECTORY,
            exist_ok=True
        )

    def retrieve(
        self,
        question,
        source_type=None
    ):

        candidates = (
            self.hybrid_retriever.retrieve(
                query=question,

                candidate_count=(
                    self.hybrid_candidates
                ),

                source_type=source_type
            )
        )

        reranked = self.reranker.rerank(
            query=question,
            candidates=candidates,
            top_k=self.final_top_k
        )

        return [
            result

            for result in reranked

            if result[
                "reranker_score"
            ] >= (
                self.minimum_reranker_score
            )
        ]

    def _format_context(
        self,
        results
    ):

        blocks = []

        for source_number, result in enumerate(
            results,
            start=1
        ):

            metadata = result[
                "metadata"
            ]

            blocks.append(
                (
                    f"[Source {source_number}]\n"
                    f"Title: "
                    f"{metadata.get('title')}\n"
                    f"Type: "
                    f"{metadata.get('source_type')}\n"
                    f"File: "
                    f"{metadata.get('source')}\n"
                    f"Chunk: "
                    f"{result.get('chunk_id')}\n"
                    f"Passage:\n"
                    f"{result.get('text')}"
                )
            )

        return "\n\n".join(
            blocks
        )

    def ask(
        self,
        question,
        source_type=None
    ):

        question = str(
            question
        ).strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        retrieved_results = (
            self.retrieve(
                question=question,
                source_type=source_type
            )
        )

        if not retrieved_results:

            return {
                "question": question,
                "answer": ABSTENTION_MESSAGE,
                "grounded": False,
                "retrieval_method": (
                    "hybrid_rrf_cross_encoder"
                ),
                "sources": [],
                "retrieved_passages": []
            }

        context = self._format_context(
            retrieved_results
        )

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ]

        answer = call_llm(
            messages=messages,
            temperature=0.0
        )

        sources = []

        for source_number, result in enumerate(
            retrieved_results,
            start=1
        ):

            metadata = result[
                "metadata"
            ]

            sources.append({
                "source_number": (
                    source_number
                ),

                "title": metadata.get(
                    "title"
                ),

                "source_type": (
                    metadata.get(
                        "source_type"
                    )
                ),

                "source": metadata.get(
                    "source"
                ),

                "chunk_id": result.get(
                    "chunk_id"
                ),

                "rrf_score": result.get(
                    "rrf_score"
                ),

                "reranker_score": round(
                    float(
                        result[
                            "reranker_score"
                        ]
                    ),
                    4
                )
            })

        return {
            "question": question,
            "answer": str(
                answer
            ).strip(),
            "grounded": True,
            "retrieval_method": (
                "hybrid_rrf_cross_encoder"
            ),
            "sources": sources,
            "retrieved_passages": (
                retrieved_results
            )
        }


if __name__ == "__main__":

    assistant = (
        AdvancedRAGAssistant()
    )

    result = assistant.ask(
        (
            "How do I return a damaged "
            "product?"
        )
    )

    print(
        "\nAnswer:",
        result["answer"]
    )

    print("\nSources:")

    for source in result["sources"]:

        print(
            source
        )