import torch

from sentence_transformers import (
    CrossEncoder
)


DEFAULT_RERANKER = (
    "cross-encoder/"
    "ms-marco-MiniLM-L6-v2"
)


class CrossEncoderReranker:

    def __init__(
        self,
        model_name=DEFAULT_RERANKER
    ):

        self.model_name = model_name

        device = (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        print(
            "Loading reranker:",
            model_name
        )

        print(
            "Reranker device:",
            device
        )

        self.model = CrossEncoder(
            model_name,
            device=device
        )

    def rerank(
        self,
        query,
        candidates,
        top_k=4
    ):
        """
        Score every (query, candidate passage)
        pair and return the highest-scoring
        passages.
        """

        if not candidates:
            return []

        pairs = [
            [
                query,
                candidate["text"]
            ]

            for candidate in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=16,
            show_progress_bar=False
        )

        reranked_results = []

        for candidate, score in zip(
            candidates,
            scores
        ):

            result = dict(
                candidate
            )

            result[
                "reranker_score"
            ] = float(score)

            reranked_results.append(
                result
            )

        reranked_results.sort(
            key=lambda result: (
                result[
                    "reranker_score"
                ]
            ),
            reverse=True
        )

        for rank, result in enumerate(
            reranked_results,
            start=1
        ):

            result[
                "reranked_rank"
            ] = rank

        return reranked_results[
            :int(top_k)
        ]


if __name__ == "__main__":

    from src.hybrid_retriever import (
        HybridRetriever
    )

    query = (
        "How do I return a damaged item?"
    )

    hybrid = HybridRetriever()

    candidates = hybrid.retrieve(
        query,
        candidate_count=12
    )

    reranker = (
        CrossEncoderReranker()
    )

    results = reranker.rerank(
        query=query,
        candidates=candidates,
        top_k=4
    )

    for result in results:

        print("\n" + "=" * 70)

        print(
            "Reranked rank:",
            result["reranked_rank"]
        )

        print(
            "Title:",
            result["metadata"].get(
                "title"
            )
        )

        print(
            "Reranker score:",
            round(
                result[
                    "reranker_score"
                ],
                4
            )
        )

        print(
            result["text"]
        )