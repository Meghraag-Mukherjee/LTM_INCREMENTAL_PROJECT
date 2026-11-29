import json
import os

from src.semantic_search import (
    RetailMindKnowledgeBase
)


RESULTS_PATH = (
    "results/semantic_search_tests.json"
)


class RetailMindRetriever:

    def __init__(self):

        self.knowledge_base = (
            RetailMindKnowledgeBase()
        )

    def retrieve(
        self,
        question,
        top_k=4,
        source_type=None
    ):
        """
        Retrieve relevant context for a
        future RAG assistant.
        """

        return (
            self.knowledge_base.search(
                query=question,

                top_k=top_k,

                source_type=source_type
            )
        )

    def retrieve_context(
        self,
        question,
        top_k=4,
        source_type=None
    ):
        """
        Return retrieved passages as one
        formatted context string.
        """

        results = self.retrieve(
            question=question,

            top_k=top_k,

            source_type=source_type
        )

        if not results:
            return ""

        context_sections = []

        for result in results:

            metadata = result[
                "metadata"
            ]

            context_sections.append(
                (
                    f"[Source: "
                    f"{metadata.get('title')} | "
                    f"Type: "
                    f"{metadata.get('source_type')} | "
                    f"Score: {result['score']}]\n"
                    f"{result['text']}"
                )
            )

        return "\n\n".join(
            context_sections
        )


def test_retrieval():

    retriever = (
        RetailMindRetriever()
    )

    test_queries = [
        (
            "How do I return a damaged "
            "product?"
        ),

        (
            "Which product is suitable "
            "for running?"
        ),

        (
            "Can I cancel an order after "
            "it has shipped?"
        ),

        (
            "How do I reset my password?"
        ),

        (
            "I need a water-resistant bag "
            "for my laptop."
        )
    ]

    test_results = []

    for query in test_queries:

        results = retriever.retrieve(
            question=query,
            top_k=3
        )

        test_results.append({
            "query": query,
            "results": results
        })

        print("\n" + "#" * 70)

        print(
            "QUERY:",
            query
        )

        for result in results:

            print(
                "\n",
                result["rank"],
                result["score"],
                result[
                    "metadata"
                ].get("title")
            )

            print(
                result["text"][:300]
            )

    os.makedirs(
        "results",
        exist_ok=True
    )

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            test_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(
        "\nTest results saved:",
        RESULTS_PATH
    )


if __name__ == "__main__":

    test_retrieval()