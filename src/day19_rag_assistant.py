import json
import os
from typing import Any

from langchain_core.runnables import (
    RunnableLambda
)

from src.knowledge_base_module import (
    RetailMindRetriever
)

from src.llm_client import call_llm

from src.rag_prompt import (
    RAG_PROMPT
)


# ============================================================
# 1. SETTINGS
# ============================================================

DEFAULT_TOP_K = 4

# Starting threshold for all-MiniLM-L6-v2
# normalized cosine similarity.
MINIMUM_RELEVANCE_SCORE = 0.35

ABSTENTION_MESSAGE = (
    "I don't have enough information in the "
    "RetailMind knowledge base to answer that."
)

RESULT_DIRECTORY = "results/rag_answers"


# ============================================================
# 2. GROUNDED RAG ASSISTANT
# ============================================================

class RetailMindRAGAssistant:

    def __init__(
        self,
        top_k=DEFAULT_TOP_K,
        minimum_score=(
            MINIMUM_RELEVANCE_SCORE
        )
    ):
        """
        Initialize the Day 18 retriever and
        construct the LangChain RAG pipeline.
        """

        self.top_k = int(top_k)

        self.minimum_score = float(
            minimum_score
        )

        self.retriever = (
            RetailMindRetriever()
        )

        os.makedirs(
            RESULT_DIRECTORY,
            exist_ok=True
        )

        self.chain = self._build_chain()

    # --------------------------------------------------------
    # LANGCHAIN PIPELINE
    # --------------------------------------------------------

    def _build_chain(self):
        """
        Build:

        input
          -> retrieve passages
          -> relevance gate
          -> grounded generation
          -> structured answer
        """

        retrieve_step = RunnableLambda(
            self._retrieve_step
        )

        answer_step = RunnableLambda(
            self._answer_step
        )

        return (
            retrieve_step
            | answer_step
        )

    # --------------------------------------------------------
    # RETRIEVAL
    # --------------------------------------------------------

    def _retrieve_step(
        self,
        chain_input: dict[str, Any]
    ):
        """
        Retrieve passages from the Day 18
        FAISS knowledge base.
        """

        question = str(
            chain_input.get(
                "question",
                ""
            )
        ).strip()

        if not question:
            raise ValueError(
                "Question cannot be empty."
            )

        requested_top_k = int(
            chain_input.get(
                "top_k",
                self.top_k
            )
        )

        source_type = chain_input.get(
            "source_type"
        )

        results = self.retriever.retrieve(
            question=question,
            top_k=requested_top_k,
            source_type=source_type
        )

        relevant_results = [
            result
            for result in results
            if float(
                result["score"]
            ) >= self.minimum_score
        ]

        return {
            "question": question,
            "retrieved_results": (
                relevant_results
            )
        }

    # --------------------------------------------------------
    # CONTEXT FORMATTING
    # --------------------------------------------------------

    def _format_context(
        self,
        results
    ):
        """
        Convert retrieved passages into
        numbered context blocks.
        """

        context_blocks = []

        for source_number, result in enumerate(
            results,
            start=1
        ):
            metadata = result[
                "metadata"
            ]

            title = metadata.get(
                "title",
                "Untitled source"
            )

            source_type = metadata.get(
                "source_type",
                "unknown"
            )

            source_path = metadata.get(
                "source",
                "unknown"
            )

            chunk_id = result.get(
                "chunk_id",
                "unknown"
            )

            score = result.get(
                "score"
            )

            text = result.get(
                "text",
                ""
            )

            block = (
                f"[Source {source_number}]\n"
                f"Title: {title}\n"
                f"Type: {source_type}\n"
                f"File: {source_path}\n"
                f"Chunk: {chunk_id}\n"
                f"Similarity: {score}\n"
                f"Passage:\n{text}"
            )

            context_blocks.append(
                block
            )

        return "\n\n".join(
            context_blocks
        )

    # --------------------------------------------------------
    # LLM GENERATION
    # --------------------------------------------------------

    def _answer_step(
        self,
        retrieval_output: dict[str, Any]
    ):
        """
        Abstain when retrieval is empty.
        Otherwise call the LLM with only the
        question and retrieved context.
        """

        question = retrieval_output[
            "question"
        ]

        results = retrieval_output[
            "retrieved_results"
        ]

        if not results:
            return {
                "question": question,
                "answer": ABSTENTION_MESSAGE,
                "grounded": False,
                "sources": [],
                "retrieved_passages": []
            }

        context = self._format_context(
            results
        )

        prompt_value = RAG_PROMPT.invoke({
            "question": question,
            "context": context
        })

        messages = []

        for message in (
            prompt_value.to_messages()
        ):
            role = (
                "system"
                if message.type == "system"
                else "user"
            )

            messages.append({
                "role": role,
                "content": str(
                    message.content
                )
            })

        answer = call_llm(
            messages=messages,
            temperature=0.0
        )

        source_records = []

        for source_number, result in enumerate(
            results,
            start=1
        ):
            metadata = result[
                "metadata"
            ]

            source_records.append({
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

                "similarity_score": (
                    result.get(
                        "score"
                    )
                )
            })

        return {
            "question": question,
            "answer": str(
                answer
            ).strip(),
            "grounded": True,
            "sources": source_records,
            "retrieved_passages": results
        }

    # --------------------------------------------------------
    # PUBLIC INTERFACE
    # --------------------------------------------------------

    def ask(
        self,
        question,
        top_k=None,
        source_type=None
    ):
        """
        Ask one grounded question.

        source_type can be:
        - product
        - faq
        - policy
        - None
        """

        chain_input = {
            "question": question,

            "top_k": (
                self.top_k
                if top_k is None
                else int(top_k)
            ),

            "source_type": source_type
        }

        return self.chain.invoke(
            chain_input
        )

    def save_answer(
        self,
        result,
        file_name="latest_answer.json"
    ):
        """
        Save an answer and its supporting
        passages for staff verification.
        """

        output_path = os.path.join(
            RESULT_DIRECTORY,
            file_name
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                result,
                file,
                indent=4,
                ensure_ascii=False
            )

        return output_path


# ============================================================
# 3. TERMINAL INTERFACE
# ============================================================

def print_rag_result(result):

    print("\n" + "=" * 70)
    print("RETAILMIND GROUNDED ANSWER")
    print("=" * 70)

    print(
        "\nQuestion:",
        result["question"]
    )

    print(
        "\nAnswer:",
        result["answer"]
    )

    print(
        "\nGrounded:",
        result["grounded"]
    )

    if not result["sources"]:
        print(
            "\nSources: No sufficiently "
            "relevant source found."
        )

        return

    print("\nSources:")

    for source in result["sources"]:

        print(
            f"\n[Source "
            f"{source['source_number']}]"
        )

        print(
            "Title:",
            source["title"]
        )

        print(
            "Type:",
            source["source_type"]
        )

        print(
            "File:",
            source["source"]
        )

        print(
            "Chunk:",
            source["chunk_id"]
        )

        print(
            "Similarity:",
            source[
                "similarity_score"
            ]
        )


if __name__ == "__main__":

    assistant = (
        RetailMindRAGAssistant()
    )

    print("=" * 70)
    print("RETAILMIND RAG ASSISTANT")
    print("=" * 70)

    print(
        "Type 'exit' to stop."
    )

    while True:

        customer_question = input(
            "\nQuestion: "
        ).strip()

        if (
            customer_question.lower()
            == "exit"
        ):
            break

        if not customer_question:
            continue

        rag_result = assistant.ask(
            customer_question
        )

        print_rag_result(
            rag_result
        )

        saved_path = (
            assistant.save_answer(
                rag_result
            )
        )

        print(
            "\nSaved:",
            saved_path
        )