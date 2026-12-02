import csv
import json
import os

from openai import AsyncOpenAI

from ragas.llms import (
    llm_factory
)

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy
)


EVALUATION_PATH = (
    "data/evaluation/"
    "rag_evaluation_set.json"
)

BASELINE_RESULTS_PATH = (
    "results/day19_baseline_results.json"
)

ADVANCED_RESULTS_PATH = (
    "results/day20_hybrid_results.json"
)

OUTPUT_PATH = (
    "results/day20_ragas_scores.csv"
)


def build_ragas_llm():

    api_key = os.getenv(
        "LLM_API_KEY"
    )

    model_name = os.getenv(
        "LLM_MODEL"
    )

    base_url = os.getenv(
        "LLM_BASE_URL"
    )

    if not api_key:
        raise ValueError(
            "LLM_API_KEY is missing."
        )

    if not model_name:
        raise ValueError(
            "LLM_MODEL is missing."
        )

    client_arguments = {
        "api_key": api_key
    }

    if base_url:
        client_arguments[
            "base_url"
        ] = base_url

    client = AsyncOpenAI(
        **client_arguments
    )

    return llm_factory(
        model_name,
        client=client
    )


def load_results(
    file_path
):

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def extract_contexts(
    detailed_result
):

    return [
        passage["text"]

        for passage in (
            detailed_result[
                "result"
            ].get(
                "retrieved_passages",
                []
            )
        )
    ]


def evaluate_system(
    system_name,
    detailed_results,
    faithfulness_scorer,
    relevancy_scorer
):

    rows = []

    for item in detailed_results:

        evaluation_item = item[
            "evaluation_item"
        ]

        result = item[
            "result"
        ]

        if evaluation_item[
            "should_abstain"
        ]:
            continue

        contexts = extract_contexts(
            item
        )

        if not contexts:
            rows.append({
                "system": system_name,
                "test_id": (
                    evaluation_item["id"]
                ),
                "faithfulness": None,
                "answer_relevancy": None
            })

            continue

        faithfulness_result = (
            faithfulness_scorer.score(
                user_input=(
                    evaluation_item[
                        "question"
                    ]
                ),
                response=result["answer"],
                retrieved_contexts=contexts
            )
        )

        relevancy_result = (
            relevancy_scorer.score(
                user_input=(
                    evaluation_item[
                        "question"
                    ]
                ),
                response=result["answer"]
            )
        )

        rows.append({
            "system": system_name,
            "test_id": (
                evaluation_item["id"]
            ),
            "faithfulness": float(
                faithfulness_result.value
            ),
            "answer_relevancy": float(
                relevancy_result.value
            )
        })

        print(
            system_name,
            evaluation_item["id"],
            rows[-1]
        )

    return rows


def main():

    ragas_llm = build_ragas_llm()

    faithfulness_scorer = (
        Faithfulness(
            llm=ragas_llm
        )
    )

    answer_relevancy_scorer = (
        AnswerRelevancy(
            llm=ragas_llm
        )
    )

    baseline_results = load_results(
        BASELINE_RESULTS_PATH
    )

    advanced_results = load_results(
        ADVANCED_RESULTS_PATH
    )

    rows = []

    rows.extend(
        evaluate_system(
            system_name="day19_vector",
            detailed_results=(
                baseline_results
            ),
            faithfulness_scorer=(
                faithfulness_scorer
            ),
            relevancy_scorer=(
                answer_relevancy_scorer
            )
        )
    )

    rows.extend(
        evaluate_system(
            system_name=(
                "day20_hybrid_reranked"
            ),
            detailed_results=(
                advanced_results
            ),
            faithfulness_scorer=(
                faithfulness_scorer
            ),
            relevancy_scorer=(
                answer_relevancy_scorer
            )
        )
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        field_names = [
            "system",
            "test_id",
            "faithfulness",
            "answer_relevancy"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=field_names
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    print(
        "\nRAGAS results:",
        OUTPUT_PATH
    )


if __name__ == "__main__":

    main()