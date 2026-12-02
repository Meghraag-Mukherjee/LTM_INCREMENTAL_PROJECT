import csv
import json
import math
import os

from src.rag_assistant import (
    RetailMindRAGAssistant
)

from src.advanced_rag_assistant import (
    AdvancedRAGAssistant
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

RETRIEVAL_METRICS_PATH = (
    "results/day20_retrieval_metrics.csv"
)

COMPARISON_PATH = (
    "results/day20_comparison.csv"
)


def load_evaluation_set():

    with open(
        EVALUATION_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def title_is_relevant(
    returned_title,
    relevant_titles
):

    returned_title = str(
        returned_title
    ).strip().lower()

    return any(
        str(expected_title)
        .strip()
        .lower()
        in returned_title

        or returned_title
        in str(expected_title)
        .strip()
        .lower()

        for expected_title in relevant_titles
    )


def calculate_retrieval_metrics(
    evaluation_item,
    result
):

    relevant_titles = (
        evaluation_item[
            "relevant_titles"
        ]
    )

    should_abstain = (
        evaluation_item[
            "should_abstain"
        ]
    )

    sources = result.get(
        "sources",
        []
    )

    if should_abstain:

        correct_abstention = (
            not result.get(
                "grounded",
                False
            )
        )

        return {
            "hit_at_1": None,
            "hit_at_3": None,
            "mrr": None,
            "correct_abstention": (
                correct_abstention
            )
        }

    relevance_flags = [
        title_is_relevant(
            source.get(
                "title"
            ),
            relevant_titles
        )

        for source in sources
    ]

    hit_at_1 = (
        bool(relevance_flags[:1])
        and relevance_flags[0]
    )

    hit_at_3 = any(
        relevance_flags[:3]
    )

    reciprocal_rank = 0.0

    for rank, relevant in enumerate(
        relevance_flags,
        start=1
    ):

        if relevant:

            reciprocal_rank = (
                1.0 / rank
            )

            break

    return {
        "hit_at_1": hit_at_1,
        "hit_at_3": hit_at_3,
        "mrr": reciprocal_rank,
        "correct_abstention": None
    }


def run_system(
    system_name,
    assistant,
    evaluation_set
):

    detailed_results = []

    metric_rows = []

    for item in evaluation_set:

        print(
            f"\n{system_name}: "
            f"{item['id']}"
        )

        result = assistant.ask(
            item["question"]
        )

        metrics = (
            calculate_retrieval_metrics(
                evaluation_item=item,
                result=result
            )
        )

        detailed_results.append({
            "evaluation_item": item,
            "result": result,
            "retrieval_metrics": metrics
        })

        metric_rows.append({
            "system": system_name,
            "test_id": item["id"],
            "question": item[
                "question"
            ],
            **metrics
        })

    return (
        detailed_results,
        metric_rows
    )


def mean_boolean(
    rows,
    field
):

    values = [
        row[field]

        for row in rows

        if row[field] is not None
    ]

    if not values:
        return None

    return sum(
        1.0 if value else 0.0
        for value in values
    ) / len(values)


def mean_number(
    rows,
    field
):

    values = [
        float(row[field])

        for row in rows

        if row[field] is not None
    ]

    if not values:
        return None

    return sum(values) / len(values)


def summarise_system(
    system_name,
    rows
):

    return {
        "system": system_name,

        "hit_at_1": mean_boolean(
            rows,
            "hit_at_1"
        ),

        "hit_at_3": mean_boolean(
            rows,
            "hit_at_3"
        ),

        "mrr": mean_number(
            rows,
            "mrr"
        ),

        "abstention_accuracy": (
            mean_boolean(
                rows,
                "correct_abstention"
            )
        )
    }


def save_json(
    file_path,
    value
):

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            value,
            file,
            indent=4,
            ensure_ascii=False
        )


def run_comparison():

    os.makedirs(
        "results",
        exist_ok=True
    )

    evaluation_set = (
        load_evaluation_set()
    )

    baseline_assistant = (
        RetailMindRAGAssistant(
            top_k=4,
            minimum_score=0.35
        )
    )

    advanced_assistant = (
        AdvancedRAGAssistant(
            hybrid_candidates=15,
            final_top_k=4,
            minimum_reranker_score=-3.0
        )
    )

    (
        baseline_details,
        baseline_rows
    ) = run_system(
        system_name="day19_vector",

        assistant=baseline_assistant,

        evaluation_set=(
            evaluation_set
        )
    )

    (
        advanced_details,
        advanced_rows
    ) = run_system(
        system_name=(
            "day20_hybrid_reranked"
        ),

        assistant=advanced_assistant,

        evaluation_set=(
            evaluation_set
        )
    )

    save_json(
        BASELINE_RESULTS_PATH,
        baseline_details
    )

    save_json(
        ADVANCED_RESULTS_PATH,
        advanced_details
    )

    all_rows = (
        baseline_rows
        + advanced_rows
    )

    with open(
        RETRIEVAL_METRICS_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        field_names = [
            "system",
            "test_id",
            "question",
            "hit_at_1",
            "hit_at_3",
            "mrr",
            "correct_abstention"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=field_names
        )

        writer.writeheader()

        writer.writerows(
            all_rows
        )

    comparison_rows = [
        summarise_system(
            "day19_vector",
            baseline_rows
        ),

        summarise_system(
            "day20_hybrid_reranked",
            advanced_rows
        )
    ]

    with open(
        COMPARISON_PATH,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        field_names = [
            "system",
            "hit_at_1",
            "hit_at_3",
            "mrr",
            "abstention_accuracy"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=field_names
        )

        writer.writeheader()

        writer.writerows(
            comparison_rows
        )

    print("\nComparison:")

    for row in comparison_rows:
        print(row)


if __name__ == "__main__":

    run_comparison()