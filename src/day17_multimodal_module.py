import json
import os

from src.multimodal_search import (
    CLIPCatalogSearch
)

from src.tts_service import (
    RetailMindTTS
)


OUTPUT_DIRECTORY = (
    "results/multimodal_search"
)


class RetailMindMultimodalAssistant:

    def __init__(
        self,
        load_tts=True
    ):

        os.makedirs(
            OUTPUT_DIRECTORY,
            exist_ok=True
        )

        self.search_engine = (
            CLIPCatalogSearch()
        )

        self.tts = (
            RetailMindTTS()
            if load_tts
            else None
        )

    def search_by_description(
        self,
        description,
        top_k=5
    ):

        results = (
            self.search_engine
            .search_by_text(
                query=description,
                top_k=top_k,
                search_space="image"
            )
        )

        self._save_results(
            query_type="text",
            query=description,
            results=results
        )

        return results

    def search_by_image(
        self,
        image_path,
        top_k=5
    ):

        results = (
            self.search_engine
            .search_by_image(
                image_path=image_path,
                top_k=top_k
            )
        )

        self._save_results(
            query_type="image",
            query=image_path,
            results=results
        )

        return results

    def speak_support_reply(
        self,
        support_reply,
        file_name=None
    ):

        if self.tts is None:

            raise RuntimeError(
                "TTS was not loaded."
            )

        return self.tts.speak(
            support_reply,
            file_name=file_name
        )

    def describe_search_results(
        self,
        results
    ):

        if not results:

            return (
                "No matching products "
                "were found."
            )

        product_names = [
            str(
                product.get(
                    "name",
                    "Unnamed product"
                )
            )

            for product in results[
                :3
            ]
        ]

        if len(product_names) == 1:

            return (
                "The closest product is "
                f"{product_names[0]}."
            )

        joined_names = ", ".join(
            product_names[:-1]
        )

        final_name = product_names[-1]

        return (
            "The closest products are "
            f"{joined_names}, and "
            f"{final_name}."
        )

    def search_and_speak(
        self,
        description,
        top_k=3
    ):

        results = (
            self.search_by_description(
                description=description,
                top_k=top_k
            )
        )

        spoken_text = (
            self.describe_search_results(
                results
            )
        )

        audio_result = (
            self.speak_support_reply(
                spoken_text,
                file_name=(
                    "catalog_search_reply"
                )
            )
        )

        return {
            "query": description,
            "results": results,
            "spoken_text": spoken_text,
            "audio": audio_result
        }

    def _save_results(
        self,
        query_type,
        query,
        results
    ):

        safe_type = str(
            query_type
        ).lower()

        output_path = os.path.join(
            OUTPUT_DIRECTORY,
            f"latest_{safe_type}_search.json"
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                {
                    "query_type": query_type,
                    "query": query,
                    "results": results
                },
                file,
                indent=4
            )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    assistant = (
        RetailMindMultimodalAssistant(
            load_tts=True
        )
    )

    result = (
        assistant.search_and_speak(
            (
                "lightweight blue shoes "
                "for running"
            ),
            top_k=3
        )
    )

    print("\nSearch results:")

    for product in result[
        "results"
    ]:

        print(
            product["rank"],
            product.get("name"),
            product[
                "similarity_score"
            ]
        )

    print(
        "\nSpoken reply:",
        result["spoken_text"]
    )

    print(
        "Audio file:",
        result["audio"][
            "audio_path"
        ]
    )