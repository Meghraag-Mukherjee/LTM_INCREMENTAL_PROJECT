import argparse
import json
import os

import torch

from PIL import Image, ImageOps

from transformers import (
    CLIPModel,
    CLIPProcessor
)


# ============================================================
# 1. SETTINGS
# ============================================================

EMBEDDING_PATH = (
    "models/clip_catalog_embeddings.pt"
)

METADATA_PATH = (
    "models/clip_catalog_metadata.json"
)


# ============================================================
# 2. SEARCH ENGINE
# ============================================================

class CLIPCatalogSearch:

    def __init__(self):

        if not os.path.exists(
            EMBEDDING_PATH
        ):
            raise FileNotFoundError(
                "CLIP index not found. Run "
                "python -m src.build_clip_index"
            )

        if not os.path.exists(
            METADATA_PATH
        ):
            raise FileNotFoundError(
                "CLIP metadata not found."
            )

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        index = torch.load(
            EMBEDDING_PATH,
            map_location="cpu",
            weights_only=False
        )

        self.model_name = index[
            "clip_model_name"
        ]

        self.image_embeddings = index[
            "image_embeddings"
        ]

        self.text_embeddings = index[
            "text_embeddings"
        ]

        with open(
            METADATA_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            self.metadata = json.load(file)

        self.processor = (
            CLIPProcessor.from_pretrained(
                self.model_name
            )
        )

        self.model = (
            CLIPModel.from_pretrained(
                self.model_name
            )
        )

        self.model.to(
            self.device
        )

        self.model.eval()

    def _format_results(
        self,
        similarity_scores,
        top_k
    ):

        top_k = min(
            int(top_k),
            len(self.metadata)
        )

        values, indices = torch.topk(
            similarity_scores,
            k=top_k
        )

        results = []

        for rank, (
            score,
            index
        ) in enumerate(
            zip(values, indices),
            start=1
        ):

            product = dict(
                self.metadata[
                    int(index)
                ]
            )

            product[
                "similarity_score"
            ] = round(
                float(score),
                4
            )

            product["rank"] = rank

            results.append(
                product
            )

        return results

    def search_by_text(
        self,
        query,
        top_k=5,
        search_space="image"
    ):
        """
        Match a text description against:

        image embeddings:
            text-to-image search

        text embeddings:
            description-to-description search
        """

        query = str(query).strip()

        if not query:
            raise ValueError(
                "Search query cannot be empty."
            )

        inputs = self.processor(
            text=[query],

            return_tensors="pt",

            padding=True,

            truncation=True
        )

        inputs = {
            key: value.to(
                self.device
            )

            for key, value
            in inputs.items()
        }

        with torch.no_grad():

            query_embedding = (
                self.model.get_text_features(
                    input_ids=inputs[
                        "input_ids"
                    ],

                    attention_mask=inputs[
                        "attention_mask"
                    ]
                )
            )

        query_embedding = (
            query_embedding
            /
            (
                query_embedding.norm(
                    dim=-1,
                    keepdim=True
                )
                + 1e-12
            )
        ).cpu()

        if search_space == "text":

            catalog_embeddings = (
                self.text_embeddings
            )

        else:

            catalog_embeddings = (
                self.image_embeddings
            )

        similarity_scores = (
            query_embedding
            @ catalog_embeddings.T
        )[0]

        return self._format_results(
            similarity_scores,
            top_k
        )

    def search_by_image(
        self,
        image_path,
        top_k=5
    ):
        """
        Find catalog images visually similar
        to an uploaded/query image.
        """

        if not os.path.exists(
            image_path
        ):
            raise FileNotFoundError(
                f"Image not found: "
                f"{image_path}"
            )

        image = Image.open(
            image_path
        ).convert(
            "RGB"
        )

        image = ImageOps.exif_transpose(
            image
        )

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        pixel_values = inputs[
            "pixel_values"
        ].to(
            self.device
        )

        with torch.no_grad():

            query_embedding = (
                self.model.get_image_features(
                    pixel_values=(
                        pixel_values
                    )
                )
            )

        query_embedding = (
            query_embedding
            /
            (
                query_embedding.norm(
                    dim=-1,
                    keepdim=True
                )
                + 1e-12
            )
        ).cpu()

        similarity_scores = (
            query_embedding
            @ self.image_embeddings.T
        )[0]

        return self._format_results(
            similarity_scores,
            top_k
        )


# ============================================================
# 3. PRINT RESULTS
# ============================================================

def print_results(results):

    if not results:

        print(
            "No matching products found."
        )

        return

    for product in results:

        print("\n" + "-" * 70)

        print(
            "Rank:",
            product["rank"]
        )

        print(
            "Product:",
            product.get(
                "name"
            )
        )

        print(
            "Category:",
            product.get(
                "category"
            )
        )

        print(
            "Description:",
            product.get(
                "description"
            )
        )

        print(
            "Similarity:",
            product[
                "similarity_score"
            ]
        )

        print(
            "Image:",
            product.get(
                "image_path"
            )
        )


# ============================================================
# 4. COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "RetailMind CLIP product search"
        )
    )

    command_group = (
        parser.add_mutually_exclusive_group(
            required=True
        )
    )

    command_group.add_argument(
        "--text",
        type=str,
        help="Natural-language search query."
    )

    command_group.add_argument(
        "--image",
        type=str,
        help="Image used for visual search."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    parser.add_argument(
        "--search-space",
        choices=[
            "image",
            "text"
        ],
        default="image"
    )

    arguments = parser.parse_args()

    search_engine = (
        CLIPCatalogSearch()
    )

    if arguments.text:

        search_results = (
            search_engine.search_by_text(
                query=arguments.text,

                top_k=arguments.top_k,

                search_space=(
                    arguments.search_space
                )
            )
        )

    else:

        search_results = (
            search_engine.search_by_image(
                image_path=arguments.image,

                top_k=arguments.top_k
            )
        )

    print_results(
        search_results
    )