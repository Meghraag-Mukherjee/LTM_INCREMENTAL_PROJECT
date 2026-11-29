import argparse
import os

import pandas as pd

from src.marketing_generator import (
    MarketingImageGenerator
)


PRODUCTS_PATH = (
    "data/marketing/products.csv"
)


def load_products():

    if not os.path.exists(
        PRODUCTS_PATH
    ):
        raise FileNotFoundError(
            "Product metadata not found: "
            f"{PRODUCTS_PATH}"
        )

    products_df = pd.read_csv(
        PRODUCTS_PATH
    )

    required_columns = {
        "product_id",
        "name",
        "category",
        "color",
        "material",
        "key_feature",
        "target_audience"
    }

    missing_columns = (
        required_columns
        - set(products_df.columns)
    )

    if missing_columns:
        raise ValueError(
            "products.csv is missing: "
            f"{missing_columns}"
        )

    return products_df


def generate_campaign(
    style="studio",
    campaign_goal=(
        "product awareness"
    ),
    base_seed=42,
    images_per_product=1
):
    """
    Generate marketing assets for all
    products in products.csv.
    """

    products_df = load_products()

    generator = (
        MarketingImageGenerator()
    )

    result_rows = []

    for product_index, row in (
        products_df.iterrows()
    ):

        product = row.to_dict()

        for image_index in range(
            images_per_product
        ):

            seed = (
                base_seed
                + product_index * 100
                + image_index
            )

            print(
                "\nGenerating:",
                product["name"]
            )

            print(
                "Style:",
                style
            )

            print(
                "Seed:",
                seed
            )

            result = (
                generator
                .generate_product_image(
                    product=product,
                    style=style,
                    campaign_goal=(
                        campaign_goal
                    ),
                    seed=seed,
                    guidance_scale=7.5,
                    inference_steps=30,
                    width=512,
                    height=512
                )
            )

            result_rows.append({
                "product_id": (
                    product["product_id"]
                ),
                "product_name": (
                    product["name"]
                ),
                "style": style,
                "seed": seed,
                "image_path": (
                    result["image_path"]
                ),
                "metadata_path": (
                    result[
                        "metadata_path"
                    ]
                )
            })

            print(
                "Saved:",
                result["image_path"]
            )

    manifest_path = (
        "results/marketing_images/"
        "campaign_manifest.csv"
    )

    pd.DataFrame(
        result_rows
    ).to_csv(
        manifest_path,
        index=False
    )

    print(
        "\nCampaign manifest:",
        manifest_path
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Generate RetailMind "
            "marketing imagery."
        )
    )

    parser.add_argument(
        "--style",
        type=str,
        default="studio",
        choices=[
            "studio",
            "lifestyle",
            "social",
            "luxury"
        ]
    )

    parser.add_argument(
        "--goal",
        type=str,
        default="product awareness"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help=(
            "Images generated per product."
        )
    )

    arguments = parser.parse_args()

    generate_campaign(
        style=arguments.style,
        campaign_goal=arguments.goal,
        base_seed=arguments.seed,
        images_per_product=(
            arguments.count
        )
    )