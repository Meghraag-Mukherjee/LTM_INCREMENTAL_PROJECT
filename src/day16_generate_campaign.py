import argparse
import json
import os

import pandas as pd

from src.day16_creative_module import (
    RetailMindCreativeStudio
)


PRODUCTS_PATH = (
    "data/marketing/products.csv"
)


RESULT_DIRECTORY = (
    "results/campaign_assets"
)


def load_product(
    product_id
):

    if not os.path.exists(
        PRODUCTS_PATH
    ):

        raise FileNotFoundError(
            f"Product metadata not found: "
            f"{PRODUCTS_PATH}"
        )


    products_df = pd.read_csv(
        PRODUCTS_PATH
    )


    matching_rows = products_df[
        products_df[
            "product_id"
        ].astype(str) == str(
            product_id
        )
    ]


    if matching_rows.empty:

        raise ValueError(
            f"Unknown product ID: "
            f"{product_id}"
        )


    return (
        matching_rows
        .iloc[0]
        .to_dict()
    )


def run_campaign(
    product_id,
    style="studio",
    make_video=False
):

    os.makedirs(
        RESULT_DIRECTORY,
        exist_ok=True
    )


    product = load_product(
        product_id
    )


    studio = RetailMindCreativeStudio(
        load_video_model=False
    )


    print("=" * 70)
    print("DAY 16 CREATIVE CAMPAIGN")
    print("=" * 70)

    print(
        "Product:",
        product["name"]
    )


    # Controlled sweep.
    sweep_result = (
        studio.create_variation_sweep(
            product=product,

            style=style,

            campaign_goal=(
                "campaign-ready product promotion"
            ),

            strengths=[
                0.25,
                0.40,
                0.55,
                0.70
            ],

            guidance_scales=[
                6.0,
                7.5
            ],

            seed=42
        )
    )


    print(
        "\nVariation manifest:",
        sweep_result[
            "manifest_path"
        ]
    )


    print(
        "Contact sheet:",
        sweep_result[
            "contact_sheet_path"
        ]
    )


    # The first generated variation is used
    # automatically for demonstration.
    # In a real campaign, a human curator should
    # select the approved variation instead.
    selected_variation = (
        sweep_result[
            "variations"
        ][0]
    )


    video_result = None


    if make_video:

        video_result = (
            studio.create_promo_video(
                image_path=(
                    selected_variation[
                        "image_path"
                    ]
                ),

                product_id=(
                    product["product_id"]
                ),

                seed=42,

                motion_bucket_id=80
            )
        )


        print(
            "\nPromo video:",
            video_result[
                "video_path"
            ]
        )


    campaign_summary = {
        "product": product,

        "style": style,

        "variation_manifest": (
            sweep_result[
                "manifest_path"
            ]
        ),

        "contact_sheet": (
            sweep_result[
                "contact_sheet_path"
            ]
        ),

        "selected_variation": (
            selected_variation
        ),

        "video": video_result,

        "approval_status": (
            "pending_human_review"
        )
    }


    output_path = os.path.join(
        RESULT_DIRECTORY,

        f"{product_id}_campaign_summary.json"
    )


    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            campaign_summary,
            file,
            indent=4
        )


    print(
        "\nCampaign summary:",
        output_path
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Generate Day-16 RetailMind "
            "creative campaign assets."
        )
    )


    parser.add_argument(
        "product_id",

        type=str,

        help=(
            "Product ID from products.csv"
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
        "--video",

        action="store_true",

        help=(
            "Generate a Stable Video "
            "Diffusion promo clip."
        )
    )


    arguments = parser.parse_args()


    run_campaign(
        product_id=(
            arguments.product_id
        ),

        style=arguments.style,

        make_video=(
            arguments.video
        )
    )