import json
import os
import re
from datetime import datetime

from src.diffusion_pipeline import (
    DiffusionImagePipeline
)

from src.prompt_builder import (
    MarketingPromptBuilder
)


OUTPUT_DIRECTORY = (
    "results/marketing_images"
)


def safe_file_name(value):

    value = str(value).strip().lower()

    value = re.sub(
        r"[^a-z0-9]+",
        "_",
        value
    )

    return value.strip("_")


class MarketingImageGenerator:

    def __init__(self):

        os.makedirs(
            OUTPUT_DIRECTORY,
            exist_ok=True
        )

        self.prompt_builder = (
            MarketingPromptBuilder()
        )

        self.diffusion = (
            DiffusionImagePipeline()
        )

    def generate_product_image(
        self,
        product,
        style="studio",
        campaign_goal=(
            "product awareness"
        ),
        seed=42,
        guidance_scale=7.5,
        inference_steps=30,
        width=512,
        height=512
    ):
        """
        Generate and save one product
        marketing image.
        """

        prompt = (
            self.prompt_builder
            .build_prompt(
                product=product,
                style_name=style,
                campaign_goal=(
                    campaign_goal
                )
            )
        )

        negative_prompt = (
            self.prompt_builder
            .get_negative_prompt()
        )

        image = self.diffusion.generate(
            prompt=prompt,
            negative_prompt=(
                negative_prompt
            ),
            seed=seed,
            guidance_scale=(
                guidance_scale
            ),
            inference_steps=(
                inference_steps
            ),
            width=width,
            height=height
        )

        product_id = product.get(
            "product_id",
            "product"
        )

        name = product.get(
            "name",
            "marketing_asset"
        )

        file_stem = (
            f"{safe_file_name(product_id)}_"
            f"{safe_file_name(name)}_"
            f"{safe_file_name(style)}_"
            f"seed_{seed}"
        )

        image_path = os.path.join(
            OUTPUT_DIRECTORY,
            f"{file_stem}.png"
        )

        metadata_path = os.path.join(
            OUTPUT_DIRECTORY,
            f"{file_stem}.json"
        )

        image.save(
            image_path
        )

        metadata = {
            "product": product,
            "style": style,
            "campaign_goal": campaign_goal,
            "prompt": prompt,
            "negative_prompt": (
                negative_prompt
            ),
            "seed": int(seed),
            "guidance_scale": float(
                guidance_scale
            ),
            "inference_steps": int(
                inference_steps
            ),
            "width": int(width),
            "height": int(height),
            "model_id": (
                self.diffusion.model_id
            ),
            "generated_at": (
                datetime.now()
                .isoformat()
            ),
            "image_path": image_path
        }

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        return {
            "image_path": image_path,
            "metadata_path": metadata_path,
            "prompt": prompt,
            "negative_prompt": (
                negative_prompt
            ),
            "seed": seed
        }