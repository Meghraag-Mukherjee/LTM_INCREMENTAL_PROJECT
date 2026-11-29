import csv
import json
import os
import re
from datetime import datetime

from PIL import Image, ImageDraw

from src.image_variation_pipeline import ImageVariationPipeline
from src.prompt_builder import MarketingPromptBuilder

OUTPUT_DIRECTORY = "results/product_variations"


def safe_file_name(value):
    """
    Convert arbitrary text into a safe
    file-name component.
    """
    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


class ProductVariationGenerator:

    def __init__(self):
        os.makedirs(OUTPUT_DIRECTORY, exist_ok=True)
        self.prompt_builder = MarketingPromptBuilder()
        self.pipeline = ImageVariationPipeline()

    def generate_variation(
        self,
        product,
        style="studio",
        campaign_goal="product_awareness",
        strength=0.40,
        guidance_scale=7.5,
        inference_steps=30,
        seed=42,
    ):
        """
        Generate one image variation and save
        generation metadata.
        """
        image_path = product.get("image_path")

        if not image_path:
            raise ValueError("Product metadata must contain image_path.")

        prompt = self.prompt_builder.build_prompt(
            product=product,
            style_name=style,
            campaign_goal=campaign_goal,
        )

        negative_prompt = self.prompt_builder.get_negative_prompt()

        generated_image = self.pipeline.generate(
            image_path=image_path,
            prompt=prompt,
            negative_prompt=negative_prompt,
            strength=strength,
            guidance_scale=guidance_scale,
            inference_steps=inference_steps,
            seed=seed,
        )

        return generated_image
